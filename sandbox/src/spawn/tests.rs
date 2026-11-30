//! Spawning on the host and container backends: streams, exit, tree kill,
//! live and derived grants, and the environment layers.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_channel::{Receiver, Sender};
use executor_core::tokio::TokioGlobal;

use super::{Backend, ChildExit, GrantSnapshot, Pipe, Sandbox, SandboxedChild, SpawnSpec, Stdio};
use crate::shell_session::ContainerExecOutcome;
use crate::{AnyContainerExec, ContainerExec, ContainerShellRuntime, HostRoute};

/// The bound on any wait for a process or a stream: a hang fails the test.
const BOUND: Duration = Duration::from_secs(60);

fn canonical_tempdir() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = std::fs::canonicalize(dir.path()).expect("a temporary directory resolves");
    (dir, path)
}

async fn host_sandbox(working_dir: &Path) -> Sandbox {
    let heel = crate::test_heel::binary()
        .await
        .expect("a heel is available to the tests");
    Sandbox::new(Backend::Host { heel }, TokioGlobal, working_dir)
}

/// The programs of a container whose image the embedder prepared.
fn container_launch() -> crate::ContainerLaunch {
    let bin_dir = crate::ContainerPath::new("/opt/tools/bin").expect("an absolute path");
    let shell = bin_dir.join("bash");
    crate::ContainerLaunch::new(bin_dir, shell)
}

/// Everything a stream carried until it closed.
async fn drain(stream: Receiver<Vec<u8>>) -> String {
    let mut bytes = Vec::new();
    while let Ok(chunk) = stream.recv().await {
        bytes.extend(chunk);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Runs `script` in `sh` to its end and returns how it ended and what it
/// printed on each stream.
async fn run(sandbox: &Sandbox, script: &str) -> (ChildExit, String, String) {
    run_spec(sandbox, SpawnSpec::new("/bin/sh").args(["-c", script])).await
}

async fn run_spec(sandbox: &Sandbox, spec: SpawnSpec) -> (ChildExit, String, String) {
    tokio::time::timeout(BOUND, async {
        let mut child = sandbox.spawn(spec).await.expect("the process starts");
        let stdout = drain(child.take_stdout().expect("stdout is piped"));
        let stderr = drain(child.take_stderr().expect("stderr is piped"));
        let (out, err) = tokio::join!(stdout, stderr);
        (child.wait().await, out, err)
    })
    .await
    .expect("the process ends within its bound")
}

fn exit_code(exit: &ChildExit) -> Option<i32> {
    match exit {
        ChildExit::Exited(status) => status.code(),
        ChildExit::Killed | ChildExit::Failed(_) => None,
    }
}

/// Whether a process with this id still exists.
fn alive(pid: &str) -> bool {
    std::process::Command::new("kill")
        .args(["-0", pid])
        .stderr(std::process::Stdio::null())
        .status()
        .expect("kill runs")
        .success()
}

#[tokio::test]
async fn a_host_process_streams_its_output_and_reports_its_exit() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let (exit, out, err) = run(&sandbox, "echo out; echo err >&2; exit 3").await;
    assert_eq!(exit_code(&exit), Some(3), "{exit:?}");
    assert_eq!(out, "out\n");
    assert_eq!(err, "err\n");
}

#[tokio::test]
async fn a_process_reads_what_is_sent_to_its_stdin_until_it_is_dropped() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let spec =
        SpawnSpec::new("/bin/cat").stdio(Stdio::pipes(Pipe::Piped, Pipe::Piped, Pipe::Piped));
    let (exit, out) = tokio::time::timeout(BOUND, async {
        let mut child = sandbox.spawn(spec).await.expect("the process starts");
        let stdin = child.take_stdin().expect("stdin is piped");
        let stdout = child.take_stdout().expect("stdout is piped");
        stdin.send(b"fed ".to_vec()).await.unwrap();
        stdin.send(b"through".to_vec()).await.unwrap();
        drop(stdin);
        (child.wait().await, drain(stdout).await)
    })
    .await
    .expect("cat ends once its input closes");
    assert!(exit.success(), "{exit:?}");
    assert_eq!(out, "fed through");
}

#[tokio::test]
async fn wait_answers_the_same_before_and_after_the_exit_and_to_every_caller() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let mut child = sandbox
        .spawn(SpawnSpec::new("/bin/sh").args(["-c", "exit 7"]))
        .await
        .unwrap();
    let (first, second) = tokio::join!(child.wait(), child.wait());
    assert_eq!(first, second);
    assert_eq!(exit_code(&first), Some(7));
    assert_eq!(
        child.wait().await,
        first,
        "a late wait gets the same answer"
    );
    drop((child.take_stdout(), child.take_stderr()));
}

#[tokio::test]
async fn kill_ends_the_whole_process_tree() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let mut child = sandbox
        .spawn(SpawnSpec::new("/bin/sh").args(["-c", "sleep 300 & echo $!; wait"]))
        .await
        .expect("the process starts");
    let stdout = child.take_stdout().unwrap();
    let grandchild = tokio::time::timeout(BOUND, stdout.recv())
        .await
        .expect("the descendant reports its id")
        .expect("stdout is open");
    let grandchild = String::from_utf8(grandchild).unwrap().trim().to_string();
    let grandchild_sandbox_pid: u32 = grandchild.parse().expect("numeric grandchild pid");
    let grandchild_host = sandbox
        .resolve_host_pid(grandchild_sandbox_pid)
        .await
        .expect("the descendant runs")
        .to_string();
    assert!(alive(&grandchild_host), "the descendant runs");

    child.kill().await.expect("the tree is killed");
    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("the killed process is waited for");
    assert!(!exit.success(), "{exit:?}");
    tokio::time::timeout(BOUND, async {
        while alive(&grandchild_host) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the descendant is gone with its parent");
    child
        .kill()
        .await
        .expect("killing an ended tree does nothing");
}

/// A grant changed through the sandbox's handle applies to the next spawn
/// and to none already running.
#[tokio::test]
async fn live_grants_apply_to_the_next_spawn() {
    let (_work, work) = canonical_tempdir();
    let (_target, target) = canonical_tempdir();
    let file = target.join("written");
    let script = format!("touch {}", file.display());
    let sandbox = host_sandbox(&work).await;

    let (exit, ..) = run(&sandbox, &script).await;
    assert!(!exit.success(), "nothing grants the directory yet");
    assert!(!file.exists());

    sandbox.grants().add_writable(&target);
    let (exit, ..) = run(&sandbox, &script).await;
    assert!(exit.success(), "{exit:?}");
    assert!(file.exists());

    std::fs::remove_file(&file).unwrap();
    sandbox.grants().revoke(&target);
    let (exit, ..) = run(&sandbox, &script).await;
    assert!(!exit.success(), "the revoked grant no longer applies");
    assert!(!file.exists());
}

/// A writable directory executes what it holds, and a readable one reads.
#[tokio::test]
async fn writable_directories_execute_and_readable_ones_read() {
    use std::os::unix::fs::PermissionsExt as _;
    let (_work, work) = canonical_tempdir();
    let (_writable, writable) = canonical_tempdir();
    let (_readable, readable) = canonical_tempdir();
    for dir in [&writable, &readable] {
        let script = dir.join("tool.sh");
        std::fs::write(&script, "#!/bin/sh\necho ran\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let sandbox = host_sandbox(&work).await;
    sandbox.grants().add_writable(&writable);
    sandbox.grants().add_readable(&readable);

    let (exit, out, _) = run_spec(
        &sandbox,
        SpawnSpec::new(writable.join("tool.sh").to_str().unwrap()),
    )
    .await;
    assert!(exit.success(), "{exit:?}");
    assert_eq!(out, "ran\n");
    let (_, out, _) = run(
        &sandbox,
        &format!("cat {}", readable.join("tool.sh").display()),
    )
    .await;
    assert!(out.contains("echo ran"), "a readable path reads: {out}");
}

/// A sandbox derived from another never writes what only the parent may.
#[tokio::test]
async fn a_derived_sandbox_cannot_widen_its_parent() {
    let (_work, work) = canonical_tempdir();
    let (_parents, parents) = canonical_tempdir();
    let (_owns, owns) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    sandbox.grants().add_writable(&parents);
    let child = sandbox.derived(GrantSnapshot {
        writable: vec![owns.clone()],
        ..GrantSnapshot::default()
    });

    let touch = |dir: &Path| format!("touch {}", dir.join("f").display());
    let (exit, ..) = run(&child, &touch(&owns)).await;
    assert!(
        exit.success(),
        "the derived sandbox writes its own: {exit:?}"
    );
    let (exit, ..) = run(&child, &touch(&parents)).await;
    assert!(
        !exit.success(),
        "the parent's writable path is not the child's"
    );
    assert!(!parents.join("f").exists());
    let (exit, ..) = run(&sandbox, &touch(&parents)).await;
    assert!(exit.success(), "the parent keeps its own: {exit:?}");
    assert!(parents.join("f").exists());
}

/// The spec's environment leads the source's, which leads the sandbox's.
#[tokio::test]
async fn environment_layers_resolve_spec_over_source_over_sandbox() {
    let (_work, work) = canonical_tempdir();
    let pair = |name: &str, value: &str| (name.to_string(), value.to_string());
    let sandbox = host_sandbox(&work)
        .await
        .with_environment(vec![pair("LAYER_A", "sandbox"), pair("LAYER_B", "sandbox")])
        .with_env_source(vec![pair("LAYER_B", "source"), pair("LAYER_C", "source")]);
    let spec = SpawnSpec::new("/bin/sh")
        .args(["-c", "echo $LAYER_A $LAYER_B $LAYER_C"])
        .env([pair("LAYER_C", "spec")]);
    let (exit, out, _) = run_spec(&sandbox, spec).await;
    assert!(exit.success(), "{exit:?}");
    assert_eq!(out, "sandbox source spec\n");
}

/// A space's variables lead the source's and the sandbox's and yield to the
/// spec's, and a sandbox derived from the space's carries none of them.
#[tokio::test]
async fn the_space_environment_leads_the_source_and_yields_to_the_spec() {
    let (_work, work) = canonical_tempdir();
    let (tmp, cache) = (work.join("tmp"), work.join("cache"));
    let pair = |name: &str, value: &str| (name.to_string(), value.to_string());
    let parent = host_sandbox(&work)
        .await
        .with_environment(vec![
            pair("SPACE_TMP", "sandbox"),
            pair("SPACE_CACHE", "sandbox"),
            pair("SPACE_HOME", "sandbox"),
        ])
        .with_env_source(vec![
            pair("SPACE_CACHE", "source"),
            pair("SPACE_HOME", "source"),
        ]);
    let child = parent
        .derived(GrantSnapshot::default())
        .with_space_environment(vec![
            ("SPACE_TMP".to_string(), tmp.clone()),
            ("SPACE_CACHE".to_string(), cache.clone()),
            ("SPACE_HOME".to_string(), work.join("home")),
        ]);
    let spec = || {
        SpawnSpec::new("/bin/sh")
            .args(["-c", "echo $SPACE_TMP $SPACE_CACHE $SPACE_HOME"])
            .env([pair("SPACE_HOME", "spec")])
    };
    let (exit, out, _) = run_spec(&child, spec()).await;
    assert!(exit.success(), "{exit:?}");
    assert_eq!(out, format!("{} {} spec\n", tmp.display(), cache.display()));

    let nested = child.derived(GrantSnapshot::default());
    let (exit, out, _) = run_spec(&nested, spec()).await;
    assert!(exit.success(), "{exit:?}");
    assert_eq!(
        out, "sandbox source spec\n",
        "a derived sandbox has no space variables of its parent's"
    );
}

/// A container exec that records its script, prints once and then waits for
/// the kill switch.
struct HangingExec {
    scripts: Arc<Mutex<Vec<String>>>,
}

impl ContainerExec for HangingExec {
    fn exec(
        &self,
        _container_id: &str,
        _script: &str,
        _working_dir: &str,
        _kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        _lifetime: crate::ExecLifetime,
    ) -> impl std::future::Future<Output = Result<ContainerExecOutcome, String>> + Send {
        std::future::ready(Err("the spawn layer streams its execs".into()))
    }

    fn exec_streamed(
        &self,
        _container_id: &str,
        script: &str,
        _working_dir: &str,
        kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        stdout: Sender<Vec<u8>>,
        _lifetime: crate::ExecLifetime,
    ) -> impl std::future::Future<Output = Result<ContainerExecOutcome, String>> + Send {
        self.scripts.lock().unwrap().push(script.to_string());
        async move {
            let _ = stdout.send(b"started\n".to_vec()).await;
            let _ = kill_rx.recv().await;
            Ok(ContainerExecOutcome::Killed)
        }
    }
}

fn container_sandbox(scripts: &Arc<Mutex<Vec<String>>>, working_dir: &Path) -> Sandbox {
    let runtime = ContainerShellRuntime::new(
        "aither-test-spawn",
        HostRoute::new(
            "host.docker.internal",
            std::net::IpAddr::from([127, 0, 0, 1]),
        )
        .expect("loopback is routable"),
        AnyContainerExec::new(Arc::new(HangingExec {
            scripts: scripts.clone(),
        })),
    );
    Sandbox::new(
        Backend::Container {
            runtime,
            launch: container_launch(),
        },
        TokioGlobal,
        working_dir,
    )
}

#[tokio::test]
async fn a_container_process_streams_and_kill_ends_its_exec() {
    let (_work, work) = canonical_tempdir();
    let scripts = Arc::new(Mutex::new(Vec::new()));
    let pair = |name: &str, value: &str| (name.to_string(), value.to_string());
    let sandbox = container_sandbox(&scripts, &work)
        .with_env_source(vec![pair("FROM_SOURCE", "source-value")]);
    let spec = SpawnSpec::new("long-job")
        .args(["--flag"])
        .env([pair("FROM_SPEC", "spec-value")]);
    let mut child: SandboxedChild = sandbox.spawn(spec).await.expect("the exec starts");
    let stdout = child.take_stdout().unwrap();
    let first = tokio::time::timeout(BOUND, stdout.recv())
        .await
        .expect("the exec prints")
        .expect("stdout is open");
    assert_eq!(first, b"started\n");

    let script = scripts.lock().unwrap().join("\n");
    assert!(script.contains("long-job --flag"), "{script}");
    assert!(
        script.contains("FROM_SPEC") && script.contains("spec-value"),
        "{script}"
    );
    assert!(
        script.contains("FROM_SOURCE") && script.contains("source-value"),
        "{script}"
    );

    child.kill().await.expect("the exec is killed");
    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("the killed exec is waited for");
    assert_eq!(exit, ChildExit::Killed);
    assert_eq!(child.wait().await, ChildExit::Killed);
}

/// A container process given no stdin pipe reads the null device, as a host
/// process does: its exec's attached stream is a pipe even when nothing feeds
/// it, so the script reads `/dev/null` first; a piped one reads the stream.
#[tokio::test]
async fn an_unpiped_container_stdin_is_the_null_device() {
    let (_work, work) = canonical_tempdir();
    let redirect =
        super::script_reading(Pipe::Null, String::new()).expect("the null stdin redirect renders");
    for (stdin, redirected) in [(Pipe::Null, true), (Pipe::Piped, false)] {
        let scripts = Arc::new(Mutex::new(Vec::new()));
        let spec = SpawnSpec::new("job").stdio(Stdio::pipes(stdin, Pipe::Piped, Pipe::Piped));
        let mut child = container_sandbox(&scripts, &work)
            .spawn(spec)
            .await
            .expect("the exec starts");
        let stdout = child.take_stdout().unwrap();
        tokio::time::timeout(BOUND, stdout.recv())
            .await
            .expect("the exec prints")
            .expect("stdout is open");
        let script = scripts.lock().unwrap().join("\n");
        assert_eq!(
            script.contains(redirect.trim_end()),
            redirected,
            "{stdin:?}: {script}"
        );
        child.kill().await.expect("the exec is killed");
    }
}

/// A container exec that records how it was started, reports the descendants
/// it killed and, for a background exec, that its stdin blocked.
struct ReportingExec {
    started: Arc<Mutex<Vec<(String, bool)>>>,
    killed: Vec<crate::JobProcess>,
}

impl ContainerExec for ReportingExec {
    fn exec(
        &self,
        _container_id: &str,
        _script: &str,
        _working_dir: &str,
        _kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        _lifetime: crate::ExecLifetime,
    ) -> impl std::future::Future<Output = Result<ContainerExecOutcome, String>> + Send {
        std::future::ready(Err("the spawn layer streams its execs".into()))
    }

    async fn exec_streamed(
        &self,
        _container_id: &str,
        script: &str,
        _working_dir: &str,
        _kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        _stdout: Sender<Vec<u8>>,
        lifetime: crate::ExecLifetime,
    ) -> Result<ContainerExecOutcome, String> {
        let foreground = matches!(lifetime, crate::ExecLifetime::Foreground { .. });
        self.started
            .lock()
            .unwrap()
            .push((script.to_string(), foreground));
        if let crate::ExecLifetime::Background { stdin_blocked, .. } = lifetime {
            let _ = stdin_blocked.send(crate::StdinWatchSignal::Blocked).await;
        }
        Ok(ContainerExecOutcome::Completed {
            output: std::process::Output {
                status: std::os::unix::process::ExitStatusExt::from_raw(0),
                stdout: Vec::new(),
                stderr: Vec::new(),
            },
            killed: self.killed.clone(),
        })
    }
}

fn reporting_sandbox(
    exec: ReportingExec,
    working_dir: &Path,
    mount: Option<crate::MountRoot>,
) -> Sandbox {
    let mut runtime = ContainerShellRuntime::new(
        "aither-test-reporting",
        HostRoute::new(
            "host.docker.internal",
            std::net::IpAddr::from([127, 0, 0, 1]),
        )
        .expect("loopback is routable"),
        AnyContainerExec::new(Arc::new(exec)),
    );
    if let Some(mount) = mount {
        runtime = runtime.with_workspace_mount(mount);
    }
    Sandbox::new(
        Backend::Container {
            runtime,
            launch: container_launch(),
        },
        TokioGlobal,
        working_dir,
    )
}

#[tokio::test]
async fn a_foreground_container_child_reports_the_descendants_its_exec_killed() {
    let (_work, work) = canonical_tempdir();
    let started = Arc::new(Mutex::new(Vec::new()));
    let survivor = crate::JobProcess {
        pid: 7,
        name: "sleep".to_string(),
    };
    let sandbox = reporting_sandbox(
        ReportingExec {
            started: started.clone(),
            killed: vec![survivor.clone()],
        },
        &work,
        None,
    );
    let child = sandbox
        .spawn(SpawnSpec::script("sleep 300 &").lifetime(crate::TreeLifetime::Foreground))
        .await
        .expect("the exec starts");
    assert!(child.wait().await.success());
    assert_eq!(
        child.descendants_killed().await,
        crate::Descendants::Killed(vec![survivor])
    );
    assert!(started.lock().unwrap()[0].1, "the exec is a foreground one");
}

#[tokio::test]
async fn a_background_container_child_signals_a_blocked_stdin() {
    let (_work, work) = canonical_tempdir();
    let started = Arc::new(Mutex::new(Vec::new()));
    let sandbox = reporting_sandbox(
        ReportingExec {
            started: started.clone(),
            killed: Vec::new(),
        },
        &work,
        None,
    );
    let mut child = sandbox
        .spawn(SpawnSpec::script("cat").stdio(Stdio::pipes(Pipe::Piped, Pipe::Piped, Pipe::Piped)))
        .await
        .expect("the exec starts");
    let signals = child.take_stdin_blocked().expect("stdin is watched");
    let signal = tokio::time::timeout(BOUND, signals.recv())
        .await
        .expect("the watch reports")
        .expect("the watch is open");
    assert!(
        matches!(signal, crate::StdinWatchSignal::Blocked),
        "{signal:?}"
    );
    assert!(
        !started.lock().unwrap()[0].1,
        "the exec is a background one"
    );
}

#[tokio::test]
async fn a_container_setup_runs_outside_the_sandbox_that_a_confined_child_gets() {
    let (_work, work) = canonical_tempdir();
    let space = work.join("space");
    std::fs::create_dir(&space).unwrap();
    let started = Arc::new(Mutex::new(Vec::new()));
    let mount = crate::MountRoot::new(
        work.clone(),
        crate::ContainerPath::new("/workspace").unwrap(),
    );
    let parent = reporting_sandbox(
        ReportingExec {
            started: started.clone(),
            killed: Vec::new(),
        },
        &work,
        Some(mount),
    );
    let child = parent
        .derived(GrantSnapshot {
            writable: vec![space.clone()],
            ..GrantSnapshot::default()
        })
        .with_priority(heel::ProcessPriority::new(
            heel::CpuPriority::Nice(heel::NiceLevel::new(5).unwrap()),
            heel::IoPriority::Normal,
        ));
    let spec = SpawnSpec::script("make")
        .grants([super::SpawnGrant::Container {
            path: crate::ContainerPath::new("/tmp/aither-test.fifo").unwrap(),
            access: heel::Access::WRITE,
        }])
        .ipc(Some(heel::IpcRouter::new().register(Probe)));
    let process = child.spawn(spec).await.expect("the exec starts");
    assert!(process.wait().await.success());

    let script = started.lock().unwrap()[0].0.clone();
    assert!(script.starts_with("AITHER_IPC_BIN="), "{script}");
    assert!(
        script.contains(
            r#"--commands '{"probe":{"positional_args":[],"raw_args":false,"stdin_arg":null}}'"#
        ),
        "{script}"
    );
    assert!(
        script.contains("run --process-isolation subreaper --working-dir '/workspace' "),
        "{script}"
    );
    assert!(script.contains("--grant '/workspace/space=rw'"), "{script}");
    assert!(
        script.contains("--grant '/tmp/aither-test.fifo=rw'"),
        "{script}"
    );
    assert!(
        script.contains(" --ipc-endpoint 'tcp://host.docker.internal:"),
        "{script}"
    );
    assert!(
        script.contains(" --grant \"$AITHER_IPC_DIR=rx\" --nice 5 "),
        "{script}"
    );
}

/// A container child exports its space's variables with each directory as
/// the container spells it, after the source's exports and before the
/// spec's, and a sandbox derived from it exports none of them.
#[tokio::test]
async fn a_container_child_exports_its_space_environment_through_the_mount() {
    let (_work, work) = canonical_tempdir();
    let space = work.join("space");
    let inner = space.join("inner");
    std::fs::create_dir_all(&inner).unwrap();
    let started = Arc::new(Mutex::new(Vec::new()));
    let mount = crate::MountRoot::new(
        work.clone(),
        crate::ContainerPath::new("/workspace").unwrap(),
    );
    let pair = |name: &str, value: &str| (name.to_string(), value.to_string());
    let parent = reporting_sandbox(
        ReportingExec {
            started: started.clone(),
            killed: Vec::new(),
        },
        &work,
        Some(mount),
    )
    .with_env_source(vec![pair("TMPDIR", "source-tmp")]);
    let child = parent
        .derived(GrantSnapshot {
            writable: vec![space.clone()],
            ..GrantSnapshot::default()
        })
        .with_working_dir(&space)
        .with_space_environment(vec![
            ("TMPDIR".to_string(), space.join("tmp")),
            ("XDG_CACHE_HOME".to_string(), space.join("cache")),
        ]);
    let spec = || SpawnSpec::script("make").env([pair("TMPDIR", "spec-tmp")]);
    let process = child.spawn(spec()).await.expect("the exec starts");
    assert!(process.wait().await.success());
    let nested = child
        .derived(GrantSnapshot {
            writable: vec![inner.clone()],
            ..GrantSnapshot::default()
        })
        .with_working_dir(&inner);
    let process = nested.spawn(spec()).await.expect("the exec starts");
    assert!(process.wait().await.success());

    let scripts: Vec<String> = started
        .lock()
        .unwrap()
        .iter()
        .map(|(script, _)| script.clone())
        .collect();
    let script = &scripts[0];
    let at = |needle: &str| {
        script
            .find(needle)
            .unwrap_or_else(|| panic!("{needle} is exported: {script}"))
    };
    assert!(
        at("source-tmp") < at("/workspace/space/tmp")
            && at("/workspace/space/tmp") < at("spec-tmp"),
        "the space's exports follow the source's and precede the spec's: {script}"
    );
    assert!(
        script.contains("export XDG_CACHE_HOME=") && script.contains("/workspace/space/cache"),
        "{script}"
    );
    assert!(
        !script.contains(&space.join("cache").display().to_string()),
        "the container sees no host spelling: {script}"
    );
    let nested_script = &scripts[1];
    assert!(
        !nested_script.contains("XDG_CACHE_HOME")
            && !nested_script.contains("/workspace/space/tmp"),
        "a derived sandbox exports no space variables of its parent's: {nested_script}"
    );
}

/// A command a spawn's router offers.
struct Probe;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ProbeArgs {}

impl heel::IpcCommand for Probe {
    fn name(&self) -> std::borrow::Cow<'static, str> {
        "probe".into()
    }
    type Args = ProbeArgs;
    type Response = String;
    fn handle(
        &self,
        _args: ProbeArgs,
        _context: heel::IpcContext,
    ) -> impl Future<Output = Result<String, heel::IpcError>> {
        std::future::ready(Ok("probe_ok".into()))
    }
}

#[tokio::test]
async fn a_confined_container_child_starts_where_it_was_asked_inside_its_own_sandbox() {
    let (_work, work) = canonical_tempdir();
    let space = work.join("space");
    let start = space.join("sub");
    std::fs::create_dir_all(&start).unwrap();
    let started = Arc::new(Mutex::new(Vec::new()));
    let mount = crate::MountRoot::new(
        work.clone(),
        crate::ContainerPath::new("/workspace").unwrap(),
    );
    let parent = reporting_sandbox(
        ReportingExec {
            started: started.clone(),
            killed: Vec::new(),
        },
        &work,
        Some(mount),
    );
    let child = parent
        .derived(GrantSnapshot {
            writable: vec![space.clone()],
            ..GrantSnapshot::default()
        })
        .with_working_dir(&space);
    let process = child
        .spawn(SpawnSpec::script("make").cwd(&start))
        .await
        .expect("the exec starts");
    assert!(process.wait().await.success());

    let script = started.lock().unwrap()[0].0.clone();
    assert!(
        script.contains("run --process-isolation subreaper --working-dir '/workspace/space' "),
        "the sandbox is rooted at the child's own directory: {script}"
    );
    assert!(
        script.contains("sh -c 'cd '\"'\"'/workspace/space/sub'\"'\"' || exit 1\n"),
        "the start directory is entered inside it: {script}"
    );
}

#[tokio::test]
async fn each_backend_refuses_the_grant_and_command_it_cannot_honour() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let error = sandbox
        .spawn(
            SpawnSpec::new("/bin/true").grants([super::SpawnGrant::Container {
                path: crate::ContainerPath::new("/tmp/fifo").unwrap(),
                access: heel::Access::WRITE,
            }]),
        )
        .await
        .expect_err("a host path is the only one the host honours");
    assert!(
        matches!(
            error,
            super::SpawnError::Unsupported {
                backend: "host",
                ..
            }
        ),
        "{error}"
    );
    let error = sandbox
        .spawn(SpawnSpec::script("true"))
        .await
        .expect_err("the host has no managed shell");
    assert!(
        matches!(
            error,
            super::SpawnError::Unsupported {
                backend: "host",
                ..
            }
        ),
        "{error}"
    );
}

#[tokio::test]
async fn a_foreground_host_child_reports_the_descendants_it_killed() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let spec = SpawnSpec::new("/bin/sh")
        .args(["-c", "sleep 300 & sleep 300 & sleep 0.05; exit 0"])
        .lifetime(crate::TreeLifetime::Foreground);
    let child = sandbox.spawn(spec).await.expect("the process starts");
    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("the process ends");
    assert!(exit.success(), "{exit:?}");
    let crate::Descendants::Killed(killed) = child.descendants_killed().await else {
        panic!("a host child's descendants are observed");
    };
    assert_eq!(killed.len(), 2, "{killed:?}");
    assert!(
        killed.iter().all(|process| process.name.contains("sleep")),
        "{killed:?}"
    );
}

#[tokio::test]
async fn a_background_host_child_signals_a_blocked_stdin() {
    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let spec =
        SpawnSpec::new("/bin/cat").stdio(Stdio::pipes(Pipe::Piped, Pipe::Piped, Pipe::Piped));
    let mut child = sandbox.spawn(spec).await.expect("the process starts");
    let signals = child.take_stdin_blocked().expect("stdin is watched");
    let stdin = child.take_stdin().expect("stdin is piped");
    let signal = tokio::time::timeout(BOUND, signals.recv())
        .await
        .expect("the watch reports")
        .expect("the watch is open");
    assert!(
        matches!(signal, crate::StdinWatchSignal::Blocked),
        "{signal:?}"
    );
    drop(stdin);
    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("cat ends at EOF");
    assert!(exit.success(), "{exit:?}");
}

struct PtyMockExec {
    initial_size: Arc<Mutex<Option<(u16, u16)>>>,
    resizes: Arc<Mutex<Vec<(u16, u16)>>>,
    received_stdin: Arc<Mutex<Vec<u8>>>,
    pid: u32,
}

impl ContainerExec for PtyMockExec {
    fn exec(
        &self,
        _container_id: &str,
        _script: &str,
        _working_dir: &str,
        _kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        _lifetime: crate::ExecLifetime,
    ) -> impl std::future::Future<Output = Result<ContainerExecOutcome, String>> + Send {
        std::future::ready(Err("pty mock handles exec_pty".into()))
    }

    fn exec_streamed(
        &self,
        _container_id: &str,
        _script: &str,
        _working_dir: &str,
        _kill_rx: Receiver<()>,
        _stdin_rx: Receiver<Vec<u8>>,
        _stdout: Sender<Vec<u8>>,
        _lifetime: crate::ExecLifetime,
    ) -> impl std::future::Future<Output = Result<ContainerExecOutcome, String>> + Send {
        std::future::ready(Err("pty mock handles exec_pty".into()))
    }

    async fn exec_pty(
        &self,
        _container_id: &str,
        _script: &str,
        _working_dir: &str,
        kill_rx: Receiver<()>,
        stdin_rx: Receiver<Vec<u8>>,
        output: Sender<Vec<u8>>,
        pty: crate::ContainerPty,
    ) -> Result<ContainerExecOutcome, String> {
        *self.initial_size.lock().unwrap() = Some((pty.cols, pty.rows));
        if let Some(pid_tx) = pty.pid {
            let _ = pid_tx.send(self.pid).await;
        }
        let _ = output.send(b"ready\r\n".to_vec()).await;
        loop {
            tokio::select! {
                _ = kill_rx.recv() => {
                    return Ok(ContainerExecOutcome::Killed);
                }
                req = pty.resize_rx.recv() => {
                    if let Ok((cols, rows, reply)) = req {
                        self.resizes.lock().unwrap().push((cols, rows));
                        let _ = reply.send(Ok(())).await;
                    }
                }
                input = stdin_rx.recv() => {
                    match input {
                        Ok(bytes) => {
                            self.received_stdin.lock().unwrap().extend_from_slice(&bytes);
                            let _ = output.send(bytes).await;
                            if self.received_stdin.lock().unwrap().ends_with(b"quit") {
                                return Ok(ContainerExecOutcome::Completed {
                                    output: std::process::Output {
                                        status: std::os::unix::process::ExitStatusExt::from_raw(0),
                                        stdout: Vec::new(),
                                        stderr: Vec::new(),
                                    },
                                    killed: Vec::new(),
                                });
                            }
                        }
                        Err(_) => {
                            return Ok(ContainerExecOutcome::Completed {
                                output: std::process::Output {
                                    status: std::os::unix::process::ExitStatusExt::from_raw(0),
                                    stdout: Vec::new(),
                                    stderr: Vec::new(),
                                },
                                killed: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn container_pty_child_streams_io_forwards_resize_and_skips_stdin_watch() {
    let (_work, work) = canonical_tempdir();
    let initial_size = Arc::new(Mutex::new(None));
    let resizes = Arc::new(Mutex::new(Vec::new()));
    let received_stdin = Arc::new(Mutex::new(Vec::new()));
    let exec = PtyMockExec {
        initial_size: initial_size.clone(),
        resizes: resizes.clone(),
        received_stdin: received_stdin.clone(),
        pid: 7777,
    };
    let runtime = ContainerShellRuntime::new(
        "aither-test-pty",
        HostRoute::new(
            "host.docker.internal",
            std::net::IpAddr::from([127, 0, 0, 1]),
        )
        .expect("loopback is routable"),
        AnyContainerExec::new(Arc::new(exec)),
    );
    let sandbox = Sandbox::new(
        Backend::Container {
            runtime,
            launch: container_launch(),
        },
        TokioGlobal,
        &work,
    );

    let mut child = sandbox
        .spawn(SpawnSpec::script("interactive-tui").stdio(Stdio::pty(120, 40)))
        .await
        .expect("pty spawn succeeds");
    assert_eq!(child.id(), 7777);
    assert!(
        child.take_stderr().is_none(),
        "PTY merges output onto stdout"
    );
    assert!(
        child.take_stdin_blocked().is_none(),
        "PTY skips pipe stdin_watch"
    );

    let stdout = child.take_stdout().expect("pty stdout is piped");
    let stdin = child.take_stdin().expect("pty stdin is piped");
    let first = tokio::time::timeout(BOUND, stdout.recv())
        .await
        .expect("banner arrives")
        .expect("stream open");
    assert_eq!(first, b"ready\r\n");
    assert_eq!(*initial_size.lock().unwrap(), Some((120, 40)));

    assert!(matches!(
        child.resize(0, 24).await,
        Err(super::PtyResizeError::InvalidSize { cols: 0, rows: 24 })
    ));
    child.resize(80, 24).await.expect("resize succeeds");
    assert_eq!(*resizes.lock().unwrap(), vec![(80, 24)]);

    stdin.send(b"quit".to_vec()).await.expect("stdin writes");
    let echoed = tokio::time::timeout(BOUND, stdout.recv())
        .await
        .expect("echo arrives")
        .expect("stream open");
    assert_eq!(echoed, b"quit");
    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("child exits");
    assert!(exit.success(), "{exit:?}");
}

#[tokio::test]
async fn ssh_backend_refuses_pty_with_unsupported() {
    let (_work, work) = canonical_tempdir();
    let server = crate::SshServer {
        name: "test".to_string(),
        target: "example.invalid".to_string(),
    };
    let launch = crate::RemoteLaunch::new(
        crate::ContainerPath::new("/opt/tools/bin").unwrap(),
        crate::ContainerPath::new("/opt/tools/bin/bash").unwrap(),
    );
    let sandbox = Sandbox::new(
        Backend::Ssh {
            server,
            heel: None,
            launch,
        },
        TokioGlobal,
        &work,
    );
    let err = sandbox
        .spawn(SpawnSpec::script("vim").stdio(Stdio::pty(80, 24)))
        .await
        .expect_err("SSH refuses PTY");
    assert!(
        matches!(err, super::SpawnError::Unsupported { backend: "ssh", .. }),
        "{err}"
    );
}

#[tokio::test]
async fn a_host_pty_child_round_trips_io_resizes_and_skips_stdin_watch() {
    async fn read_until(stdout: &Receiver<Vec<u8>>, buf: &mut String, needle: &str) {
        tokio::time::timeout(BOUND, async {
            while !buf.contains(needle) {
                let chunk = stdout.recv().await.expect("pty output stays open");
                buf.push_str(&String::from_utf8_lossy(&chunk));
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {needle:?}; got {buf:?}"));
    }

    let (_work, work) = canonical_tempdir();
    let sandbox = host_sandbox(&work).await;
    let script = "stty -echo; stty size; trap 'stty size; exit 0' WINCH; read line; printf 'got:%s\\n' \"$line\"; sleep 10 & wait";
    let mut child = sandbox
        .spawn(
            SpawnSpec::new("/bin/sh")
                .args(["-c", script])
                .stdio(Stdio::pty(90, 30)),
        )
        .await
        .expect("host PTY spawn succeeds");

    assert!(
        child.take_stderr().is_none(),
        "PTY merges output onto stdout"
    );
    assert!(
        child.take_stdin_blocked().is_none(),
        "PTY skips pipe stdin_watch"
    );

    let stdout = child.take_stdout().expect("pty stdout is piped");
    let stdin = child.take_stdin().expect("pty stdin is piped");
    let mut collected = String::new();
    read_until(&stdout, &mut collected, "30 90").await;

    stdin.send(b"hello\n".to_vec()).await.expect("write line");
    read_until(&stdout, &mut collected, "got:hello").await;

    child.resize(110, 42).await.expect("resize delivers WINCH");
    read_until(&stdout, &mut collected, "42 110").await;

    let exit = tokio::time::timeout(BOUND, child.wait())
        .await
        .expect("child exits after WINCH trap");
    assert!(exit.success(), "{exit:?}");
}
