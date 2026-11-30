//! Structured diagnostic snapshot types and Askama rendering for one-shot `debug crash` runs.

use std::fmt;
use std::time::Duration;

use askama::Template;
use serde::{Deserialize, Serialize};

use crate::output::truncate_tail_utf8;
use crate::snapshot::SourceSnippet;

/// Default number of disassembled instructions captured around the faulting PC.
pub const DEFAULT_CRASH_DISASM_LINES: usize = 16;

/// Default bounded execution timeout for a one-shot `debug crash` run.
pub const DEFAULT_CRASH_TIMEOUT: Duration = Duration::from_secs(30);

/// Default maximum retained tail bytes per output stream (`stdout` / `stderr`) in a [`CrashSnapshot`].
pub const DEFAULT_CRASH_OUTPUT_MAX_BYTES: usize = 8 * 1024;

/// How the target process ended during a one-shot `debug crash` run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum CrashOutcome {
    /// Target stopped on a fatal signal or exception.
    Crashed {
        /// Signal or exception label (for example `SIGSEGV`, `SIGABRT`, `EXC_BAD_ACCESS`).
        signal: String,
        /// Optional additional stop or exception detail from the debugger.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// Target exited without hitting a crash signal.
    Exited {
        /// Process exit code, when reported.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i64>,
    },
    /// Target exceeded the bounded timeout and was terminated.
    TimedOut {
        /// Configured timeout in milliseconds that elapsed.
        timeout_ms: u64,
    },
}

/// One stack frame in a [`CrashSnapshot`] backtrace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashFrame {
    /// 0-based frame index (`0` = innermost faulting frame).
    pub index: usize,
    /// Program counter or return address for this frame, when reported (for example `0x100003f40`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// Function or symbol name (or `<unknown>` when stripped).
    pub symbol: String,
    /// Optional binary or shared-library module name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// Source file path, when debug symbols are available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based source line number, when debug symbols are available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

impl fmt::Display for CrashFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.index)?;
        if let Some(addr) = &self.address
            && !addr.is_empty()
        {
            write!(f, " {addr}")?;
        }
        write!(f, " {}", self.symbol)?;
        if let Some(module) = &self.module
            && !module.is_empty()
        {
            write!(f, " ({module})")?;
        }
        if let Some(file) = &self.file
            && !file.is_empty()
        {
            write!(f, " at {file}")?;
            if let Some(line) = self.line
                && line > 0
            {
                write!(f, ":{line}")?;
            }
        }
        Ok(())
    }
}

/// One general-purpose CPU register value captured at the crash point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterValue {
    /// Register name (for example `rip`, `rsp`, `pc`, `sp`, `x0`).
    pub name: String,
    /// Formatted register value (for example `0x0000000100003f40`).
    pub value: String,
}

impl fmt::Display for RegisterValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} = {}", self.name, self.value)
    }
}

/// One disassembled machine instruction around the faulting program counter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisassemblyLine {
    /// Instruction address (for example `0x100003f40`).
    pub address: String,
    /// Optional symbol and byte-offset label (for example `<crash_fn+12>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_offset: Option<String>,
    /// Disassembled mnemonic and operands (for example `ldr w8, [x0]`).
    pub instruction: String,
    /// Whether this instruction is at the faulting program counter.
    #[serde(default)]
    pub current: bool,
}

impl fmt::Display for DisassemblyLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let marker = if self.current { "> " } else { "  " };
        write!(f, "{marker}{}", self.address)?;
        if let Some(sym) = &self.symbol_offset
            && !sym.is_empty()
        {
            write!(f, " {sym}")?;
        }
        write!(f, ": {}", self.instruction)
    }
}

/// Bounded UTF-8 tail of a captured output stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedTail {
    /// Retained tail text (always valid UTF-8).
    pub text: String,
    /// Number of leading bytes dropped to fit the bound (`0` when complete).
    #[serde(default)]
    pub dropped_bytes: usize,
}

impl BoundedTail {
    /// Bounds `text` to at most `max_bytes` from its end on a valid UTF-8 character boundary.
    ///
    /// Returns `None` when `text` is empty or `max_bytes` is `0`.
    #[must_use]
    pub fn from_str_bounded(text: &str, max_bytes: usize) -> Option<Self> {
        if text.is_empty() || max_bytes == 0 {
            return None;
        }
        if text.len() <= max_bytes {
            return Some(Self {
                text: text.to_owned(),
                dropped_bytes: 0,
            });
        }
        let start = truncate_tail_utf8(text, max_bytes);
        let tail = &text[start..];
        if tail.is_empty() {
            return None;
        }
        Some(Self {
            text: tail.to_owned(),
            dropped_bytes: start,
        })
    }
}

/// Structured diagnostic snapshot returned by a one-shot `debug crash` run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashSnapshot {
    /// Target program path or command that was executed.
    pub program: String,
    /// Debugger backend used to capture the snapshot (for example `lldb` or `gdb`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debugger: Option<String>,
    /// How the target ended (signal/exception crash, exit, or timeout).
    pub outcome: CrashOutcome,
    /// Program counter / instruction pointer at the crash point, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pc: Option<String>,
    /// Faulting memory address (for example `si_addr`, `FAR`, or `CR2`), when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fault_address: Option<String>,
    /// Thread identifier or label for the faulting thread, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faulting_thread: Option<String>,
    /// Backtrace frames of the faulting thread (`0` = innermost).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<CrashFrame>,
    /// Optional source-line context around the top faulting frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_snippet: Option<SourceSnippet>,
    /// General-purpose register values at the crash point.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub registers: Vec<RegisterValue>,
    /// Disassembly window around the faulting instruction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disassembly: Vec<DisassemblyLine>,
    /// Bounded tail of captured target standard output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stdout: Option<BoundedTail>,
    /// Bounded tail of captured target standard error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr: Option<BoundedTail>,
}

impl CrashSnapshot {
    /// Renders this crash snapshot into concise natural language via a typed Askama template.
    ///
    /// # Panics
    ///
    /// Panics only if the compiled-in Askama crash template fails to render.
    #[must_use]
    pub fn render(&self) -> String {
        CrashTemplate { crash: self }
            .render()
            .expect("debug crash template must render")
    }
}

#[derive(Template)]
#[template(path = "crash.txt", escape = "none")]
struct CrashTemplate<'a> {
    crash: &'a CrashSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::SourceLine;
    use crate::tool::DebugResult;

    #[test]
    fn bounded_tail_preserves_utf8_boundaries_across_cjk() {
        assert_eq!(BoundedTail::from_str_bounded("", 64), None);
        assert_eq!(BoundedTail::from_str_bounded("abc", 0), None);

        let full = BoundedTail::from_str_bounded("ok\n", 16).unwrap();
        assert_eq!(full.text, "ok\n");
        assert_eq!(full.dropped_bytes, 0);

        // Chinese, Japanese, and Korean multibyte characters (3 bytes each in UTF-8).
        let cjk = "中文日本語한국어";
        let tail = BoundedTail::from_str_bounded(cjk, 10).unwrap();
        assert_eq!(tail.text, "한국어");
        assert_eq!(tail.dropped_bytes, cjk.len() - tail.text.len());
        assert!(tail.text.len() <= 10);
    }

    fn sample_crashed_snapshot() -> CrashSnapshot {
        CrashSnapshot {
            program: "./target/debug/crasher".to_owned(),
            debugger: Some("lldb".to_owned()),
            outcome: CrashOutcome::Crashed {
                signal: "SIGSEGV".to_owned(),
                detail: Some("EXC_BAD_ACCESS (code=1, address=0x0)".to_owned()),
            },
            pc: Some("0x100003f40".to_owned()),
            fault_address: Some("0x0".to_owned()),
            faulting_thread: Some("thread #1 (main)".to_owned()),
            frames: vec![
                CrashFrame {
                    index: 0,
                    address: Some("0x100003f40".to_owned()),
                    symbol: "deref_null".to_owned(),
                    module: Some("crasher".to_owned()),
                    file: Some("src/main.rs".to_owned()),
                    line: Some(14),
                },
                CrashFrame {
                    index: 1,
                    address: Some("0x100003f80".to_owned()),
                    symbol: "main".to_owned(),
                    module: Some("crasher".to_owned()),
                    file: Some("src/main.rs".to_owned()),
                    line: Some(20),
                },
            ],
            source_snippet: Some(SourceSnippet {
                path: "src/main.rs".to_owned(),
                lines: vec![
                    SourceLine {
                        line: 13,
                        current: false,
                        text: "    let ptr: *const u32 = std::ptr::null();".to_owned(),
                    },
                    SourceLine {
                        line: 14,
                        current: true,
                        text: "    unsafe { std::ptr::read_volatile(ptr) }".to_owned(),
                    },
                ],
            }),
            registers: vec![
                RegisterValue {
                    name: "x0".to_owned(),
                    value: "0x0000000000000000".to_owned(),
                },
                RegisterValue {
                    name: "x1".to_owned(),
                    value: "0x000000016fdfe9a0".to_owned(),
                },
                RegisterValue {
                    name: "sp".to_owned(),
                    value: "0x000000016fdfe900".to_owned(),
                },
                RegisterValue {
                    name: "pc".to_owned(),
                    value: "0x0000000100003f40".to_owned(),
                },
                RegisterValue {
                    name: "lr".to_owned(),
                    value: "0x0000000100003f80".to_owned(),
                },
            ],
            disassembly: vec![
                DisassemblyLine {
                    address: "0x100003f3c".to_owned(),
                    symbol_offset: Some("<deref_null+8>".to_owned()),
                    instruction: "mov x0, #0".to_owned(),
                    current: false,
                },
                DisassemblyLine {
                    address: "0x100003f40".to_owned(),
                    symbol_offset: Some("<deref_null+12>".to_owned()),
                    instruction: "ldr w8, [x0]".to_owned(),
                    current: true,
                },
            ],
            stdout: BoundedTail::from_str_bounded("starting worker\n", 1024),
            stderr: Some(BoundedTail {
                text: "about to deref\n".to_owned(),
                dropped_bytes: 512,
            }),
        }
    }

    #[test]
    fn renders_crashed_snapshot_without_raw_json() {
        let snapshot = sample_crashed_snapshot();

        let rendered = DebugResult::Crash(Box::new(snapshot.clone())).render();
        assert_eq!(rendered, snapshot.render());
        assert!(rendered.contains("crashed with SIGSEGV"));
        assert!(rendered.contains("PC: 0x100003f40"));
        assert!(rendered.contains("Fault address: 0x0"));
        assert!(rendered.contains("Faulting thread: thread #1 (main)"));
        assert!(rendered.contains("#0 0x100003f40 deref_null (crasher) at src/main.rs:14"));
        assert!(rendered.contains("> 14 |     unsafe { std::ptr::read_volatile(ptr) }"));
        assert!(rendered.contains("x0 = 0x0000000000000000"));
        assert!(rendered.contains("lr = 0x0000000100003f80"));
        assert!(rendered.contains("> 0x100003f40 <deref_null+12>: ldr w8, [x0]"));
        assert!(rendered.contains("Stdout:\nstarting worker\n"));
        assert!(rendered.contains("512 bytes truncated"));
        assert!(!rendered.contains("\"outcome\""));
        assert!(!rendered.contains("\"fault_address\""));

        // Verify serde round-trip preserves full structure.
        let json = serde_json::to_string(&snapshot).unwrap();
        let decoded: CrashSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, snapshot);
    }

    #[test]
    fn renders_exited_and_timed_out_outcomes() {
        let exited = CrashSnapshot {
            program: "./ok".to_owned(),
            debugger: Some("gdb".to_owned()),
            outcome: CrashOutcome::Exited { exit_code: Some(0) },
            pc: None,
            fault_address: None,
            faulting_thread: None,
            frames: Vec::new(),
            source_snippet: None,
            registers: Vec::new(),
            disassembly: Vec::new(),
            stdout: BoundedTail::from_str_bounded("done\n", 1024),
            stderr: None,
        };
        let rendered = exited.render();
        assert!(rendered.contains("exited without crashing (exit code 0)"));
        assert!(!rendered.contains("Backtrace"));
        assert!(!rendered.contains("Registers"));
        assert!(!rendered.contains("Disassembly"));
        assert!(rendered.contains("done\n"));

        let timed_out = CrashSnapshot {
            program: "./hang".to_owned(),
            debugger: None,
            outcome: CrashOutcome::TimedOut { timeout_ms: 5000 },
            pc: None,
            fault_address: None,
            faulting_thread: None,
            frames: Vec::new(),
            source_snippet: None,
            registers: Vec::new(),
            disassembly: Vec::new(),
            stdout: None,
            stderr: None,
        };
        let rendered_timeout = timed_out.render();
        assert!(rendered_timeout.contains("timed out after 5000ms and was terminated"));
    }
}
