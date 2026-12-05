//! The foreground window of a terminal, adjustable while commands run.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use event_listener::{Event, EventListener};

use crate::LaunchId;

/// How long a `terminal` call waits in the foreground before a still-running
/// command promotes to a background task.
///
/// The window is a normal one plus an optional longer one that applies while
/// it is held, together with per-launch foreground holds that suspend
/// automatic background promotion for a specific launch (for example while an
/// embedded IPC delegation command runs) and scope-wide immediate detach
/// guards (for example when a user steers an active session).
///
/// Clones and [`Self::scaled`] views share both the live window and the hold
/// scope; [`Self::scoped`] shares the live window (so config and host-load
/// updates reach every session) while isolating holds and detaches per scope.
#[derive(Debug, Clone)]
pub struct ForegroundWait {
    window: Arc<WindowState>,
    holds: Arc<HoldState>,
    scale: u32,
}

#[derive(Debug)]
struct WindowState {
    normal_nanos: AtomicU64,
    /// The longer window in force, or `0` when the normal one applies.
    extended_nanos: AtomicU64,
}

#[derive(Debug, Default)]
struct HoldMap {
    /// Active per-launch hold refcounts suspending automatic background promotion.
    counts: HashMap<LaunchId, usize>,
    /// Active scope-wide detach guard refcount. While non-zero, every
    /// foreground wait in this scope detaches immediately instead of waiting.
    detached: usize,
}

#[derive(Debug, Default)]
struct HoldState {
    map: Mutex<HoldMap>,
    /// Notifies waiters whenever any launch's hold or detach state changes.
    changed: Event,
}

/// RAII guard that suspends automatic foreground-to-background promotion for
/// one [`LaunchId`] until dropped.
#[derive(Debug)]
pub struct ForegroundHold {
    holds: Arc<HoldState>,
    launch: LaunchId,
}

impl Drop for ForegroundHold {
    fn drop(&mut self) {
        let mut map = self
            .holds
            .map
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = map.counts.get_mut(&self.launch) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                map.counts.remove(&self.launch);
            }
        }
        drop(map);
        self.holds.changed.notify(usize::MAX);
    }
}

/// RAII guard that immediately detaches foreground waits in one
/// [`ForegroundWait`] scope until dropped, without killing running commands.
#[derive(Debug)]
pub struct ForegroundDetach {
    holds: Arc<HoldState>,
}

impl Drop for ForegroundDetach {
    fn drop(&mut self) {
        let mut map = self
            .holds
            .map
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        map.detached = map.detached.saturating_sub(1);
        drop(map);
        self.holds.changed.notify(usize::MAX);
    }
}

fn nanos(window: Duration) -> u64 {
    u64::try_from(window.as_nanos()).expect("a foreground window fits in u64 nanoseconds")
}

impl ForegroundWait {
    /// A window of `normal` with no longer window in force.
    #[must_use]
    pub fn new(normal: Duration) -> Self {
        Self {
            window: Arc::new(WindowState {
                normal_nanos: AtomicU64::new(nanos(normal)),
                extended_nanos: AtomicU64::new(0),
            }),
            holds: Arc::new(HoldState::default()),
            scale: 1,
        }
    }

    /// Derives a handle sharing the same live base and extended windows with
    /// an isolated hold and detach scope (for example one scope per session).
    #[must_use]
    pub fn scoped(&self) -> Self {
        Self {
            window: Arc::clone(&self.window),
            holds: Arc::new(HoldState::default()),
            scale: self.scale,
        }
    }

    /// Derives a handle sharing the same live base, extended windows and
    /// per-launch hold/detach scope, scaled by `factor` (clamped to at least
    /// `1`).
    ///
    /// Live updates via [`Self::set_normal`], [`Self::extend`] and
    /// [`Self::restore`] on the parent handle apply immediately with `factor`
    /// multiplied in.
    #[must_use]
    pub fn scaled(&self, factor: u32) -> Self {
        Self {
            window: Arc::clone(&self.window),
            holds: Arc::clone(&self.holds),
            scale: self.scale.saturating_mul(factor.max(1)),
        }
    }

    /// Changes the unscaled normal window for every handle sharing this wait.
    pub fn set_normal(&self, normal: Duration) {
        self.window
            .normal_nanos
            .store(nanos(normal), Ordering::Relaxed);
    }

    /// The normal window for this handle, whether or not a longer one is in force.
    #[must_use]
    pub fn normal(&self) -> Duration {
        Duration::from_nanos(self.window.normal_nanos.load(Ordering::Relaxed))
            .saturating_mul(self.scale)
    }

    /// Puts a longer unscaled window in force until [`Self::restore`]. A zero
    /// `window` leaves the normal one in force.
    pub fn extend(&self, window: Duration) {
        self.window
            .extended_nanos
            .store(nanos(window), Ordering::Relaxed);
    }

    /// Ends the longer window; the normal one applies again.
    pub fn restore(&self) {
        self.window.extended_nanos.store(0, Ordering::Relaxed);
    }

    /// The window a foreground wait that starts now uses.
    #[must_use]
    pub fn get(&self) -> Duration {
        match self.window.extended_nanos.load(Ordering::Relaxed) {
            0 => self.normal(),
            extended => Duration::from_nanos(extended).saturating_mul(self.scale),
        }
    }

    /// Suspends automatic background promotion for `launch` until the returned
    /// guard is dropped.
    ///
    /// Multiple overlapping holds for the same launch reference-count cleanly,
    /// while other launches keep their normal foreground window. Explicit
    /// `background: true` calls, active [`Self::detach_foreground`] guards and
    /// the command's own `timeout` take precedence over holds.
    #[must_use]
    pub fn hold(&self, launch: LaunchId) -> ForegroundHold {
        {
            let mut map = self
                .holds
                .map
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *map.counts.entry(launch).or_default() += 1;
        }
        self.holds.changed.notify(usize::MAX);
        ForegroundHold {
            holds: Arc::clone(&self.holds),
            launch,
        }
    }

    /// Whether automatic background promotion is currently held for `launch`.
    #[must_use]
    pub fn is_held(&self, launch: LaunchId) -> bool {
        self.holds
            .map
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counts
            .get(&launch)
            .copied()
            .unwrap_or(0)
            > 0
    }

    /// Immediately ends active and newly started foreground waits in this
    /// scope until the returned guard is dropped, promoting still-running
    /// commands (including held ones) to background jobs without killing them.
    #[must_use]
    pub fn detach_foreground(&self) -> ForegroundDetach {
        {
            let mut map = self
                .holds
                .map
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            map.detached += 1;
        }
        self.holds.changed.notify(usize::MAX);
        ForegroundDetach {
            holds: Arc::clone(&self.holds),
        }
    }

    /// Whether immediate foreground detachment is currently active in this scope.
    #[must_use]
    pub fn is_detached(&self) -> bool {
        self.holds
            .map
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .detached
            > 0
    }

    /// Registers a listener notified whenever any launch's hold or detach
    /// state changes in this scope.
    #[must_use]
    pub(crate) fn listen(&self) -> EventListener {
        self.holds.changed.listen()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_longer_window_applies_until_restored() {
        let wait = ForegroundWait::new(Duration::from_secs(10));
        let shared = wait.clone();
        assert_eq!(wait.get(), Duration::from_secs(10));
        shared.extend(Duration::from_secs(60));
        assert_eq!(wait.get(), Duration::from_secs(60));
        assert_eq!(wait.normal(), Duration::from_secs(10));
        shared.restore();
        assert_eq!(wait.get(), Duration::from_secs(10));
    }

    #[test]
    fn scaled_view_multiplies_live_normal_and_extended_windows() {
        let base = ForegroundWait::new(Duration::from_secs(10));
        let non_interactive = base.scaled(5);
        assert_eq!(base.get(), Duration::from_secs(10));
        assert_eq!(non_interactive.get(), Duration::from_secs(50));

        base.extend(Duration::from_secs(60));
        assert_eq!(base.get(), Duration::from_secs(60));
        assert_eq!(non_interactive.get(), Duration::from_secs(300));
        assert_eq!(non_interactive.normal(), Duration::from_secs(50));

        base.set_normal(Duration::from_secs(12));
        base.restore();
        assert_eq!(base.get(), Duration::from_secs(12));
        assert_eq!(non_interactive.get(), Duration::from_secs(60));
    }

    #[test]
    fn per_launch_holds_refcount_isolate_launches_and_share_across_scaled_views() {
        let base = ForegroundWait::new(Duration::from_secs(10));
        let scaled = base.scaled(5);
        let launch_a = LaunchId::from_raw(1);
        let launch_b = LaunchId::from_raw(2);

        assert!(!base.is_held(launch_a));
        assert!(!scaled.is_held(launch_a));

        let guard_a1 = scaled.hold(launch_a);
        let guard_a2 = base.hold(launch_a);
        assert!(base.is_held(launch_a));
        assert!(scaled.is_held(launch_a));
        assert!(!base.is_held(launch_b));

        drop(guard_a1);
        assert!(base.is_held(launch_a));
        drop(guard_a2);
        assert!(!base.is_held(launch_a));
        assert!(!scaled.is_held(launch_a));
    }

    #[test]
    fn scoped_views_share_live_window_but_isolate_holds_and_detaches() {
        let base = ForegroundWait::new(Duration::from_secs(10));
        let session_a = base.scoped();
        let session_b = base.scoped().scaled(5);
        let launch = LaunchId::from_raw(7);

        // Live window updates propagate across every scope.
        base.extend(Duration::from_secs(60));
        assert_eq!(session_a.get(), Duration::from_secs(60));
        assert_eq!(session_b.get(), Duration::from_secs(300));
        base.set_normal(Duration::from_secs(12));
        base.restore();
        assert_eq!(session_a.get(), Duration::from_secs(12));
        assert_eq!(session_b.get(), Duration::from_secs(60));

        // Holds and detaches stay isolated per scope.
        let hold_a = session_a.hold(launch);
        assert!(session_a.is_held(launch));
        assert!(!session_b.is_held(launch));
        assert!(!base.is_held(launch));

        let detach_a1 = session_a.detach_foreground();
        let detach_a2 = session_a.detach_foreground();
        assert!(session_a.is_detached());
        assert!(!session_b.is_detached());
        assert!(!base.is_detached());

        drop(detach_a1);
        assert!(session_a.is_detached());
        drop(detach_a2);
        assert!(!session_a.is_detached());
        drop(hold_a);
        assert!(!session_a.is_held(launch));
    }
}
