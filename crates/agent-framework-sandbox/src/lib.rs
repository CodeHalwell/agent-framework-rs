//! Execution boundaries for agent processes.
//!
//! A coding agent such as Codex or Claude Code runs as a child process, and
//! it starts helpers of its own: language servers, test runners, MCP
//! servers, shells. A provider can acknowledge a request to close a session
//! while those helpers keep running. This crate gives the host a pluggable
//! boundary that owns everything an agent starts and, on shutdown, leaves
//! nothing of it behind, without touching any other process, including a
//! concurrent agent working in the same directory.
//!
//! - [`ExecutionBoundary`] starts a process and hands back an
//!   [`OwnedProcess`].
//! - [`OwnedProcess::shutdown`] lets the root exit by itself within a grace
//!   period (its shutdown hooks run here), then signals what is still
//!   running, forces what ignores the signal, reaps the root, and returns a
//!   [`ShutdownReport`] naming anything signalled, killed or surviving.
//! - Dropping an [`OwnedProcess`] without a shutdown kills its tree at once.
//!
//! [`LocalProcessBoundary`] runs processes on the host. It is a process
//! owner, not an isolation engine: specific sandbox engines (containers,
//! micro-VMs) are outside this project's scope and implement
//! [`ExecutionBoundary`] themselves.
//!
//! ```no_run
//! use agent_framework_sandbox::{
//!     ExecutionBoundary, LaunchSpec, LocalProcessBoundary, ShutdownPolicy,
//! };
//!
//! # async fn demo() -> std::io::Result<()> {
//! let boundary = LocalProcessBoundary::new();
//! let mut process = boundary
//!     .spawn(LaunchSpec::new("codex-acp").cwd("/work/repo"))
//!     .await?;
//! // ... speak to it over process.take_stdin() / take_stdout() ...
//! let report = process.shutdown(&ShutdownPolicy::default()).await;
//! assert!(report.is_clean(), "left running: {:?}", report.survivors);
//! # Ok(())
//! # }
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

mod boundary;
mod local;
#[cfg(target_os = "linux")]
mod procfs;

pub use boundary::{
    BoxedRead, BoxedWrite, ExecutionBoundary, LaunchSpec, OwnedProcess, ProcessControl,
    ProcessIdentity, ShutdownPolicy, ShutdownReport,
};
pub use local::{LocalProcessBoundary, OWNER_ENV};

/// Checks a recorded identity against the live process table, for hosts
/// that keep identities across a shutdown (to show nothing survived).
///
/// `Some(true)` when a process with that PID is running and started when
/// the identity says, so a PID reused by an unrelated process reads as not
/// alive; `Some(false)` when it is not running. On Unix systems other than
/// Linux there is no start time to compare, so any running process with
/// that PID counts. `None` where the platform gives no way to tell
/// (Windows), rather than a guess either way.
pub fn is_alive(identity: &ProcessIdentity) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        Some(procfs::is_live(identity) == Some(true))
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        // SAFETY: kill with signal 0 only checks that the process exists.
        let found = unsafe { libc::kill(identity.pid as libc::pid_t, 0) } == 0;
        // EPERM means it exists but belongs to another user.
        Some(found || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM))
    }
    #[cfg(not(unix))]
    {
        let _ = identity;
        None
    }
}
