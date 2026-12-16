//! The boundary contract: what a host asks for, what it gets back, and what
//! shutting it down promises.

use std::ffi::OsString;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::ExitStatus;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncRead, AsyncWrite};

/// A process's standard input, boxed so any boundary can supply it.
pub type BoxedWrite = Pin<Box<dyn AsyncWrite + Send>>;
/// A process's standard output or error, boxed so any boundary can supply it.
pub type BoxedRead = Pin<Box<dyn AsyncRead + Send>>;

/// What to run: a program, its arguments, working directory and environment.
///
/// The environment is inherited from the host, then `env_remove` is applied,
/// then `env`. A boundary may add variables of its own (the local boundary
/// adds [`OWNER_ENV`](crate::OWNER_ENV)).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchSpec {
    /// The executable, found on `PATH` when it has no directory part.
    pub program: OsString,
    /// Arguments after the program.
    pub args: Vec<OsString>,
    /// The working directory (default: the host's).
    pub cwd: Option<PathBuf>,
    /// Variables to set.
    pub env: Vec<(OsString, OsString)>,
    /// Inherited variables to remove before `env` is applied.
    pub env_remove: Vec<OsString>,
}

impl LaunchSpec {
    /// A spec for `program` with no arguments.
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            ..Default::default()
        }
    }

    /// Add one argument.
    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Add several arguments.
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Set the working directory.
    pub fn cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Set one environment variable.
    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.env.push((key.into(), value.into()));
        self
    }

    /// Remove one inherited environment variable.
    pub fn env_remove(mut self, key: impl Into<OsString>) -> Self {
        self.env_remove.push(key.into());
        self
    }
}

/// One process, identified so that a later signal cannot reach a different
/// process that has since been given the same PID.
///
/// Two identities are equal when their PID and start marker are equal; the
/// name is informational.
#[derive(Debug, Clone)]
pub struct ProcessIdentity {
    /// The process id.
    pub pid: u32,
    /// When the process started, in an opaque platform unit (on Linux, clock
    /// ticks since boot from `/proc/<pid>/stat`). `None` where the platform
    /// gives the boundary no way to read it.
    pub start_time: Option<u64>,
    /// The process's command name, when known.
    pub name: Option<String>,
}

impl PartialEq for ProcessIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.pid == other.pid && self.start_time == other.start_time
    }
}

impl Eq for ProcessIdentity {}

impl Hash for ProcessIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.pid.hash(state);
        self.start_time.hash(state);
    }
}

impl fmt::Display for ProcessIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.name {
            Some(name) => write!(f, "{} ({name})", self.pid),
            None => write!(f, "{}", self.pid),
        }
    }
}

/// How long a shutdown waits at each stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownPolicy {
    /// How long the root process may take to exit by itself once its input
    /// is closed. Agents run their own shutdown hooks here.
    pub exit_grace: Duration,
    /// How long processes still running after `exit_grace` get between the
    /// polite signal (`SIGTERM`) and the forced one (`SIGKILL`).
    pub term_grace: Duration,
}

impl Default for ShutdownPolicy {
    fn default() -> Self {
        Self {
            exit_grace: Duration::from_secs(5),
            term_grace: Duration::from_secs(2),
        }
    }
}

impl ShutdownPolicy {
    /// No grace at all: signal at once. For tests and for hosts that have
    /// already given up on the process.
    pub fn immediate() -> Self {
        Self {
            exit_grace: Duration::ZERO,
            term_grace: Duration::ZERO,
        }
    }
}

/// What a shutdown did. A host records this to show that no process
/// outlived its session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShutdownReport {
    /// The root process's exit status, once reaped.
    pub exit_status: Option<ExitStatus>,
    /// Whether the root process exited within the exit grace, unprompted.
    pub exited_within_grace: bool,
    /// Owned processes still running after the exit grace, which were sent
    /// the polite signal. Helpers a provider left behind land here.
    pub signalled: Vec<ProcessIdentity>,
    /// The subset of those that ignored it and had to be killed.
    pub killed: Vec<ProcessIdentity>,
    /// Owned processes still alive after the forced signal. Empty unless
    /// something outside this boundary's reach intervened. Complete only
    /// when [`verified`](Self::verified) is set.
    pub survivors: Vec<ProcessIdentity>,
    /// Whether the boundary could look for what it owns after stopping it,
    /// so that `survivors` is the whole list. Where it cannot enumerate
    /// what it owns (the local boundary off Linux), this is false and an
    /// empty `survivors` shows nothing.
    pub verified: bool,
}

impl ShutdownReport {
    /// True when the boundary verified that nothing owned is left running.
    /// False when something survived, and when the boundary could not tell
    /// (see [`verified`](Self::verified)).
    pub fn is_clean(&self) -> bool {
        self.verified && self.survivors.is_empty()
    }

    /// True when the root process or a helper had to be signalled.
    pub fn was_forced(&self) -> bool {
        !self.signalled.is_empty()
    }
}

/// The lifecycle half of a process a boundary started. Implemented by each
/// boundary; hosts use it through [`OwnedProcess`].
#[async_trait]
pub trait ProcessControl: Send {
    /// The root process's id, while it has one.
    fn id(&self) -> Option<u32>;

    /// The token this boundary marks the process tree with, if it uses one.
    fn owner_token(&self) -> Option<&str>;

    /// The root's exit status if it has exited, without waiting.
    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>>;

    /// Wait for the root process to exit.
    async fn wait(&mut self) -> io::Result<ExitStatus>;

    /// The processes this boundary currently owns and can still reach: the
    /// root and the helpers it started, detached ones included where the
    /// platform allows. Calling this also remembers what it finds, so a
    /// helper seen while its ancestry was intact is still found after its
    /// parent has gone.
    fn owned(&self) -> Vec<ProcessIdentity>;

    /// Stop everything this boundary owns: let the root exit within
    /// `policy.exit_grace`, then signal whatever is still running and
    /// force what ignores it, and reap the root.
    async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport;

    /// Kill everything owned at once, without waiting. Used when the
    /// process is dropped without a shutdown.
    fn kill_now(&mut self);
}

/// A process started inside an [`ExecutionBoundary`], with its standard
/// streams and its lifecycle.
///
/// Dropping it without calling [`OwnedProcess::shutdown`] kills everything
/// it owns, so no helper outlives a host that panicked or gave up.
pub struct OwnedProcess {
    stdin: Option<BoxedWrite>,
    stdout: Option<BoxedRead>,
    stderr: Option<BoxedRead>,
    control: Box<dyn ProcessControl>,
    finished: bool,
}

impl fmt::Debug for OwnedProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedProcess")
            .field("id", &self.control.id())
            .field("owner_token", &self.control.owner_token())
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl OwnedProcess {
    /// Wrap a boundary's process control and streams.
    pub fn new(
        control: Box<dyn ProcessControl>,
        stdin: Option<BoxedWrite>,
        stdout: Option<BoxedRead>,
        stderr: Option<BoxedRead>,
    ) -> Self {
        Self {
            stdin,
            stdout,
            stderr,
            control,
            finished: false,
        }
    }

    /// Take standard input. Dropping it closes the process's input.
    pub fn take_stdin(&mut self) -> Option<BoxedWrite> {
        self.stdin.take()
    }

    /// Take standard output.
    pub fn take_stdout(&mut self) -> Option<BoxedRead> {
        self.stdout.take()
    }

    /// Take standard error.
    pub fn take_stderr(&mut self) -> Option<BoxedRead> {
        self.stderr.take()
    }

    /// The root process's id, while it has one.
    pub fn id(&self) -> Option<u32> {
        self.control.id()
    }

    /// The token the boundary marks this process tree with, if any.
    pub fn owner_token(&self) -> Option<&str> {
        self.control.owner_token()
    }

    /// The processes currently owned (see [`ProcessControl::owned`]).
    pub fn owned(&self) -> Vec<ProcessIdentity> {
        self.control.owned()
    }

    /// The root's exit status if it has exited, without waiting.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        self.control.try_wait()
    }

    /// Wait for the root process to exit.
    pub async fn wait(&mut self) -> io::Result<ExitStatus> {
        self.control.wait().await
    }

    /// Close standard input if it is still held here, then stop everything
    /// owned (see [`ProcessControl::shutdown`]). Idempotent: a second call
    /// returns an empty report, which verified nothing and so is not
    /// [clean](ShutdownReport::is_clean).
    pub async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport {
        if self.finished {
            return ShutdownReport::default();
        }
        self.stdin.take();
        let report = self.control.shutdown(policy).await;
        self.finished = true;
        report
    }
}

impl Drop for OwnedProcess {
    fn drop(&mut self) {
        if !self.finished {
            self.control.kill_now();
        }
    }
}

/// Where agent processes run. The host picks one; the framework starts
/// every agent process through it and shuts each down through the
/// [`OwnedProcess`] it returns.
///
/// [`LocalProcessBoundary`](crate::LocalProcessBoundary) runs processes on
/// the host and owns their whole tree. A container or VM engine implements
/// this trait outside the framework.
#[async_trait]
pub trait ExecutionBoundary: Send + Sync + fmt::Debug {
    /// Start `spec`, with piped standard streams.
    async fn spawn(&self, spec: LaunchSpec) -> io::Result<OwnedProcess>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shutdown_that_could_not_look_for_survivors_is_not_clean() {
        let unverified = ShutdownReport::default();
        assert!(unverified.survivors.is_empty());
        assert!(!unverified.is_clean());
        let verified = ShutdownReport {
            verified: true,
            ..ShutdownReport::default()
        };
        assert!(verified.is_clean());
    }
}
