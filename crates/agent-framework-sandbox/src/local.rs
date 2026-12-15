//! [`LocalProcessBoundary`]: agent processes on the host, owned as a tree.

use std::collections::HashSet;
use std::io;
use std::process::{ExitStatus, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use tokio::process::{Child, Command};

use crate::boundary::{
    ExecutionBoundary, LaunchSpec, OwnedProcess, ProcessControl, ProcessIdentity, ShutdownPolicy,
    ShutdownReport,
};

/// The environment variable the local boundary marks every process it
/// starts with. Its value is a random token per process tree, so helpers
/// that leave the tree (a new session, a double fork, reparenting to init)
/// are still recognised as this tree's, and a concurrent tree started by
/// the same host, in the same directory, is not.
pub const OWNER_ENV: &str = "AGENT_FRAMEWORK_PROCESS_OWNER";

/// How long a forced kill may take to land before a process counts as a
/// survivor.
const KILL_SETTLE: Duration = Duration::from_secs(2);
/// How often liveness is polled while waiting.
const POLL: Duration = Duration::from_millis(25);

/// Runs agent processes on the host and owns everything they start.
///
/// Each process is started in a process group of its own and with
/// [`OWNER_ENV`] set to a fresh token. On shutdown the boundary finds what
/// it owns, which is the root, its descendants, its group, and anything
/// carrying the token, signals it politely, then forcibly, and reaps the
/// root.
///
/// # Platform support
///
/// - **Linux**: full. Ownership is read from `/proc`, and every signal is
///   checked against the process's start time and sent through a pidfd, so
///   a reused PID is never signalled. A helper that both starts a new
///   session and clears its environment cannot be traced; isolating such an
///   agent needs a container boundary.
/// - **Other Unix**: the root's process group is signalled with
///   `killpg`. Helpers that leave the group are not found, and
///   [`ShutdownReport::survivors`] cannot be filled in.
/// - **Windows**: only the root process is killed.
#[derive(Debug, Clone, Default)]
pub struct LocalProcessBoundary {
    _private: (),
}

impl LocalProcessBoundary {
    /// A local boundary.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl ExecutionBoundary for LocalProcessBoundary {
    async fn spawn(&self, spec: LaunchSpec) -> io::Result<OwnedProcess> {
        let token = uuid::Uuid::new_v4().simple().to_string();
        let mut command = Command::new(&spec.program);
        command.args(&spec.args);
        for key in &spec.env_remove {
            command.env_remove(key);
        }
        for (key, value) in &spec.env {
            command.env(key, value);
        }
        command
            .env(OWNER_ENV, &token)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn()?;
        let root = child.id().map(identify);
        let stdin = child.stdin.take().map(|s| Box::pin(s) as crate::BoxedWrite);
        let stdout = child.stdout.take().map(|s| Box::pin(s) as crate::BoxedRead);
        let stderr = child.stderr.take().map(|s| Box::pin(s) as crate::BoxedRead);
        tracing::debug!(
            target: "agent_framework::sandbox",
            pid = ?root.as_ref().map(|r| r.pid),
            program = ?spec.program,
            "started an owned process"
        );
        let control = LocalProcess {
            marker: format!("{OWNER_ENV}={token}").into_bytes(),
            token,
            child,
            root,
            exit: None,
            seen: Mutex::new(HashSet::new()),
        };
        Ok(OwnedProcess::new(Box::new(control), stdin, stdout, stderr))
    }
}

/// The identity of a process just started.
fn identify(pid: u32) -> ProcessIdentity {
    #[cfg(target_os = "linux")]
    {
        if let Some(stat) = crate::procfs::stat(pid) {
            return stat.identity();
        }
    }
    ProcessIdentity {
        pid,
        start_time: None,
        name: None,
    }
}

struct LocalProcess {
    token: String,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    marker: Vec<u8>,
    child: Child,
    root: Option<ProcessIdentity>,
    exit: Option<ExitStatus>,
    /// Every owned process seen so far. Each is re-checked by identity
    /// before it is signalled, so remembering a PID never risks hitting a
    /// process that reused it.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    seen: Mutex<HashSet<ProcessIdentity>>,
}

impl LocalProcess {
    fn reap(&mut self) {
        if self.exit.is_none() {
            if let Ok(Some(status)) = self.child.try_wait() {
                self.exit = Some(status);
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl LocalProcess {
    /// What is owned now, together with anything seen earlier that is
    /// still alive under the same identity.
    fn reachable(&self) -> Vec<ProcessIdentity> {
        let mut all: HashSet<ProcessIdentity> = self.owned().into_iter().collect();
        let seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        for identity in seen.iter() {
            if crate::procfs::is_live(identity) == Some(true) {
                all.insert(identity.clone());
            }
        }
        let mut list: Vec<_> = all.into_iter().collect();
        list.sort_by_key(|i| i.pid);
        list
    }

    /// Poll until none of `targets` is alive or `limit` passes; returns the
    /// ones still alive.
    async fn wait_gone(
        &mut self,
        targets: &[ProcessIdentity],
        limit: Duration,
    ) -> Vec<ProcessIdentity> {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            self.reap();
            let alive: Vec<ProcessIdentity> = targets
                .iter()
                .filter(|t| crate::procfs::is_live(t) == Some(true))
                .cloned()
                .collect();
            if alive.is_empty() || tokio::time::Instant::now() >= deadline {
                return alive;
            }
            tokio::time::sleep(POLL).await;
        }
    }

    fn signal_all(targets: &[ProcessIdentity], signal: libc::c_int) {
        for target in targets {
            let outcome = crate::procfs::signal(target, signal);
            tracing::debug!(
                target: "agent_framework::sandbox",
                pid = target.pid,
                signal,
                ?outcome,
                "signalled an owned process"
            );
        }
    }
}

#[async_trait]
impl ProcessControl for LocalProcess {
    fn id(&self) -> Option<u32> {
        self.root.as_ref().map(|r| r.pid)
    }

    fn owner_token(&self) -> Option<&str> {
        Some(&self.token)
    }

    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        if let Some(status) = self.exit {
            return Ok(Some(status));
        }
        let status = self.child.try_wait()?;
        self.exit = status;
        Ok(status)
    }

    async fn wait(&mut self) -> io::Result<ExitStatus> {
        if let Some(status) = self.exit {
            return Ok(status);
        }
        let status = self.child.wait().await?;
        self.exit = Some(status);
        Ok(status)
    }

    #[cfg(target_os = "linux")]
    fn owned(&self) -> Vec<ProcessIdentity> {
        let found = crate::procfs::owned(self.root.as_ref(), &self.marker);
        let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        seen.extend(found.iter().cloned());
        found
    }

    #[cfg(not(target_os = "linux"))]
    fn owned(&self) -> Vec<ProcessIdentity> {
        match (&self.root, self.exit) {
            (Some(root), None) => vec![root.clone()],
            _ => Vec::new(),
        }
    }

    #[cfg(target_os = "linux")]
    async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport {
        let mut report = ShutdownReport::default();
        // Remember the tree while its ancestry is still intact.
        let _ = self.owned();
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(policy.exit_grace, self.child.wait()).await
            {
                self.exit = Some(status);
                report.exited_within_grace = true;
            }
        } else {
            report.exited_within_grace = true;
        }
        let targets = self.reachable();
        if !targets.is_empty() {
            Self::signal_all(&targets, libc::SIGTERM);
            report.signalled = targets.clone();
            let mut remaining = self.wait_gone(&targets, policy.term_grace).await;
            // Anything started while the polite signal was being handled.
            for late in self.reachable() {
                if !remaining.contains(&late) && !report.signalled.contains(&late) {
                    report.signalled.push(late.clone());
                    remaining.push(late);
                }
            }
            if !remaining.is_empty() {
                Self::signal_all(&remaining, libc::SIGKILL);
                report.killed = remaining.clone();
                report.survivors = self.wait_gone(&remaining, KILL_SETTLE).await;
            }
        }
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(KILL_SETTLE, self.child.wait()).await {
                self.exit = Some(status);
            }
        }
        report.exit_status = self.exit;
        report
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport {
        let mut report = ShutdownReport::default();
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(policy.exit_grace, self.child.wait()).await
            {
                self.exit = Some(status);
                report.exited_within_grace = true;
            }
        } else {
            report.exited_within_grace = true;
        }
        let Some(root) = self.root.clone() else {
            return report;
        };
        let group = root.pid as libc::pid_t;
        // SAFETY: killpg with signal 0 only checks that the group exists.
        let group_alive = || unsafe { libc::killpg(group, 0) } == 0;
        if group_alive() {
            // SAFETY: killpg takes a group id and a signal number.
            unsafe { libc::killpg(group, libc::SIGTERM) };
            report.signalled.push(root.clone());
            let deadline = tokio::time::Instant::now() + policy.term_grace;
            while group_alive() && tokio::time::Instant::now() < deadline {
                self.reap();
                tokio::time::sleep(POLL).await;
            }
            if group_alive() {
                // SAFETY: as above.
                unsafe { libc::killpg(group, libc::SIGKILL) };
                report.killed.push(root.clone());
            }
        }
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(KILL_SETTLE, self.child.wait()).await {
                self.exit = Some(status);
            }
        }
        report.exit_status = self.exit;
        report
    }

    #[cfg(not(unix))]
    async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport {
        let mut report = ShutdownReport::default();
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(policy.exit_grace, self.child.wait()).await
            {
                self.exit = Some(status);
                report.exited_within_grace = true;
            }
        } else {
            report.exited_within_grace = true;
        }
        if self.exit.is_none() {
            if let Some(root) = self.root.clone() {
                report.signalled.push(root.clone());
                report.killed.push(root);
            }
            let _ = self.child.kill().await;
            self.exit = self.child.try_wait().ok().flatten();
        }
        report.exit_status = self.exit;
        report
    }

    fn kill_now(&mut self) {
        #[cfg(target_os = "linux")]
        {
            let targets = self.reachable();
            Self::signal_all(&targets, libc::SIGKILL);
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            if let Some(root) = &self.root {
                // SAFETY: killpg takes a group id and a signal number.
                unsafe { libc::killpg(root.pid as libc::pid_t, libc::SIGKILL) };
            }
        }
        let _ = self.child.start_kill();
        self.reap();
    }
}
