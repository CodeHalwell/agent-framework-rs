//! [`LocalProcessBoundary`]: agent processes on the host, owned as a tree.

use std::collections::HashSet;
use std::io;
use std::process::{ExitStatus, Stdio};
use std::sync::Mutex;
#[cfg(unix)]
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
#[cfg(unix)]
const KILL_SETTLE: Duration = Duration::from_secs(2);
/// How often liveness is polled while waiting.
#[cfg(unix)]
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
///   a reused PID is never signalled. Where pidfds are unavailable (kernels
///   before 5.3, or a seccomp filter that denies them), only the root's
///   process group is signalled, as on other Unix systems, and a helper
///   outside it is reported as a survivor rather than signalled by PID. A
///   helper that both starts a new session and clears its environment
///   cannot be traced; isolating such an agent needs a container boundary.
/// - **Other Unix**: the root's process group is signalled with `killpg`,
///   but only until the root is reaped, since until then its PID, and with
///   it the group's id, cannot pass to another process. A shutdown reaps
///   the root after signalling; a host that reaps it first, through
///   [`OwnedProcess::wait`] or [`OwnedProcess::try_wait`], leaves the group
///   alone. Helpers that leave the group are not found, so
///   [`ShutdownReport::verified`] is false.
/// - **Windows**: only the root process is killed, and
///   [`ShutdownReport::verified`] is false.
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

/// Whether the child `pid` has exited, asked without reaping it. An error
/// means it can no longer be waited for: it has been reaped already.
#[cfg(unix)]
fn has_exited(pid: u32) -> io::Result<bool> {
    // SAFETY: siginfo_t is plain data, for which all zeroes is a valid value.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: waitid writes only to `info`, and WNOWAIT leaves the child
    // waitable, so this reaps nothing.
    let result = unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    // With WNOHANG and nothing to report, waitid leaves si_signo zero.
    Ok(info.si_signo != 0)
}

struct LocalProcess {
    token: String,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    marker: Vec<u8>,
    child: Child,
    root: Option<ProcessIdentity>,
    /// The root's exit status, set once it has been reaped.
    exit: Option<ExitStatus>,
    /// Every owned process seen so far. Each is re-checked by identity
    /// before it is signalled, so remembering a PID never risks hitting a
    /// process that reused it.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    seen: Mutex<HashSet<ProcessIdentity>>,
}

#[cfg(unix)]
impl LocalProcess {
    /// Resolves once the root has exited, without reaping it.
    async fn exited(&self) {
        let Some(pid) = self.root.as_ref().map(|r| r.pid) else {
            return;
        };
        if !matches!(has_exited(pid), Ok(false)) {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Ok(fd) = crate::procfs::pidfd(pid) {
            // A pidfd reads as ready once its process has exited.
            if let Ok(fd) =
                tokio::io::unix::AsyncFd::with_interest(fd, tokio::io::Interest::READABLE)
            {
                if fd.readable().await.is_ok() {
                    return;
                }
            }
        }
        while matches!(has_exited(pid), Ok(false)) {
            tokio::time::sleep(POLL).await;
        }
    }

    /// Signal the root's process group, but only while the root is
    /// unreaped: until then its PID, and with it the group's id, cannot
    /// pass to another process, so the group signalled is the root's own.
    /// Returns whether anything in the group was signalled.
    fn signal_group(&self, signal: libc::c_int) -> bool {
        let Some(root) = &self.root else {
            return false;
        };
        if self.exit.is_some() || has_exited(root.pid).is_err() {
            return false;
        }
        // SAFETY: killpg takes a group id and a signal number.
        unsafe { libc::killpg(root.pid as libc::pid_t, signal) == 0 }
    }

    /// Reap the root, giving a kill a moment to land.
    async fn reap(&mut self) {
        if self.exit.is_none() {
            if let Ok(Ok(status)) = tokio::time::timeout(KILL_SETTLE, self.child.wait()).await {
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

    /// Poll until none of `targets` is alive or `limit` passes.
    async fn wait_gone(targets: &[ProcessIdentity], limit: Duration) {
        let deadline = tokio::time::Instant::now() + limit;
        while targets
            .iter()
            .any(|t| crate::procfs::is_live(t) == Some(true))
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(POLL).await;
        }
    }

    /// Kill everything owned, and look again until a look finds nothing
    /// alive or `KILL_SETTLE` passes: a process can start a helper until
    /// its own kill is queued, so one pass can miss one. Returns what is
    /// still alive at the end.
    async fn force(&self, killed: &mut Vec<ProcessIdentity>) -> Vec<ProcessIdentity> {
        let deadline = tokio::time::Instant::now() + KILL_SETTLE;
        loop {
            let left = self.kill_new(killed);
            if left.is_empty() || tokio::time::Instant::now() >= deadline {
                return left;
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// Send `SIGKILL` to every owned process not in `killed` yet, and add
    /// it there. Returns everything found alive.
    fn kill_new(&self, killed: &mut Vec<ProcessIdentity>) -> Vec<ProcessIdentity> {
        let found = self.reachable();
        let fresh: Vec<ProcessIdentity> = found
            .iter()
            .filter(|p| !killed.contains(p))
            .cloned()
            .collect();
        if !fresh.is_empty() {
            self.signal_all(&fresh, libc::SIGKILL);
            killed.extend(fresh);
        }
        found
    }

    /// Signal each of `targets` through its identity. Where that cannot be
    /// done for want of pidfds, signal the root's group instead, all of
    /// whose members are owned (see `procfs::owned`).
    fn signal_all(&self, targets: &[ProcessIdentity], signal: libc::c_int) {
        let mut unbound = false;
        for target in targets {
            let outcome = crate::procfs::signal(target, signal);
            unbound |= outcome == crate::procfs::Signalled::Unbound;
            tracing::debug!(
                target: "agent_framework::sandbox",
                pid = target.pid,
                signal,
                ?outcome,
                "signalled an owned process"
            );
        }
        if unbound {
            self.signal_group(signal);
        }
    }
}

#[cfg(all(unix, any(test, not(target_os = "linux"))))]
impl LocalProcess {
    /// Stop the root's process group: the polite signal, then after
    /// `term_grace` the forced one. Signalling stops once the root is
    /// reaped (see `signal_group`), so it is reaped after this, not
    /// before.
    async fn stop_group(&self, term_grace: Duration, report: &mut ShutdownReport) {
        let Some(root) = self.root.clone() else {
            return;
        };
        if !self.signal_group(libc::SIGTERM) {
            return;
        }
        report.signalled.push(root.clone());
        let deadline = tokio::time::Instant::now() + term_grace;
        // Where a zombie root still counts as a member, this waits out the
        // grace: a cost in time, not in safety.
        while self.signal_group(0) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(POLL).await;
        }
        if self.signal_group(libc::SIGKILL) {
            report.killed.push(root);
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
        // Look at the tree before reaping: the root's zombie is the last
        // evidence that its process group is still its own.
        #[cfg(target_os = "linux")]
        if let Some(root) = &self.root {
            if has_exited(root.pid).unwrap_or(false) {
                let _ = self.owned();
            }
        }
        let status = self.child.try_wait()?;
        self.exit = status;
        Ok(status)
    }

    async fn wait(&mut self) -> io::Result<ExitStatus> {
        // On Linux, wait without reaping so that `try_wait` can look at the
        // tree first.
        #[cfg(target_os = "linux")]
        if self.root.is_some() {
            loop {
                if let Some(status) = self.try_wait()? {
                    return Ok(status);
                }
                self.exited().await;
            }
        }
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
        // The root is reaped only at the end: until then its zombie vouches
        // for its process group (see `procfs::owned`).
        report.exited_within_grace = self.exit.is_some()
            || tokio::time::timeout(policy.exit_grace, self.exited())
                .await
                .is_ok();
        let targets = self.reachable();
        if !targets.is_empty() {
            self.signal_all(&targets, libc::SIGTERM);
            report.signalled = targets.clone();
            Self::wait_gone(&targets, policy.term_grace).await;
            report.survivors = self.force(&mut report.killed).await;
            // Anything started while the polite signal was being handled
            // was killed without it, and counts as signalled too.
            for late in &report.killed {
                if !report.signalled.contains(late) {
                    report.signalled.push(late.clone());
                }
            }
        }
        self.reap().await;
        report.exit_status = self.exit;
        report.verified = crate::procfs::available();
        report
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    async fn shutdown(&mut self, policy: &ShutdownPolicy) -> ShutdownReport {
        let exited_within_grace = self.exit.is_some()
            || tokio::time::timeout(policy.exit_grace, self.exited())
                .await
                .is_ok();
        // Helpers that left the group cannot be found here, so the report
        // stays unverified.
        let mut report = ShutdownReport {
            exited_within_grace,
            ..ShutdownReport::default()
        };
        self.stop_group(policy.term_grace, &mut report).await;
        self.reap().await;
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
            // The second pass finds helpers started while the first pass's
            // kills were being sent.
            let mut killed = Vec::new();
            self.kill_new(&mut killed);
            self.kill_new(&mut killed);
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        self.signal_group(libc::SIGKILL);
        let _ = self.child.start_kill();
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    /// A root in a process group of its own that leaves `sleep` running in
    /// the group and exits, with the sleep's identity.
    async fn root_leaving_a_helper() -> (LocalProcess, ProcessIdentity) {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg("sleep 300 </dev/null >/dev/null 2>&1 & echo $!")
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        let root = identify(child.id().unwrap());
        let mut out = String::new();
        child
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut out)
            .await
            .unwrap();
        let helper = crate::procfs::stat(out.trim().parse().unwrap())
            .unwrap()
            .identity();
        let token = uuid::Uuid::new_v4().simple().to_string();
        let process = LocalProcess {
            marker: format!("{OWNER_ENV}={token}").into_bytes(),
            token,
            child,
            root: Some(root),
            exit: None,
            seen: Mutex::default(),
        };
        (process, helper)
    }

    async fn gone_soon(identity: &ProcessIdentity) -> bool {
        for _ in 0..200 {
            if crate::procfs::is_live(identity) != Some(true) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    #[tokio::test]
    async fn the_group_is_signalled_while_the_root_is_unreaped() {
        let (mut process, helper) = root_leaving_a_helper().await;
        let root = process.root.clone().unwrap();
        process.exited().await;
        let mut report = ShutdownReport::default();
        process
            .stop_group(Duration::from_millis(100), &mut report)
            .await;
        assert_eq!(report.signalled, vec![root.clone()]);
        assert!(
            crate::procfs::stat(root.pid).is_some_and(|s| s.is_dead()),
            "the root is still a zombie, so the group signalled was its own"
        );
        assert!(gone_soon(&helper).await, "helper {helper} survived");
        process.reap().await;
        assert!(process.exit.is_some());
    }

    #[tokio::test]
    async fn the_group_of_a_reaped_root_is_left_alone() {
        let (mut process, helper) = root_leaving_a_helper().await;
        ProcessControl::wait(&mut process).await.unwrap();
        let mut report = ShutdownReport::default();
        process.stop_group(Duration::ZERO, &mut report).await;
        let untouched = crate::procfs::is_live(&helper) == Some(true);
        crate::procfs::signal(&helper, libc::SIGKILL);
        assert!(report.signalled.is_empty(), "{report:?}");
        assert!(untouched, "the root's former group was signalled");
    }
}
