//! Linux process discovery and identity-checked signalling over `/proc`
//! and pidfds.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use crate::boundary::ProcessIdentity;

/// The fields of `/proc/<pid>/stat` the boundary uses.
#[derive(Debug, Clone)]
pub(crate) struct Stat {
    pub pid: u32,
    pub name: String,
    pub state: char,
    pub ppid: u32,
    pub pgrp: i32,
    pub start_time: u64,
}

impl Stat {
    /// A zombie or dead process holds no resources but its table entry.
    pub fn is_dead(&self) -> bool {
        matches!(self.state, 'Z' | 'X' | 'x')
    }

    pub fn identity(&self) -> ProcessIdentity {
        ProcessIdentity {
            pid: self.pid,
            start_time: Some(self.start_time),
            name: Some(self.name.clone()),
        }
    }
}

/// Parse `/proc/<pid>/stat`. The command name is in parentheses and may
/// itself contain spaces and parentheses, so fields are counted from the
/// last `)`.
pub(crate) fn parse_stat(pid: u32, raw: &str) -> Option<Stat> {
    let open = raw.find('(')?;
    let close = raw.rfind(')')?;
    let name = raw.get(open + 1..close)?.to_string();
    let fields: Vec<&str> = raw.get(close + 1..)?.split_whitespace().collect();
    // Field 3 (state) is fields[0]; field 22 (starttime) is fields[19].
    Some(Stat {
        pid,
        name,
        state: fields.first()?.chars().next()?,
        ppid: fields.get(1)?.parse().ok()?,
        pgrp: fields.get(2)?.parse().ok()?,
        start_time: fields.get(19)?.parse().ok()?,
    })
}

pub(crate) fn stat(pid: u32) -> Option<Stat> {
    let raw = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat(pid, &raw)
}

/// Whether `/proc` can be read at all. Without it nothing owned can be
/// found, so an empty scan proves nothing.
pub(crate) fn available() -> bool {
    stat(std::process::id()).is_some()
}

fn pids() -> Vec<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect()
}

/// Whether the process's initial environment contains `entry`
/// (`NAME=value`). Unreadable environments (another user's process, or one
/// that has exited) count as not carrying it.
fn carries(pid: u32, entry: &[u8]) -> bool {
    fs::read(format!("/proc/{pid}/environ"))
        .map(|bytes| bytes.split(|b| *b == 0).any(|e| e == entry))
        .unwrap_or(false)
}

/// Whether `identity` names a live process: the PID exists, is not a
/// zombie, and started when the identity says. `None` when it is gone.
pub(crate) fn is_live(identity: &ProcessIdentity) -> Option<bool> {
    let current = stat(identity.pid)?;
    if current.is_dead() {
        return None;
    }
    Some(Some(current.start_time) == identity.start_time)
}

/// Every live process this boundary owns.
///
/// A process is owned when it is the root (matched by identity, not just
/// PID), carries the owner marker in its environment, or descends from an
/// owned process. Members of the root's process group are owned too, but
/// only while some evidence shows the group is still this one. The root is
/// such evidence until it is reaped, even as a zombie: until then its PID,
/// and with it the group's id, cannot pass to another process. So is any
/// other owned member: a group id cannot be reused while a member lives.
pub(crate) fn owned(root: Option<&ProcessIdentity>, marker: &[u8]) -> Vec<ProcessIdentity> {
    let me = std::process::id();
    let all: Vec<Stat> = pids()
        .into_iter()
        .filter(|pid| *pid != me)
        .filter_map(stat)
        .collect();
    let root_unreaped = root.is_some_and(|root| {
        all.iter().any(|s| {
            s.pid == root.pid
                && Some(s.start_time) == root.start_time
                && !matches!(s.state, 'X' | 'x')
        })
    });
    let stats: Vec<Stat> = all.into_iter().filter(|s| !s.is_dead()).collect();
    let mut owned: HashSet<u32> = HashSet::new();
    if let Some(root) = root {
        if stats
            .iter()
            .any(|s| s.pid == root.pid && Some(s.start_time) == root.start_time)
        {
            owned.insert(root.pid);
        }
    }
    for s in &stats {
        if carries(s.pid, marker) {
            owned.insert(s.pid);
        }
    }
    let close_over_children = |owned: &mut HashSet<u32>| loop {
        let before = owned.len();
        for s in &stats {
            if owned.contains(&s.ppid) {
                owned.insert(s.pid);
            }
        }
        if owned.len() == before {
            break;
        }
    };
    close_over_children(&mut owned);
    if let Some(root) = root {
        let group = root.pid as i32;
        if root_unreaped
            || stats
                .iter()
                .any(|s| s.pgrp == group && owned.contains(&s.pid))
        {
            for s in &stats {
                if s.pgrp == group {
                    owned.insert(s.pid);
                }
            }
            close_over_children(&mut owned);
        }
    }
    stats
        .iter()
        .filter(|s| owned.contains(&s.pid))
        .map(Stat::identity)
        .collect()
}

/// What happened to a signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signalled {
    /// Delivered to the process the identity names.
    Sent,
    /// The process had already gone.
    Gone,
    /// The PID now belongs to a different process; nothing was sent.
    Reused,
    /// No pidfd could be opened (a kernel before 5.3, or a seccomp filter
    /// that denies it), so the signal could not be bound to the process;
    /// nothing was sent.
    Unbound,
}

/// Open a pidfd for `pid`.
pub(crate) fn pidfd(pid: u32) -> io::Result<OwnedFd> {
    // SAFETY: pidfd_open takes a pid and a flags word and returns a new file
    // descriptor or -1; it touches no memory of ours.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was opened just now and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
}

/// Send `signal` to `identity`, and only to it.
///
/// A pidfd is opened first and the start time checked afterwards: if the
/// PID was reused before the pidfd opened, the check fails and nothing is
/// sent; if the process dies after it opened, the pidfd still names the
/// dead process and the signal goes nowhere. Without a pidfd nothing is
/// sent at all, since a signal sent by PID after the check could reach a
/// process that took the PID in between.
pub(crate) fn signal(identity: &ProcessIdentity, signal: libc::c_int) -> Signalled {
    signal_through(identity, signal, pidfd)
}

fn signal_through(
    identity: &ProcessIdentity,
    signal: libc::c_int,
    open: fn(u32) -> io::Result<OwnedFd>,
) -> Signalled {
    let fd = match open(identity.pid) {
        Ok(fd) => Some(fd),
        Err(error) if error.raw_os_error() == Some(libc::ESRCH) => return Signalled::Gone,
        Err(_) => None,
    };
    match (is_live(identity), fd) {
        (None, _) => Signalled::Gone,
        (Some(false), _) => Signalled::Reused,
        (Some(true), None) => Signalled::Unbound,
        (Some(true), Some(fd)) => {
            // SAFETY: `fd` is an open pidfd; a null siginfo means "as if
            // sent by kill(2)", and flags must be zero.
            let sent = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    fd.as_raw_fd(),
                    signal,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            if sent == 0 {
                Signalled::Sent
            } else {
                Signalled::Gone
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_name_with_spaces_and_parentheses() {
        let raw = "4242 (my (odd) name) S 1 4242 4242 0 -1 4194560 100 0 0 0 0 0 0 0 20 0 1 0 987654 1000 10 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0";
        let s = parse_stat(4242, raw).expect("parses");
        assert_eq!(s.name, "my (odd) name");
        assert_eq!(s.state, 'S');
        assert_eq!(s.ppid, 1);
        assert_eq!(s.pgrp, 4242);
        assert_eq!(s.start_time, 987654);
    }

    #[test]
    fn a_reused_pid_is_never_signalled() {
        let mut worker = std::process::Command::new("sleep")
            .arg("300")
            .spawn()
            .unwrap();
        let real = stat(worker.id()).unwrap().identity();
        // The identity of an earlier process that held the same PID.
        let earlier = ProcessIdentity {
            start_time: real.start_time.map(|t| t.saturating_sub(1)),
            ..real.clone()
        };
        assert_eq!(signal(&earlier, libc::SIGKILL), Signalled::Reused);
        assert_eq!(is_live(&real), Some(true), "the current occupant survives");
        assert_eq!(signal(&real, libc::SIGKILL), Signalled::Sent);
        worker.wait().unwrap();
        assert_eq!(signal(&real, libc::SIGKILL), Signalled::Gone);
    }

    #[test]
    fn nothing_is_sent_by_pid_when_no_pidfd_can_be_opened() {
        let mut worker = std::process::Command::new("sleep")
            .arg("300")
            .spawn()
            .unwrap();
        let id = stat(worker.id()).unwrap().identity();
        let denied = |_| Err(io::Error::from_raw_os_error(libc::ENOSYS));
        assert_eq!(
            signal_through(&id, libc::SIGKILL, denied),
            Signalled::Unbound
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(is_live(&id), Some(true), "nothing was sent");
        worker.kill().unwrap();
        worker.wait().unwrap();
    }

    #[test]
    fn rejects_truncated_stat() {
        assert!(parse_stat(1, "1 (x) S 0").is_none());
    }
}
