//! Process ownership on Linux: detached helpers, concurrent trees in one
//! directory, unrelated workers, hung shutdowns and dropped handles.
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::time::Duration;

use agent_framework_sandbox::{
    is_alive, ExecutionBoundary, LaunchSpec, LocalProcessBoundary, OwnedProcess, ProcessIdentity,
    ShutdownPolicy, OWNER_ENV,
};
use tokio::io::AsyncReadExt;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "af-sandbox-{name}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The identity of a running PID, as the boundary would record it.
fn identity(pid: u32) -> ProcessIdentity {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).expect("process exists");
    let after = &raw[raw.rfind(')').unwrap() + 1..];
    let start: u64 = after.split_whitespace().nth(19).unwrap().parse().unwrap();
    ProcessIdentity {
        pid,
        start_time: Some(start),
        name: None,
    }
}

async fn read_pid(path: &Path) -> u32 {
    for _ in 0..200 {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(pid) = text.trim().parse() {
                return pid;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("no pid written to {}", path.display());
}

async fn gone_soon(identity: &ProcessIdentity) -> bool {
    for _ in 0..200 {
        if is_alive(identity) == Some(false) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// An agent stand-in that starts a helper in a new session (so it leaves
/// the agent's process group, as a daemonising helper does), records the
/// helper's PID, then waits on its input.
async fn agent_with_detached_helper(dir: &Path, tag: &str) -> (OwnedProcess, ProcessIdentity) {
    let pidfile = dir.join(format!("{tag}.helper.pid"));
    let script = format!(
        "setsid sh -c 'echo $$ > {pidfile}; exec sleep 300' </dev/null >/dev/null 2>&1 & exec cat",
        pidfile = pidfile.display()
    );
    let process = LocalProcessBoundary::new()
        .spawn(LaunchSpec::new("sh").arg("-c").arg(script).cwd(dir))
        .await
        .expect("spawns");
    let helper = identity(read_pid(&pidfile).await);
    (process, helper)
}

/// Whether `pid` is running (and not a zombie).
fn running(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|raw| {
        let state = raw[raw.rfind(')').unwrap() + 1..].split_whitespace().next();
        !matches!(state, Some("Z" | "X" | "x"))
    })
}

/// Kill `pid` if it is still running, so that a failing test leaves
/// nothing behind.
fn tidy(pid: u32) {
    if running(pid) {
        // SAFETY: kill takes a pid and a signal number.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    }
}

/// The processes now running with `token` in their environment.
fn carrying(token: &str) -> Vec<u32> {
    let marker = format!("{OWNER_ENV}={token}");
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .filter(|pid: &u32| {
            std::fs::read(format!("/proc/{pid}/environ"))
                .is_ok_and(|env| env.split(|b| *b == 0).any(|e| e == marker.as_bytes()))
        })
        .collect()
}

/// An agent stand-in that runs `before`, then starts a helper which stays
/// in the agent's process group but clears its environment, so that the
/// group is the only sign it is the agent's. The stand-in exits once the
/// helper is under way; the helper writes its PID to `pidfile`.
async fn agent_with_anonymous_helper(dir: &Path, before: &str) -> (OwnedProcess, PathBuf) {
    let pidfile = dir.join("anonymous.helper.pid");
    let script = format!(
        "{before}env -i sh -c 'echo $$ > {pidfile}; exec sleep 300' </dev/null >/dev/null 2>&1 & \
         while [ ! -s {pidfile} ]; do sleep 0.01; done; exit 0",
        pidfile = pidfile.display()
    );
    let process = LocalProcessBoundary::new()
        .spawn(LaunchSpec::new("sh").arg("-c").arg(script).cwd(dir))
        .await
        .expect("spawns");
    (process, pidfile)
}

fn quick() -> ShutdownPolicy {
    ShutdownPolicy {
        exit_grace: Duration::from_millis(500),
        term_grace: Duration::from_millis(500),
    }
}

#[tokio::test]
async fn a_process_that_exits_on_eof_needs_no_signal() {
    let mut process = LocalProcessBoundary::new()
        .spawn(LaunchSpec::new("sh").arg("-c").arg("cat >/dev/null"))
        .await
        .unwrap();
    drop(process.take_stdin());
    let report = process.shutdown(&quick()).await;
    assert!(report.exited_within_grace, "{report:?}");
    assert!(report.exit_status.unwrap().success());
    assert!(report.signalled.is_empty(), "{report:?}");
    assert!(report.verified, "the tree could be looked at afterwards");
    assert!(report.is_clean());
}

#[tokio::test]
async fn processes_carry_their_own_owner_token() {
    let mut process = LocalProcessBoundary::new()
        .spawn(
            LaunchSpec::new("sh")
                .arg("-c")
                .arg(format!("printf %s \"${OWNER_ENV}\"")),
        )
        .await
        .unwrap();
    let mut out = String::new();
    process
        .take_stdout()
        .unwrap()
        .read_to_string(&mut out)
        .await
        .unwrap();
    assert_eq!(Some(out.as_str()), process.owner_token());
    process.shutdown(&quick()).await;
}

#[tokio::test]
async fn a_detached_helper_is_stopped_with_its_agent() {
    let dir = scratch("detached");
    let (mut process, helper) = agent_with_detached_helper(&dir, "a").await;
    assert_eq!(is_alive(&helper), Some(true));
    assert!(
        process.owned().contains(&helper),
        "the helper left the group but carries the owner token"
    );
    let report = process.shutdown(&quick()).await;
    assert!(report.exited_within_grace, "cat exits once stdin closes");
    assert!(report.signalled.contains(&helper), "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    assert!(gone_soon(&helper).await, "helper {helper} survived");
}

#[tokio::test]
async fn an_unrelated_worker_and_a_concurrent_session_in_the_same_directory_survive() {
    let dir = scratch("concurrent");
    // A worker the host started itself, in the same directory.
    let mut unrelated = std::process::Command::new("sleep")
        .arg("300")
        .current_dir(&dir)
        .spawn()
        .unwrap();
    let unrelated_id = identity(unrelated.id());
    let (mut first, first_helper) = agent_with_detached_helper(&dir, "first").await;
    let (mut second, second_helper) = agent_with_detached_helper(&dir, "second").await;
    let second_root = identity(second.id().unwrap());

    let report = first.shutdown(&quick()).await;
    assert!(report.is_clean(), "{report:?}");
    assert!(gone_soon(&first_helper).await);
    for (what, id) in [
        ("unrelated worker", &unrelated_id),
        ("second agent", &second_root),
        ("second agent's helper", &second_helper),
    ] {
        assert_eq!(
            is_alive(id),
            Some(true),
            "{what} was stopped with the first agent"
        );
        assert!(
            !report.signalled.contains(id),
            "{what} was signalled: {report:?}"
        );
    }

    let report = second.shutdown(&quick()).await;
    assert!(report.is_clean(), "{report:?}");
    assert!(gone_soon(&second_helper).await);
    assert_eq!(is_alive(&unrelated_id), Some(true));
    unrelated.kill().unwrap();
    unrelated.wait().unwrap();
}

#[tokio::test]
async fn a_process_that_ignores_shutdown_is_forced() {
    // Ignores both end of input and SIGTERM (an ignored signal stays
    // ignored across exec, so the sleeps ignore it too).
    let mut process = LocalProcessBoundary::new()
        .spawn(
            LaunchSpec::new("sh")
                .arg("-c")
                .arg("trap '' TERM; while :; do sleep 1; done"),
        )
        .await
        .unwrap();
    let root = identity(process.id().unwrap());
    let started = std::time::Instant::now();
    let report = process
        .shutdown(&ShutdownPolicy {
            exit_grace: Duration::from_millis(200),
            term_grace: Duration::from_millis(200),
        })
        .await;
    assert!(!report.exited_within_grace);
    assert!(report.signalled.contains(&root), "{report:?}");
    assert!(report.killed.contains(&root), "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    assert!(report.exit_status.is_some(), "the root is reaped");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "bounded by the policy"
    );
    assert_eq!(is_alive(&root), Some(false));
}

#[tokio::test]
async fn dropping_without_shutdown_kills_the_tree() {
    let dir = scratch("drop");
    let (process, helper) = agent_with_detached_helper(&dir, "dropped").await;
    let root = identity(process.id().unwrap());
    drop(process);
    assert!(gone_soon(&helper).await, "helper {helper} survived a drop");
    assert!(gone_soon(&root).await);
}

#[tokio::test]
async fn a_second_shutdown_is_a_no_op() {
    let mut process = LocalProcessBoundary::new()
        .spawn(LaunchSpec::new("true"))
        .await
        .unwrap();
    let first = process.shutdown(&quick()).await;
    assert!(first.exit_status.is_some());
    let second = process.shutdown(&quick()).await;
    assert_eq!(second, Default::default());
}

#[tokio::test]
async fn a_reused_pid_reads_as_not_alive() {
    let mut worker = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .unwrap();
    let real = identity(worker.id());
    let earlier_occupant = ProcessIdentity {
        start_time: real.start_time.map(|t| t.saturating_sub(1)),
        ..real.clone()
    };
    assert_eq!(is_alive(&real), Some(true));
    assert_eq!(is_alive(&earlier_occupant), Some(false));
    worker.kill().unwrap();
    worker.wait().unwrap();
}

/// An agent stand-in with a helper outside its group that ignores the
/// polite signal and keeps starting helpers of its own, so that some start
/// after the boundary last looked at the tree. Returns the agent and its
/// owner token.
async fn agent_with_restless_helper() -> (OwnedProcess, String) {
    let script = "setsid sh -c 'trap \"\" TERM; while :; do sleep 300 & sleep 0.002; done' \
                  </dev/null >/dev/null 2>&1 & exec cat";
    let process = LocalProcessBoundary::new()
        .spawn(LaunchSpec::new("sh").arg("-c").arg(script))
        .await
        .unwrap();
    let token = process.owner_token().unwrap().to_string();
    tokio::time::sleep(Duration::from_millis(50)).await;
    (process, token)
}

/// What still carries `token` once kills have had a moment to land. Kills
/// it before returning, so that a failing test leaves nothing behind.
async fn left_carrying(token: &str) -> Vec<u32> {
    for _ in 0..100 {
        if carrying(token).is_empty() {
            return Vec::new();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let left = carrying(token);
    for _ in 0..100 {
        let stray = carrying(token);
        if stray.is_empty() {
            break;
        }
        stray.into_iter().for_each(tidy);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    left
}

#[tokio::test]
async fn a_helper_started_while_the_tree_is_being_killed_is_killed_too() {
    let (mut process, token) = agent_with_restless_helper().await;
    let report = process
        .shutdown(&ShutdownPolicy {
            exit_grace: Duration::from_millis(100),
            term_grace: Duration::from_millis(100),
        })
        .await;
    let left = left_carrying(&token).await;
    assert!(left.is_empty(), "{} left running: {left:?}", left.len());
    assert!(report.is_clean(), "survivors: {:?}", report.survivors);
}

#[tokio::test]
async fn a_helper_started_while_a_dropped_tree_is_being_killed_is_killed_too() {
    let (process, token) = agent_with_restless_helper().await;
    drop(process);
    let left = left_carrying(&token).await;
    assert!(left.is_empty(), "{} left running: {left:?}", left.len());
}

#[tokio::test]
async fn a_helper_in_the_group_of_a_root_that_already_exited_is_stopped() {
    let dir = scratch("anonymous-exited");
    let (mut process, pidfile) = agent_with_anonymous_helper(&dir, "").await;
    let helper = identity(read_pid(&pidfile).await);
    let root = identity(process.id().unwrap());
    assert!(gone_soon(&root).await, "the root exits by itself");
    let report = process.shutdown(&quick()).await;
    let stopped = gone_soon(&helper).await;
    tidy(helper.pid);
    assert!(report.signalled.contains(&helper), "{report:?}");
    assert!(stopped, "helper {helper} survived");
    assert!(report.is_clean(), "{report:?}");
}

#[tokio::test]
async fn a_helper_started_as_the_root_exits_within_the_grace_is_stopped() {
    let dir = scratch("anonymous-grace");
    // Started once the shutdown has begun and first looked at the tree.
    let (mut process, pidfile) =
        agent_with_anonymous_helper(&dir, "cat >/dev/null; sleep 0.2; ").await;
    let report = process
        .shutdown(&ShutdownPolicy {
            exit_grace: Duration::from_secs(2),
            term_grace: Duration::from_millis(500),
        })
        .await;
    let helper = read_pid(&pidfile).await;
    for _ in 0..200 {
        if !running(helper) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let stopped = !running(helper);
    tidy(helper);
    assert!(report.exited_within_grace, "{report:?}");
    assert!(
        report.signalled.iter().any(|p| p.pid == helper),
        "{report:?}"
    );
    assert!(stopped, "helper {helper} survived");
    assert!(report.is_clean(), "{report:?}");
}

#[tokio::test]
async fn a_helper_in_the_group_of_a_root_the_host_waited_for_is_stopped() {
    let dir = scratch("anonymous-waited");
    let (mut process, pidfile) = agent_with_anonymous_helper(&dir, "").await;
    let helper = identity(read_pid(&pidfile).await);
    assert!(process.wait().await.unwrap().success());
    let report = process.shutdown(&quick()).await;
    let stopped = gone_soon(&helper).await;
    tidy(helper.pid);
    assert!(report.signalled.contains(&helper), "{report:?}");
    assert!(stopped, "helper {helper} survived");
    assert!(report.is_clean(), "{report:?}");
}
