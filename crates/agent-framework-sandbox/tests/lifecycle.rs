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
        if !is_alive(identity) {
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
    assert!(is_alive(&helper));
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
        assert!(is_alive(id), "{what} was stopped with the first agent");
        assert!(
            !report.signalled.contains(id),
            "{what} was signalled: {report:?}"
        );
    }

    let report = second.shutdown(&quick()).await;
    assert!(report.is_clean(), "{report:?}");
    assert!(gone_soon(&second_helper).await);
    assert!(is_alive(&unrelated_id));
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
    assert!(!is_alive(&root));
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
    assert!(is_alive(&real));
    assert!(!is_alive(&earlier_occupant));
    worker.kill().unwrap();
    worker.wait().unwrap();
}
