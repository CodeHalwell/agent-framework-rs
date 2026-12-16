use agent_framework_router::{
    edit_digest, AttemptOutcome, Billing, Candidate, CandidateId, EditClaim, ExclusionReason,
    JournalError, NoScores, Policy, Recovery, RouteError, Router, RunJournal, Score,
    SelectionReason, Task, TaskKey,
};

fn fleet() -> Vec<Candidate> {
    vec![
        Candidate::new("codex", "gpt-5.3-codex", Billing::Subscription)
            .capabilities(["edit", "shell"]),
        Candidate::new("claude-code", "opus", Billing::Subscription)
            .capabilities(["edit", "shell"]),
        Candidate::new("antigravity", "gemini-3-pro", Billing::Subscription).capability("edit"),
        Candidate::new("openai", "gpt-5.3", Billing::PaidApi).capabilities(["edit", "shell"]),
        Candidate::new("ollama", "qwen3-coder", Billing::Local).capabilities(["edit", "shell"]),
    ]
}

fn task(run: &str) -> Task {
    Task::new("ledger", "repair", run).requires("edit")
}

#[test]
fn ties_keep_declared_order_and_unscored_candidates_say_so() {
    let router = Router::new(fleet(), Policy::subscription_only());
    let selection = router.route(&task("r1"), &NoScores).unwrap();
    assert_eq!(selection.chosen, CandidateId::new("codex", "gpt-5.3-codex"));
    assert_eq!(selection.reason, SelectionReason::Ranked);
    assert!(selection.ranked.iter().all(|r| r.score.is_none()));
    assert_eq!(selection.ranked.len(), 3);
    assert!(selection.explain().contains("unscored"));
}

#[test]
fn scores_rank_the_eligible_candidates() {
    let router = Router::new(fleet(), Policy::subscription_only());
    let scores = |_: &TaskKey, id: &CandidateId| match id.provider.as_str() {
        "claude-code" => Some(Score::new(0.9, 6, "5 of 6 verified")),
        "codex" => Some(Score::new(0.4, 5, "2 of 5 verified")),
        _ => None,
    };
    let selection = router.route(&task("r1"), &scores).unwrap();
    assert_eq!(selection.chosen.provider, "claude-code");
    let order: Vec<&str> = selection
        .ranked
        .iter()
        .map(|r| r.candidate.provider.as_str())
        .collect();
    assert_eq!(order, ["claude-code", "antigravity", "codex"]);
}

#[test]
fn subscription_only_never_falls_back() {
    let candidates = vec![
        Candidate::new("codex", "gpt-5.3-codex", Billing::Subscription)
            .capability("edit")
            .unavailable("signed out"),
        Candidate::new("openai", "gpt-5.3", Billing::PaidApi).capability("edit"),
        Candidate::new("ollama", "qwen3-coder", Billing::Local).capability("edit"),
    ];
    let router = Router::new(candidates, Policy::subscription_only());
    // Whatever the paid and local candidates score.
    let scores = |_: &TaskKey, _: &CandidateId| Some(Score::new(1.0, 100, "excellent"));
    match router.route(&task("r1"), &scores).unwrap_err() {
        RouteError::NoEligibleCandidate { excluded, .. } => {
            assert_eq!(excluded.len(), 3);
            assert!(matches!(
                excluded[0].reason,
                ExclusionReason::Unavailable { .. }
            ));
            assert_eq!(
                excluded[1].reason,
                ExclusionReason::Billing {
                    billing: Billing::PaidApi
                }
            );
            assert_eq!(
                excluded[2].reason,
                ExclusionReason::Billing {
                    billing: Billing::Local
                }
            );
        }
        other => panic!("{other:?}"),
    }
    // Exploration cannot reach them either.
    let router = Router::new(
        router.candidates().to_vec(),
        Policy::subscription_only().explore(1.0, 5, 1000),
    );
    assert!(router.route(&task("r2"), &scores).is_err());
}

#[test]
fn capabilities_and_provider_rules_filter() {
    let router = Router::new(fleet(), Policy::any().deny_provider("codex"));
    let selection = router
        .route(&task("r1").requires("shell"), &NoScores)
        .unwrap();
    assert_eq!(selection.chosen.provider, "claude-code");
    let reasons: Vec<(&str, &ExclusionReason)> = selection
        .excluded
        .iter()
        .map(|e| (e.candidate.provider.as_str(), &e.reason))
        .collect();
    assert_eq!(reasons[0], ("codex", &ExclusionReason::ProviderDenied));
    assert_eq!(
        reasons[1],
        (
            "antigravity",
            &ExclusionReason::MissingCapabilities {
                missing: vec!["shell".into()]
            }
        )
    );
    let only = Router::new(fleet(), Policy::any().only_providers(["ollama"]));
    assert_eq!(
        only.route(&task("r1"), &NoScores).unwrap().chosen.provider,
        "ollama"
    );
}

#[test]
fn a_pin_wins_and_is_never_substituted() {
    let scores = |_: &TaskKey, id: &CandidateId| {
        (id.provider == "codex").then(|| Score::new(1.0, 50, "best"))
    };
    let pinned = Router::new(
        fleet(),
        Policy::subscription_only()
            .pin("antigravity", Some("gemini-3-pro"))
            .explore(1.0, 5, 1000),
    );
    let selection = pinned.route(&task("r1"), &scores).unwrap();
    assert_eq!(selection.chosen.provider, "antigravity");
    assert!(matches!(selection.reason, SelectionReason::Pinned { .. }));

    // Pinned to an exact model that is not offered.
    let missing = Router::new(fleet(), Policy::any().pin("codex", Some("gpt-4")));
    assert!(matches!(
        missing.route(&task("r1"), &scores).unwrap_err(),
        RouteError::PinNotFound { .. }
    ));
    // Pinned to a paid candidate under subscription-only.
    let paid = Router::new(fleet(), Policy::subscription_only().pin("openai", None));
    match paid.route(&task("r1"), &scores).unwrap_err() {
        RouteError::PinRejected { excluded, .. } => assert_eq!(
            excluded[0].reason,
            ExclusionReason::Billing {
                billing: Billing::PaidApi
            }
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn exploration_is_bounded_deterministic_and_explained() {
    let scores = |_: &TaskKey, id: &CandidateId| match id.provider.as_str() {
        "codex" => Some(Score::new(0.9, 20, "well tried")),
        "claude-code" => Some(Score::new(0.8, 1, "one run")),
        _ => Some(Score::new(0.1, 1, "one bad run")),
    };
    let router = Router::new(fleet(), Policy::subscription_only().explore(0.3, 2, 3));
    let mut explored = 0;
    for n in 0..400 {
        let run = format!("run-{n}");
        let first = router.route(&task(&run), &scores).unwrap();
        let again = router.route(&task(&run), &scores).unwrap();
        assert_eq!(first.chosen, again.chosen, "same run, same choice");
        match &first.reason {
            SelectionReason::Explored {
                instead_of,
                draw,
                rate,
            } => {
                explored += 1;
                assert!(draw < rate);
                assert_eq!(instead_of.provider, "codex");
                // Only within the top two.
                assert_eq!(first.chosen.provider, "claude-code");
                assert!(first.explain().contains("explored"));
            }
            SelectionReason::Ranked => assert_eq!(first.chosen.provider, "codex"),
            other => panic!("{other:?}"),
        }
    }
    assert!((80..=160).contains(&explored), "explored {explored} of 400");

    // Off by default.
    let quiet = Router::new(fleet(), Policy::subscription_only());
    assert!((0..100).all(|n| {
        quiet
            .route(&task(&format!("run-{n}")), &scores)
            .unwrap()
            .reason
            == SelectionReason::Ranked
    }));
}

#[test]
fn selections_serialise_for_the_run_record() {
    let router = Router::new(fleet(), Policy::subscription_only());
    let selection = router.route(&task("r1"), &NoScores).unwrap();
    let json = serde_json::to_value(&selection).unwrap();
    assert_eq!(json["chosen"]["provider"], "codex");
    assert_eq!(json["excluded"][0]["reason"]["kind"], "billing");
    let back: agent_framework_router::Selection = serde_json::from_value(json).unwrap();
    assert_eq!(back, selection);
}

#[test]
fn recovery_never_applies_an_edit_twice() {
    let dir = std::env::temp_dir().join(format!("af-router-{}", uuid_like()));
    let path = dir.join("runs.json");
    let router = Router::new(fleet(), Policy::subscription_only());
    let patch = edit_digest(b"--- a/ledger.rs\n+++ b/ledger.rs\n@@ transfer @@");

    // First process: starts, applies the patch, dies before finishing.
    {
        let mut journal = RunJournal::open(&path).unwrap();
        assert_eq!(journal.recover("r1"), Recovery::Fresh);
        let selection = router.route(&task("r1"), &NoScores).unwrap();
        let attempt = journal.begin(&selection).unwrap();
        assert_eq!(
            journal.claim_edit("r1", attempt, &patch).unwrap(),
            EditClaim::Claimed
        );
    }

    // Second process: the attempt is open, and its edit is known.
    let mut journal = RunJournal::open(&path).unwrap();
    let Recovery::Interrupted { attempt } = journal.recover("r1") else {
        panic!("{:?}", journal.recover("r1"));
    };
    assert_eq!(attempt.edits, std::slice::from_ref(&patch));
    let selection = router.route(&task("r1"), &NoScores).unwrap();
    assert!(matches!(
        journal.begin(&selection),
        Err(JournalError::AttemptOpen { attempt: 1, .. })
    ));
    journal
        .abandon("r1", attempt.number, "process restarted")
        .unwrap();

    // Reroute away from the candidate that was interrupted.
    let retry = router
        .route_excluding(&task("r1"), &NoScores, &journal.tried("r1"))
        .unwrap();
    assert_eq!(retry.chosen.provider, "claude-code");
    let second = journal.begin(&retry).unwrap();
    assert_eq!(second, 2);
    // The same patch from the new attempt is refused.
    assert_eq!(
        journal.claim_edit("r1", second, &patch).unwrap(),
        EditClaim::AlreadyApplied { attempt: 1 }
    );
    journal
        .finish("r1", second, AttemptOutcome::Succeeded)
        .unwrap();

    // Third process: settled, nothing more to run.
    let mut journal = RunJournal::open(&path).unwrap();
    assert!(matches!(journal.recover("r1"), Recovery::Settled { attempt } if attempt.number == 2));
    assert!(matches!(
        journal.begin(&retry),
        Err(JournalError::AlreadySettled { attempt: 2, .. })
    ));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_failed_attempt_is_closed_and_cannot_be_finished_again() {
    let router = Router::new(fleet(), Policy::subscription_only());
    let mut journal = RunJournal::in_memory();
    let selection = router.route(&task("r9"), &NoScores).unwrap();
    let attempt = journal.begin(&selection).unwrap();
    journal
        .finish(
            "r9",
            attempt,
            AttemptOutcome::Failed {
                reason: "tests failed".into(),
            },
        )
        .unwrap();
    assert!(matches!(journal.recover("r9"), Recovery::Failed { attempts } if attempts.len() == 1));
    assert!(journal
        .finish("r9", attempt, AttemptOutcome::Succeeded)
        .is_err());
    assert_eq!(journal.recover("other"), Recovery::Fresh);
}

fn uuid_like() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

#[test]
fn a_change_that_cannot_be_saved_is_not_kept() {
    let dir = std::env::temp_dir().join(format!("af-router-{}", uuid_like()));
    let path = dir.join("runs.json");
    let router = Router::new(fleet(), Policy::subscription_only());
    let patch = edit_digest(b"--- a/ledger.rs\n+++ b/ledger.rs\n@@ fee @@");
    let mut journal = RunJournal::open(&path).unwrap();
    let attempt = journal
        .begin(&router.route(&task("r1"), &NoScores).unwrap())
        .unwrap();

    // The journal's directory becomes a file, so every save fails, much
    // as a full disk would.
    let saved = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::write(&dir, b"").unwrap();
    assert!(matches!(
        journal.claim_edit("r1", attempt, &patch),
        Err(JournalError::Io(_))
    ));
    assert!(journal.applied_edits("r1").is_empty());
    assert!(journal
        .finish("r1", attempt, AttemptOutcome::Succeeded)
        .is_err());
    assert!(matches!(
        journal.recover("r1"),
        Recovery::Interrupted { .. }
    ));
    assert!(journal
        .begin(&router.route(&task("r2"), &NoScores).unwrap())
        .is_err());
    assert_eq!(journal.recover("r2"), Recovery::Fresh);
    assert!(journal.remove("r1").is_err());
    assert!(matches!(
        journal.recover("r1"),
        Recovery::Interrupted { .. }
    ));

    // Once the disk is back, with the journal as it was, the same claim
    // goes through, once.
    std::fs::remove_file(&dir).unwrap();
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(&path, saved).unwrap();
    assert_eq!(
        journal.claim_edit("r1", attempt, &patch).unwrap(),
        EditClaim::Claimed
    );
    assert_eq!(
        journal.claim_edit("r1", attempt, &patch).unwrap(),
        EditClaim::AlreadyApplied { attempt }
    );
    let reopened = RunJournal::open(&path).unwrap();
    assert_eq!(
        reopened.applied_edits("r1"),
        std::iter::once(patch).collect()
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn handles_on_one_journal_check_against_the_file() {
    let dir = std::env::temp_dir().join(format!("af-router-{}", uuid_like()));
    let path = dir.join("runs.json");
    let router = Router::new(fleet(), Policy::subscription_only());
    let patch = edit_digest(b"--- a/ledger.rs\n+++ b/ledger.rs\n@@ audit @@");
    let selection = router.route(&task("r1"), &NoScores).unwrap();

    // Both handles read the journal before either wrote to it.
    let mut first = RunJournal::open(&path).unwrap();
    let mut second = RunJournal::open(&path).unwrap();
    let attempt = first.begin(&selection).unwrap();
    assert!(matches!(
        second.begin(&selection),
        Err(JournalError::AttemptOpen { attempt: 1, .. })
    ));
    assert_eq!(
        first.claim_edit("r1", attempt, &patch).unwrap(),
        EditClaim::Claimed
    );
    assert_eq!(
        second.claim_edit("r1", attempt, &patch).unwrap(),
        EditClaim::AlreadyApplied { attempt }
    );

    // Neither handle's change erases the other's.
    let other = second
        .begin(&router.route(&task("r2"), &NoScores).unwrap())
        .unwrap();
    first
        .finish("r1", attempt, AttemptOutcome::Succeeded)
        .unwrap();
    let reopened = RunJournal::open(&path).unwrap();
    assert!(matches!(reopened.recover("r1"), Recovery::Settled { .. }));
    assert!(
        matches!(reopened.recover("r2"), Recovery::Interrupted { attempt } if attempt.number == other)
    );

    // Between changes a handle answers from what it read last.
    assert!(matches!(second.recover("r1"), Recovery::Interrupted { .. }));
    second.reload().unwrap();
    assert!(matches!(second.recover("r1"), Recovery::Settled { .. }));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn concurrent_handles_claim_an_edit_once() {
    let dir = std::env::temp_dir().join(format!("af-router-{}", uuid_like()));
    let path = dir.join("runs.json");
    let router = Router::new(fleet(), Policy::subscription_only());
    let attempt = RunJournal::open(&path)
        .unwrap()
        .begin(&router.route(&task("r1"), &NoScores).unwrap())
        .unwrap();
    let shared = edit_digest(b"--- a/ledger.rs\n+++ b/ledger.rs\n@@ shared @@");

    let claims: Vec<(EditClaim, EditClaim)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..8)
            .map(|n| {
                let (path, shared) = (&path, &shared);
                s.spawn(move || {
                    let mut journal = RunJournal::open(path).unwrap();
                    let own = edit_digest(format!("own edit {n}").as_bytes());
                    (
                        journal.claim_edit("r1", attempt, &own).unwrap(),
                        journal.claim_edit("r1", attempt, shared).unwrap(),
                    )
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    assert!(claims.iter().all(|(own, _)| *own == EditClaim::Claimed));
    assert_eq!(
        claims
            .iter()
            .filter(|(_, shared)| *shared == EditClaim::Claimed)
            .count(),
        1,
        "{claims:?}"
    );
    assert_eq!(
        RunJournal::open(&path).unwrap().applied_edits("r1").len(),
        9
    );
    std::fs::remove_dir_all(dir).unwrap();
}
