use std::path::PathBuf;

use agent_framework_learning::{
    GuidanceChange, GuidanceTarget, LearningStore, Outcome, Rating, Recorded, ResetScope,
    SignalKey, Verification, View,
};
use agent_framework_router::{Billing, Candidate, CandidateId, Policy, Router, Task, TaskKey};

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir()
        .join(format!(
            "af-learning-{name}-{}",
            uuid::Uuid::new_v4().simple()
        ))
        .join("learning.json")
}

fn codex() -> CandidateId {
    CandidateId::new("codex", "gpt-5.3-codex")
}

fn claude() -> CandidateId {
    CandidateId::new("claude-code", "opus")
}

fn router() -> Router {
    Router::new(
        vec![
            Candidate::new("codex", "gpt-5.3-codex", Billing::Subscription),
            Candidate::new("claude-code", "opus", Billing::Subscription),
        ],
        Policy::subscription_only(),
    )
}

/// Three repairs: one verified, one failed its tests, one whose checks
/// could not run.
fn repairs() -> Vec<Verification> {
    let task = TaskKey::new("ledger", "repair");
    let key = |run: &str| SignalKey::new(&task, &codex(), run);
    vec![
        Verification::new("r1:tests", key("r1"), Outcome::Passed, "tests"),
        Verification::new("r2:tests", key("r2"), Outcome::Failed, "tests")
            .detail("transfer_is_atomic failed"),
        Verification::new("r3:tests", key("r3"), Outcome::Unverified, "tests")
            .detail("fixture would not build"),
    ]
}

#[test]
fn replayed_repairs_survive_a_restart_and_count_once() {
    let path = scratch("replay");
    {
        let mut store = LearningStore::open(&path).unwrap();
        for v in repairs() {
            assert_eq!(store.record_verification(v).unwrap(), Recorded::New);
        }
    }
    let mut store = LearningStore::open(&path).unwrap();
    for v in repairs() {
        assert_eq!(store.record_verification(v).unwrap(), Recorded::Duplicate);
    }
    let task = TaskKey::new("ledger", "repair");
    let summary = store.summary(&task, &codex(), View::Real);
    assert_eq!(
        (summary.passed, summary.failed, summary.unverified),
        (1, 1, 1)
    );
    let score = store.score(&task, &codex(), View::Real).unwrap();
    assert_eq!(score.evidence, 2, "the unverified run is not evidence");
    assert!((score.value - 0.5).abs() < 1e-9);
    assert!(score.explanation.contains("1 unverified left unscored"));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn a_signal_that_cannot_be_saved_is_not_kept() {
    let path = scratch("unsaved");
    let dir = path.parent().unwrap().to_path_buf();
    let mut store = LearningStore::open(&path).unwrap();
    let [first, second, _] = <[Verification; 3]>::try_from(repairs()).unwrap();
    assert_eq!(store.record_verification(first).unwrap(), Recorded::New);

    // The store's directory becomes a file, so saving fails, much as a
    // full disk would.
    let saved = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::write(&dir, b"").unwrap();
    assert!(store.record_verification(second.clone()).is_err());
    assert_eq!(store.verifications().len(), 1);
    assert!(store.opt_out("ledger").is_err());
    assert!(!store.is_opted_out("ledger"));

    // Once the disk is back, with the store as it was, the same signal is
    // new, not a duplicate.
    std::fs::remove_file(&dir).unwrap();
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(&path, saved).unwrap();
    assert_eq!(store.record_verification(second).unwrap(), Recorded::New);
    assert_eq!(LearningStore::open(&path).unwrap().verifications().len(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn handles_on_one_store_keep_each_others_changes() {
    let path = scratch("shared");
    let [r1, r2, r3] = <[Verification; 3]>::try_from(repairs()).unwrap();

    // Both handles read the store before either wrote to it.
    let mut first = LearningStore::open(&path).unwrap();
    let mut second = LearningStore::open(&path).unwrap();
    assert_eq!(
        first.record_verification(r1.clone()).unwrap(),
        Recorded::New
    );
    assert_eq!(second.record_verification(r2).unwrap(), Recorded::New);
    assert_eq!(
        second.record_verification(r1).unwrap(),
        Recorded::Duplicate,
        "a signal recorded through one handle is known to the other"
    );
    first.opt_out("ledger").unwrap();
    assert_eq!(
        second.record_verification(r3).unwrap(),
        Recorded::OptedOut,
        "an opt-out through one handle holds for the other"
    );

    let reopened = LearningStore::open(&path).unwrap();
    assert_eq!(reopened.verifications().len(), 2);
    assert!(reopened.is_opted_out("ledger"));

    // Between changes a handle answers from what it read last.
    second.opt_in("ledger").unwrap();
    assert!(first.is_opted_out("ledger"));
    first.reload().unwrap();
    assert!(!first.is_opted_out("ledger"));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn concurrent_handles_lose_no_signals() {
    let path = scratch("concurrent");
    let task = TaskKey::new("ledger", "repair");
    std::thread::scope(|s| {
        for n in 0..8 {
            let (path, task) = (&path, &task);
            s.spawn(move || {
                let mut store = LearningStore::open(path).unwrap();
                let key = SignalKey::new(task, &codex(), format!("r{n}"));
                store
                    .record_verification(Verification::new(
                        format!("r{n}:tests"),
                        key.clone(),
                        Outcome::Passed,
                        "tests",
                    ))
                    .unwrap();
                store
                    .record_rating(Rating::up(format!("r{n}:review"), key))
                    .unwrap();
            });
        }
    });
    let store = LearningStore::open(&path).unwrap();
    assert_eq!((store.verifications().len(), store.ratings().len()), (8, 8));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn unverified_runs_alone_leave_a_candidate_unscored() {
    let mut store = LearningStore::in_memory();
    let task = TaskKey::new("ledger", "repair");
    store
        .record_verification(Verification::new(
            "r3:tests",
            SignalKey::new(&task, &claude(), "r3"),
            Outcome::Unverified,
            "tests",
        ))
        .unwrap();
    assert_eq!(store.score(&task, &claude(), View::Real), None);
    let selection = router()
        .route(
            &Task::new("ledger", "repair", "r4"),
            &store.scores(View::Real),
        )
        .unwrap();
    assert!(selection.ranked.iter().all(|r| r.score.is_none()));
}

#[test]
fn a_rating_changes_the_next_route_for_its_task_class_only() {
    let mut store = LearningStore::in_memory();
    let router = router();
    let scheduler = Task::new("platform", "scheduler-repair", "s1");
    let ledger = Task::new("platform", "ledger-repair", "l1");
    assert_eq!(
        router
            .route(&scheduler, &store.scores(View::Real))
            .unwrap()
            .chosen,
        codex()
    );
    assert_eq!(
        router
            .route(&ledger, &store.scores(View::Real))
            .unwrap()
            .chosen,
        codex()
    );

    store
        .record_rating(Rating::down(
            "s1:review",
            SignalKey::new(&scheduler.key, &codex(), "s1"),
        ))
        .unwrap();

    let next = router
        .route(
            &Task::new("platform", "scheduler-repair", "s2"),
            &store.scores(View::Real),
        )
        .unwrap();
    assert_eq!(next.chosen, claude());
    assert!(next.explain().contains("1 rating(s) averaging 0.00"));
    let other = router
        .route(
            &Task::new("platform", "ledger-repair", "l2"),
            &store.scores(View::Real),
        )
        .unwrap();
    assert_eq!(other.chosen, codex(), "another task class is untouched");
    let elsewhere = router
        .route(
            &Task::new("billing", "scheduler-repair", "b1"),
            &store.scores(View::Real),
        )
        .unwrap();
    assert_eq!(elsewhere.chosen, codex(), "another workspace is untouched");
}

#[test]
fn simulated_ratings_stay_out_of_real_routing() {
    let mut store = LearningStore::in_memory();
    let router = router();
    let task = Task::new("ledger", "repair", "sim");
    for n in 0..5 {
        let key = SignalKey::new(&task.key, &codex(), format!("sim-{n}"));
        assert_eq!(
            store
                .record_rating(Rating::down(format!("sim-{n}"), key).simulated())
                .unwrap(),
            Recorded::New
        );
    }
    assert!(store.ratings().is_empty());
    assert_eq!(store.simulated_ratings().len(), 5);
    assert_eq!(
        router
            .route(&task, &store.scores(View::Real))
            .unwrap()
            .chosen,
        codex()
    );
    assert_eq!(
        router
            .route(&task, &store.scores(View::WithSimulated))
            .unwrap()
            .chosen,
        claude()
    );
    // A real rating with a simulated one's id is not a duplicate of it.
    let key = SignalKey::new(&task.key, &codex(), "sim-0");
    assert_eq!(
        store.record_rating(Rating::up("sim-0", key)).unwrap(),
        Recorded::New
    );
    assert_eq!(store.reset_simulated(&ResetScope::all()).unwrap(), 5);
    assert_eq!(store.ratings().len(), 1);
}

#[test]
fn opting_out_stops_recording_and_scoring_and_reset_forgets() {
    let mut store = LearningStore::in_memory();
    let task = TaskKey::new("ledger", "repair");
    for v in repairs() {
        store.record_verification(v).unwrap();
    }
    store.opt_out("ledger").unwrap();
    assert!(store.score(&task, &codex(), View::Real).is_none());
    let late = Verification::new(
        "r9:tests",
        SignalKey::new(&task, &codex(), "r9"),
        Outcome::Passed,
        "tests",
    );
    assert_eq!(
        store.record_verification(late.clone()).unwrap(),
        Recorded::OptedOut
    );
    store.opt_in("ledger").unwrap();
    assert!(store.score(&task, &codex(), View::Real).is_some());
    assert_eq!(store.record_verification(late).unwrap(), Recorded::New);

    let other = TaskKey::new("ledger", "feature");
    store
        .record_rating(Rating::up("f1", SignalKey::new(&other, &codex(), "f1")))
        .unwrap();
    assert_eq!(
        store
            .reset(&ResetScope::workspace("ledger").task_class("repair"))
            .unwrap(),
        4
    );
    assert!(store.score(&task, &codex(), View::Real).is_none());
    assert!(store.score(&other, &codex(), View::Real).is_some());
}

#[test]
fn guidance_is_versioned_inspectable_and_reversible() {
    let path = scratch("guidance");
    let general = GuidanceTarget::model("codex", "gpt-5.3-codex");
    let repair = general.clone().for_task_class("repair");
    {
        let mut store = LearningStore::open(&path).unwrap();
        assert!(store
            .guidance_for("codex", "gpt-5.3-codex", "repair")
            .is_none());
        let v1 = store
            .propose_guidance(
                general.clone(),
                "Run the tests before you finish.",
                "2 unverified claims",
            )
            .unwrap();
        assert_eq!(v1, 1);
        // Proposed is not active.
        assert!(store
            .guidance_for("codex", "gpt-5.3-codex", "repair")
            .is_none());
        store.activate_guidance(&general, v1).unwrap();
        let v2 = store
            .propose_guidance(
                general.clone(),
                "Run the full test suite.",
                "partial runs missed failures",
            )
            .unwrap();
        store.activate_guidance(&general, v2).unwrap();
        let r1 = store
            .propose_guidance(
                repair.clone(),
                "Keep ledger writes in one transaction.",
                "r2 failed",
            )
            .unwrap();
        store.activate_guidance(&repair, r1).unwrap();
        assert!(store.activate_guidance(&repair, 7).is_err());
    }
    let mut store = LearningStore::open(&path).unwrap();
    let active = store
        .guidance_for("codex", "gpt-5.3-codex", "repair")
        .unwrap();
    assert_eq!((active.target, active.version), (repair.clone(), 1));
    assert_eq!(
        store
            .guidance_for("codex", "gpt-5.3-codex", "feature")
            .unwrap()
            .text,
        "Run the full test suite."
    );
    assert!(store
        .guidance_for("claude-code", "opus", "repair")
        .is_none());

    // Revert: the class-specific guidance goes, the model-wide one shows.
    assert_eq!(store.revert_guidance(&repair).unwrap(), Some(None));
    assert_eq!(
        store
            .guidance_for("codex", "gpt-5.3-codex", "repair")
            .unwrap()
            .version,
        2
    );
    assert_eq!(store.revert_guidance(&general).unwrap(), Some(Some(1)));
    assert_eq!(
        store
            .guidance_for("codex", "gpt-5.3-codex", "repair")
            .unwrap()
            .text,
        "Run the tests before you finish."
    );
    store.disable_guidance(&general).unwrap();
    assert!(store
        .guidance_for("codex", "gpt-5.3-codex", "repair")
        .is_none());

    let entry = store
        .guidance()
        .iter()
        .find(|e| e.target == general)
        .unwrap();
    assert_eq!(entry.versions.len(), 2);
    assert_eq!(entry.versions[1].reason, "partial runs missed failures");
    assert!(matches!(
        entry.changes.as_slice(),
        [
            GuidanceChange::Activated { version: 1, .. },
            GuidanceChange::Activated { version: 2, .. },
            GuidanceChange::Reverted {
                from: 2,
                to: Some(1),
                ..
            },
            GuidanceChange::Disabled { .. },
        ]
    ));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn reverting_an_activation_made_after_a_disable_leaves_guidance_off() {
    let mut store = LearningStore::in_memory();
    let target = GuidanceTarget::model("codex", "gpt-5.3-codex");
    let v1 = store
        .propose_guidance(target.clone(), "Run the tests before you finish.", "r2")
        .unwrap();
    let v2 = store
        .propose_guidance(target.clone(), "Run the full test suite.", "r5")
        .unwrap();
    store.activate_guidance(&target, v1).unwrap();
    store.disable_guidance(&target).unwrap();
    store.activate_guidance(&target, v2).unwrap();

    // Before v2 the guidance was off, so undoing v2 switches it off again
    // rather than bringing back the v1 that was withdrawn.
    assert_eq!(store.revert_guidance(&target).unwrap(), Some(None));
    assert!(store
        .guidance_for("codex", "gpt-5.3-codex", "repair")
        .is_none());
    assert_eq!(store.revert_guidance(&target).unwrap(), None);
}

#[cfg(feature = "experimental-evals")]
#[test]
fn evaluation_results_become_verifications() {
    use agent_framework_core::evaluation::{EvalItemResult, EvalResults, EvalScoreResult};
    use agent_framework_learning::bridges::evals;

    let mut results = EvalResults::new("local");
    results.eval_id = "e1".into();
    results.run_id = "run-7".into();
    for (id, status) in [("a", "pass"), ("b", "fail"), ("c", "error")] {
        results.items.push(EvalItemResult {
            item_id: id.into(),
            status: status.into(),
            scores: vec![EvalScoreResult {
                name: "tests_pass".into(),
                passed: Some(status == "pass"),
                ..Default::default()
            }],
            error_message: (status == "error").then(|| "sandbox timed out".to_string()),
            ..Default::default()
        });
    }
    let task = TaskKey::new("ledger", "repair");
    let signals = evals::verifications(&results, |item| {
        Some(SignalKey::new(
            &task,
            &codex(),
            format!("run-7:{}", item.item_id),
        ))
    });
    let outcomes: Vec<Outcome> = signals.iter().map(|v| v.outcome).collect();
    assert_eq!(
        outcomes,
        [Outcome::Passed, Outcome::Failed, Outcome::Unverified]
    );
    assert_eq!(signals[1].detail.as_deref(), Some("failed: tests_pass"));
    assert_eq!(signals[2].detail.as_deref(), Some("sandbox timed out"));
    let mut store = LearningStore::in_memory();
    for v in signals.iter().chain(signals.iter()) {
        store.record_verification(v.clone()).unwrap();
    }
    assert_eq!(store.verifications().len(), 3);
}

#[cfg(feature = "experimental-harness")]
#[test]
fn a_judge_verdict_becomes_a_verification() {
    use agent_framework_core::harness::JudgeVerdict;
    use agent_framework_learning::bridges::harness;

    let key = SignalKey::new(&TaskKey::new("ledger", "repair"), &codex(), "r1");
    let verdict = JudgeVerdict {
        answered: false,
        reasoning: "the transfer is still two writes".into(),
    };
    let v = harness::verification("r1:judge", key, &verdict);
    assert_eq!(v.outcome, Outcome::Failed);
    assert_eq!(v.method, "judge");
    assert_eq!(
        v.detail.as_deref(),
        Some("the transfer is still two writes")
    );
}

#[cfg(feature = "experimental-evals")]
#[test]
fn local_evaluations_of_different_runs_count_separately() {
    use agent_framework_core::evaluation::{keyword_check, EvalItem, Evaluator, LocalEvaluator};
    use agent_framework_core::prelude::Message;
    use agent_framework_learning::bridges::evals;

    // The local evaluator names every run after the evaluation and numbers
    // items from 0, so evaluating two repairs the same way gives the same
    // provider, evaluation, run and item ids for both.
    let local = LocalEvaluator::new(vec![keyword_check(["transaction"], false)]);
    let item = EvalItem::new(vec![
        Message::user("Make the transfer atomic."),
        Message::assistant("Both writes now share one transaction."),
    ]);
    let task = TaskKey::new("ledger", "repair");
    let mut store = LearningStore::in_memory();
    let mut recorded = Vec::new();
    for (run, candidate) in [("r1", codex()), ("r2", codex()), ("r2", claude())] {
        let results =
            futures::executor::block_on(local.evaluate(std::slice::from_ref(&item), "repair"))
                .unwrap();
        let signals =
            evals::verifications(&results, |_| Some(SignalKey::new(&task, &candidate, run)));
        // Recording a run's results twice still counts them once.
        for v in signals.iter().chain(&signals) {
            recorded.push(store.record_verification(v.clone()).unwrap());
        }
    }
    assert_eq!(
        recorded,
        [Recorded::New, Recorded::Duplicate].repeat(3),
        "{:?}",
        store.verifications()
    );
    assert_eq!(store.summary(&task, &codex(), View::Real).passed, 2);
    assert_eq!(store.summary(&task, &claude(), View::Real).passed, 1);

    // The key's fields are kept apart in the id, so moving a separator from
    // one field to the next does not make two keys look the same.
    let results = futures::executor::block_on(local.evaluate(&[item], "repair")).unwrap();
    let id = |workspace: &str, task_class: &str| {
        let key = SignalKey::new(&TaskKey::new(workspace, task_class), &codex(), "r1");
        evals::verifications(&results, |_| Some(key.clone()))[0]
            .signal_id
            .clone()
    };
    assert_ne!(id("ledger:repair", "x"), id("ledger", "repair:x"));
}
