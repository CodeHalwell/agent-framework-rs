//! Feedback-driven routing for agent-framework-rs.
//!
//! A [`LearningStore`] keeps two kinds of feedback about the runs a router
//! chose, and keeps them apart:
//!
//! * **[`Verification`]** results: what an independent check of the work
//!   found (tests run against a fresh checkout, an evaluator, a judge).
//!   [`Unverified`](Outcome::Unverified) results are kept but never scored:
//!   missing evidence is not evidence of failure.
//! * **[`Rating`]s**: a person's explicit judgement. Ratings marked
//!   [simulated](Rating::simulated) live in a partition of their own and
//!   count only in [`View::WithSimulated`].
//!
//! Every signal carries a [`SignalKey`] (workspace, task class, provider,
//! exact model, run) and a stable signal id; recording an id a second time
//! changes nothing, so replaying a run's signals after a restart never
//! double-counts them. The store is written through to a JSON file after
//! every change.
//!
//! [`LearningStore::scores`] is a
//! [`ScoreSource`](agent_framework_router::ScoreSource) for
//! `agent-framework-router`: a candidate's score for a task class comes
//! only from signals for that workspace and task class, so a rating changes
//! the next route for that class and no other.
//!
//! The store also keeps model-specific prompt [guidance](GuidanceTarget):
//! each change is a new version with its reason, activation is explicit, and
//! [`revert_guidance`](LearningStore::revert_guidance) undoes it.
//! A workspace can [opt out](LearningStore::opt_out), and
//! [`reset`](LearningStore::reset) forgets signals by scope.
//!
//! Behind `experimental-evals` and `experimental-harness`, [`bridges`]
//! turns the framework's evaluation results and harness judge verdicts into
//! verification signals.
//!
//! ```
//! use agent_framework_learning::{LearningStore, Outcome, Rating, SignalKey, Verification, View};
//! use agent_framework_router::{Billing, Candidate, Policy, Router, Task};
//!
//! let router = Router::new(
//!     vec![
//!         Candidate::new("codex", "gpt-5.3-codex", Billing::Subscription),
//!         Candidate::new("claude-code", "opus", Billing::Subscription),
//!     ],
//!     Policy::subscription_only(),
//! );
//! let mut store = LearningStore::in_memory();
//! let task = Task::new("ledger", "repair", "run-1");
//! let first = router.route(&task, &store.scores(View::Real)).unwrap();
//! assert_eq!(first.chosen.provider, "codex");
//!
//! // The patch failed its tests, and the reviewer agreed.
//! let key = SignalKey::new(&task.key, &first.chosen, "run-1");
//! store
//!     .record_verification(Verification::new("run-1:tests", key.clone(), Outcome::Failed, "tests"))
//!     .unwrap();
//! store.record_rating(Rating::down("run-1:review", key)).unwrap();
//!
//! let next = router
//!     .route(&Task::new("ledger", "repair", "run-2"), &store.scores(View::Real))
//!     .unwrap();
//! assert_eq!(next.chosen.provider, "claude-code");
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod bridges;
mod guidance;
mod signal;
mod store;

pub use guidance::{
    ActiveGuidance, GuidanceChange, GuidanceEntry, GuidanceTarget, GuidanceVersion,
};
pub use signal::{Outcome, Rating, SignalKey, Verification};
pub use store::{
    LearningError, LearningStore, Recorded, ResetScope, Scores, Scoring, Summary, View,
};
