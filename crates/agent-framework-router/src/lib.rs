//! Model routing for agent-framework-rs.
//!
//! A [`Router`] chooses one provider-and-model [`Candidate`] for each
//! [`Task`]:
//!
//! 1. **Filter.** Candidates the host marked unavailable, billed in a way the
//!    [`Policy`] does not allow, from a provider it excludes, or lacking a
//!    capability the task requires are left out, each with its reason.
//! 2. **Pin.** A pinned provider (and optionally exact model) is chosen
//!    outright. A pin that cannot be honoured is an error, never a
//!    substitution.
//! 3. **Rank.** The rest are ranked by a [`ScoreSource`], best first.
//!    Candidates with no evidence rank at the policy's prior and are recorded
//!    as unscored; ties keep declared order.
//! 4. **Explore.** Optionally, a bounded share of runs pick a little-tried
//!    candidate near the top instead. The draw is derived from the run id,
//!    so routing a run again chooses the same way.
//!
//! The result is a [`Selection`]: the choice, the ranking, every exclusion
//! and the policy, serializable and [explainable](Selection::explain).
//!
//! A [`Policy::subscription_only`] router never falls back to a paid API or a
//! local model: with no subscription available, routing fails with
//! [`RouteError::NoEligibleCandidate`].
//!
//! The [`RunJournal`] covers recovery: it records each attempt and each edit
//! it applies, so a run interrupted after an edit landed is not applied
//! twice.
//!
//! The crate holds no scores of its own; `agent-framework-learning` provides
//! a [`ScoreSource`] built from verification results and ratings.
//!
//! ```
//! use agent_framework_router::{Billing, Candidate, NoScores, Policy, Router, Task};
//!
//! let router = Router::new(
//!     vec![
//!         Candidate::new("codex", "gpt-5.3-codex", Billing::Subscription).capability("edit"),
//!         Candidate::new("openai", "gpt-5.3", Billing::PaidApi).capability("edit"),
//!         Candidate::new("claude-code", "opus", Billing::Subscription)
//!             .capability("edit")
//!             .unavailable("not signed in"),
//!     ],
//!     Policy::subscription_only(),
//! );
//! let task = Task::new("ledger-service", "repair", "run-1").requires("edit");
//! let selection = router.route(&task, &NoScores).unwrap();
//! assert_eq!(selection.chosen.provider, "codex");
//! assert_eq!(selection.excluded.len(), 2);
//! println!("{}", selection.explain());
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

mod candidate;
mod journal;
mod policy;
mod route;
mod score;

pub use candidate::{Availability, Billing, Candidate, CandidateId, Task, TaskKey};
pub use journal::{
    edit_digest, Attempt, AttemptOutcome, AttemptState, EditClaim, JournalError, Recovery,
    RunJournal,
};
pub use policy::{Exploration, Pin, Policy};
pub use route::{
    Exclusion, ExclusionReason, RankedCandidate, RouteError, Router, Selection, SelectionReason,
};
pub use score::{NoScores, Score, ScoreSource};
