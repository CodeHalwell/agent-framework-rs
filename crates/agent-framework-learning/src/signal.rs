//! The two kinds of feedback, and what they are keyed by.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use agent_framework_router::{CandidateId, TaskKey};
use serde::{Deserialize, Serialize};

/// Where one signal belongs: a workspace, a class of task, the provider and
/// exact model that did the work, and the run it came from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SignalKey {
    /// The workspace.
    pub workspace: String,
    /// The task class.
    pub task_class: String,
    /// The provider.
    pub provider: String,
    /// The exact model.
    pub model: String,
    /// The run.
    pub run_id: String,
}

impl SignalKey {
    /// The key for `candidate`'s run `run_id` on `task`.
    pub fn new(task: &TaskKey, candidate: &CandidateId, run_id: impl Into<String>) -> Self {
        Self {
            workspace: task.workspace.clone(),
            task_class: task.task_class.clone(),
            provider: candidate.provider.clone(),
            model: candidate.model.clone(),
            run_id: run_id.into(),
        }
    }

    /// The workspace and task class.
    pub fn task(&self) -> TaskKey {
        TaskKey::new(&self.workspace, &self.task_class)
    }

    /// The provider and model.
    pub fn candidate(&self) -> CandidateId {
        CandidateId::new(&self.provider, &self.model)
    }

    pub(crate) fn is_for(&self, task: &TaskKey, candidate: &CandidateId) -> bool {
        self.workspace == task.workspace
            && self.task_class == task.task_class
            && self.provider == candidate.provider
            && self.model == candidate.model
    }
}

impl fmt::Display for SignalKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{} {}/{} run {}",
            self.workspace, self.task_class, self.provider, self.model, self.run_id
        )
    }
}

/// What an independent check of the work found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The check passed.
    Passed,
    /// The check failed.
    Failed,
    /// No check could be made (it errored, or there was nothing to check
    /// against). Kept, but never scored: missing evidence is not evidence
    /// of failure.
    Unverified,
}

/// The result of checking a run's work independently of the agent that did
/// it: tests run against a fresh checkout, an evaluator, a judge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verification {
    /// A stable id for this signal. Recording the same id again is a no-op,
    /// so replayed signals never count twice.
    pub signal_id: String,
    /// Where it belongs.
    pub key: SignalKey,
    /// What the check found.
    pub outcome: Outcome,
    /// How it was checked (`tests`, `eval:<provider>`, `judge`, …).
    pub method: String,
    /// Detail worth keeping (failing test names, an error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Seconds since the Unix epoch when it was recorded.
    pub recorded_at: u64,
}

impl Verification {
    /// A verification signal.
    pub fn new(
        signal_id: impl Into<String>,
        key: SignalKey,
        outcome: Outcome,
        method: impl Into<String>,
    ) -> Self {
        Self {
            signal_id: signal_id.into(),
            key,
            outcome,
            method: method.into(),
            detail: None,
            recorded_at: now(),
        }
    }

    /// Attach detail.
    pub fn detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

/// A person's explicit judgement of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rating {
    /// A stable id for this signal; see [`Verification::signal_id`].
    pub signal_id: String,
    /// Where it belongs.
    pub key: SignalKey,
    /// From 0.0 (bad) to 1.0 (good).
    pub value: f64,
    /// Produced by a simulation or test rather than a person. Simulated
    /// ratings are kept apart and only count in a
    /// [simulated view](crate::View::WithSimulated).
    #[serde(default)]
    pub simulated: bool,
    /// The rater's note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Seconds since the Unix epoch when it was recorded.
    pub recorded_at: u64,
}

impl Rating {
    /// A rating of `value`, clamped to `0.0..=1.0`.
    pub fn new(signal_id: impl Into<String>, key: SignalKey, value: f64) -> Self {
        Self {
            signal_id: signal_id.into(),
            key,
            value: if value.is_nan() {
                0.5
            } else {
                value.clamp(0.0, 1.0)
            },
            simulated: false,
            note: None,
            recorded_at: now(),
        }
    }

    /// A thumbs up.
    pub fn up(signal_id: impl Into<String>, key: SignalKey) -> Self {
        Self::new(signal_id, key, 1.0)
    }

    /// A thumbs down.
    pub fn down(signal_id: impl Into<String>, key: SignalKey) -> Self {
        Self::new(signal_id, key, 0.0)
    }

    /// `stars` out of five.
    pub fn stars(signal_id: impl Into<String>, key: SignalKey, stars: u8) -> Self {
        Self::new(signal_id, key, f64::from(stars.clamp(1, 5) - 1) / 4.0)
    }

    /// Mark the rating as simulated.
    pub fn simulated(mut self) -> Self {
        self.simulated = true;
        self
    }

    /// Attach a note.
    pub fn note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
