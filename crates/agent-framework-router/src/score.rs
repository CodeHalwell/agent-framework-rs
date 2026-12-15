//! Where the router's ranking comes from.

use serde::{Deserialize, Serialize};

use crate::candidate::{CandidateId, TaskKey};

/// What the evidence says about one candidate for one kind of task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// From 0.0 (consistently bad) to 1.0 (consistently good).
    pub value: f64,
    /// How many signals stand behind the value.
    pub evidence: u32,
    /// A short account of where the value came from, for the selection
    /// record.
    pub explanation: String,
}

impl Score {
    /// A score, clamped to `0.0..=1.0`.
    pub fn new(value: f64, evidence: u32, explanation: impl Into<String>) -> Self {
        Self {
            value: if value.is_nan() {
                0.0
            } else {
                value.clamp(0.0, 1.0)
            },
            evidence,
            explanation: explanation.into(),
        }
    }
}

/// Supplies scores for ranking. `None` means there is no evidence, which is
/// not the same as a poor score: the router ranks such a candidate at the
/// policy's prior and records it as unscored.
pub trait ScoreSource {
    /// The score of `candidate` for work under `task`, if there is evidence.
    fn score(&self, task: &TaskKey, candidate: &CandidateId) -> Option<Score>;
}

/// No evidence for anything: routing falls back to declared order.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoScores;

impl ScoreSource for NoScores {
    fn score(&self, _: &TaskKey, _: &CandidateId) -> Option<Score> {
        None
    }
}

impl<F> ScoreSource for F
where
    F: Fn(&TaskKey, &CandidateId) -> Option<Score>,
{
    fn score(&self, task: &TaskKey, candidate: &CandidateId) -> Option<Score> {
        self(task, candidate)
    }
}
