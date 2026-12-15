//! Choosing a candidate, and the record that explains the choice.

use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::candidate::{Billing, Candidate, CandidateId, Task, TaskKey};
use crate::policy::{Pin, Policy};
use crate::score::{Score, ScoreSource};

/// Why a candidate was left out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExclusionReason {
    /// The host found it unusable.
    Unavailable {
        /// The host's reason.
        reason: String,
    },
    /// The policy does not allow its billing.
    Billing {
        /// How it is billed.
        billing: Billing,
    },
    /// The policy allows only other providers.
    ProviderNotAllowed,
    /// The policy denies its provider.
    ProviderDenied,
    /// It lacks capabilities the task requires.
    MissingCapabilities {
        /// What it lacks.
        missing: Vec<String>,
    },
    /// This run already tried it.
    AlreadyTried {
        /// What happened.
        detail: String,
    },
}

impl fmt::Display for ExclusionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { reason } => write!(f, "unavailable: {reason}"),
            Self::Billing { billing } => write!(f, "{billing} billing is not allowed"),
            Self::ProviderNotAllowed => f.write_str("provider is not on the allowed list"),
            Self::ProviderDenied => f.write_str("provider is denied"),
            Self::MissingCapabilities { missing } => {
                write!(f, "missing capabilities: {}", missing.join(", "))
            }
            Self::AlreadyTried { detail } => write!(f, "already tried in this run: {detail}"),
        }
    }
}

/// A candidate left out, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exclusion {
    /// The candidate.
    pub candidate: CandidateId,
    /// Why.
    pub reason: ExclusionReason,
}

/// An eligible candidate, as ranked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedCandidate {
    /// The candidate.
    pub candidate: CandidateId,
    /// How it is billed.
    pub billing: Billing,
    /// Its score, or `None` when there is no evidence.
    pub score: Option<Score>,
    /// The value it ranked at: its score, or the policy's prior.
    pub effective: f64,
}

/// How the chosen candidate was chosen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectionReason {
    /// The policy pinned it.
    Pinned {
        /// The pin.
        pin: Pin,
    },
    /// It ranked first.
    Ranked,
    /// Exploration chose it over the best-ranked candidate.
    Explored {
        /// The run's draw, from 0.0 to 1.0.
        draw: f64,
        /// The policy's exploration rate.
        rate: f64,
        /// The candidate ranking ensured would otherwise have chosen.
        instead_of: CandidateId,
    },
}

/// The outcome of routing: what was chosen, what was considered, what was
/// left out and why. Serializable, so the host can keep it with the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    /// A fresh id for this selection.
    pub id: String,
    /// The task routed.
    pub task: TaskKey,
    /// The run it was routed for.
    pub run_id: String,
    /// The chosen candidate.
    pub chosen: CandidateId,
    /// How the chosen candidate is billed.
    pub billing: Billing,
    /// How it was chosen.
    pub reason: SelectionReason,
    /// The eligible candidates, best first.
    pub ranked: Vec<RankedCandidate>,
    /// The candidates left out, in declared order.
    pub excluded: Vec<Exclusion>,
    /// The policy in force.
    pub policy: Policy,
}

impl Selection {
    /// A plain-text account of the choice, for logs and reviews.
    pub fn explain(&self) -> String {
        let mut out = String::new();
        let how = match &self.reason {
            SelectionReason::Pinned { pin } => format!("pinned ({pin})"),
            SelectionReason::Ranked => "ranked first".to_string(),
            SelectionReason::Explored {
                draw,
                rate,
                instead_of,
            } => format!("explored (draw {draw:.3} < rate {rate:.3}) instead of {instead_of}"),
        };
        let _ = writeln!(
            out,
            "{} for {} (run {}): {} [{}]",
            self.chosen, self.task, self.run_id, how, self.billing
        );
        for (rank, entry) in self.ranked.iter().enumerate() {
            let score = match &entry.score {
                Some(score) => format!(
                    "{:.3} from {} signal(s): {}",
                    score.value, score.evidence, score.explanation
                ),
                None => format!("unscored, ranked at prior {:.3}", entry.effective),
            };
            let _ = writeln!(
                out,
                "  {}. {} [{}] {}",
                rank + 1,
                entry.candidate,
                entry.billing,
                score
            );
        }
        for exclusion in &self.excluded {
            let _ = writeln!(
                out,
                "  excluded {}: {}",
                exclusion.candidate, exclusion.reason
            );
        }
        out
    }
}

/// Why routing chose nothing.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RouteError {
    /// Every candidate was left out. Under a subscription-only policy this is
    /// the answer when no subscription is available: there is no fallback.
    #[error("no eligible candidate for {task}: {}", describe(.excluded))]
    NoEligibleCandidate {
        /// The task.
        task: TaskKey,
        /// Every candidate, and why it was left out.
        excluded: Vec<Exclusion>,
    },
    /// The pinned candidate exists but was left out.
    #[error("pinned {pin} cannot be used: {}", describe(.excluded))]
    PinRejected {
        /// The pin.
        pin: Pin,
        /// The candidates it named, and why each was left out.
        excluded: Vec<Exclusion>,
    },
    /// No candidate matches the pin.
    #[error("no candidate matches pinned {pin}")]
    PinNotFound {
        /// The pin.
        pin: Pin,
    },
}

fn describe(excluded: &[Exclusion]) -> String {
    if excluded.is_empty() {
        return "no candidates were offered".into();
    }
    excluded
        .iter()
        .map(|e| format!("{} ({})", e.candidate, e.reason))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Chooses a candidate for each task under a [`Policy`].
///
/// Candidates are filtered by availability, billing, provider rules and
/// capabilities; a pin then decides outright, or the survivors are ranked by
/// a [`ScoreSource`] (ties keep declared order, so declared order is the
/// host's preference). Bounded [exploration](crate::Exploration) may pick a
/// little-tried candidate instead of the first.
#[derive(Debug, Clone)]
pub struct Router {
    candidates: Vec<Candidate>,
    policy: Policy,
}

impl Router {
    /// A router over `candidates`, in order of preference.
    pub fn new(candidates: Vec<Candidate>, policy: Policy) -> Self {
        Self { candidates, policy }
    }

    /// The candidates, in declared order.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// The policy.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Choose a candidate for `task`.
    pub fn route(&self, task: &Task, scores: &dyn ScoreSource) -> Result<Selection, RouteError> {
        self.route_excluding(task, scores, &[])
    }

    /// Choose a candidate for `task`, leaving out ones this run already
    /// tried (each with what happened), as when retrying after a failure.
    pub fn route_excluding(
        &self,
        task: &Task,
        scores: &dyn ScoreSource,
        tried: &[(CandidateId, String)],
    ) -> Result<Selection, RouteError> {
        let policy = &self.policy;
        let mut eligible: Vec<&Candidate> = Vec::new();
        let mut excluded: Vec<Exclusion> = Vec::new();
        for candidate in &self.candidates {
            match self.exclusion(candidate, task, tried) {
                Some(reason) => excluded.push(Exclusion {
                    candidate: candidate.id.clone(),
                    reason,
                }),
                None => eligible.push(candidate),
            }
        }

        let ranked = self.rank(&task.key, &eligible, scores);

        if let Some(pin) = &policy.pin {
            let Some(chosen) = ranked.iter().find(|r| pin.matches(&r.candidate)) else {
                let rejected: Vec<Exclusion> = excluded
                    .iter()
                    .filter(|e| pin.matches(&e.candidate))
                    .cloned()
                    .collect();
                return Err(if rejected.is_empty() {
                    RouteError::PinNotFound { pin: pin.clone() }
                } else {
                    RouteError::PinRejected {
                        pin: pin.clone(),
                        excluded: rejected,
                    }
                });
            };
            return Ok(self.selection(
                task,
                chosen.clone(),
                SelectionReason::Pinned { pin: pin.clone() },
                ranked,
                excluded,
            ));
        }

        let Some(first) = ranked.first().cloned() else {
            return Err(RouteError::NoEligibleCandidate {
                task: task.key.clone(),
                excluded,
            });
        };
        let (chosen, reason) = match self.explore(task, &ranked) {
            Some((pick, draw)) => (
                pick.clone(),
                SelectionReason::Explored {
                    draw,
                    rate: policy.exploration.rate,
                    instead_of: first.candidate.clone(),
                },
            ),
            None => (first, SelectionReason::Ranked),
        };
        Ok(self.selection(task, chosen, reason, ranked, excluded))
    }

    fn exclusion(
        &self,
        candidate: &Candidate,
        task: &Task,
        tried: &[(CandidateId, String)],
    ) -> Option<ExclusionReason> {
        let policy = &self.policy;
        if let Some((_, detail)) = tried.iter().find(|(id, _)| *id == candidate.id) {
            return Some(ExclusionReason::AlreadyTried {
                detail: detail.clone(),
            });
        }
        if let crate::Availability::Unavailable { reason } = &candidate.availability {
            return Some(ExclusionReason::Unavailable {
                reason: reason.clone(),
            });
        }
        if !policy.billing.contains(&candidate.billing) {
            return Some(ExclusionReason::Billing {
                billing: candidate.billing,
            });
        }
        if policy
            .allow_providers
            .as_ref()
            .is_some_and(|allowed| !allowed.contains(&candidate.id.provider))
        {
            return Some(ExclusionReason::ProviderNotAllowed);
        }
        if policy.deny_providers.contains(&candidate.id.provider) {
            return Some(ExclusionReason::ProviderDenied);
        }
        let missing: Vec<String> = task
            .requires
            .difference(&candidate.capabilities)
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Some(ExclusionReason::MissingCapabilities { missing });
        }
        None
    }

    fn rank(
        &self,
        task: &TaskKey,
        eligible: &[&Candidate],
        scores: &dyn ScoreSource,
    ) -> Vec<RankedCandidate> {
        let mut ranked: Vec<RankedCandidate> = eligible
            .iter()
            .map(|candidate| {
                let score = scores.score(task, &candidate.id);
                let effective = score.as_ref().map_or(self.policy.prior, |s| s.value);
                RankedCandidate {
                    candidate: candidate.id.clone(),
                    billing: candidate.billing,
                    score,
                    effective,
                }
            })
            .collect();
        // Stable: equal values keep declared order.
        ranked.sort_by(|a, b| b.effective.total_cmp(&a.effective));
        ranked
    }

    fn explore<'a>(
        &self,
        task: &Task,
        ranked: &'a [RankedCandidate],
    ) -> Option<(&'a RankedCandidate, f64)> {
        let exploration = &self.policy.exploration;
        if exploration.rate <= 0.0 || ranked.len() < 2 {
            return None;
        }
        let seed = format!(
            "{}\u{1f}{}\u{1f}{}",
            task.run_id, task.key.workspace, task.key.task_class
        );
        let draw = unit(&seed, 0);
        if draw >= exploration.rate {
            return None;
        }
        let pool: Vec<&RankedCandidate> = ranked
            .iter()
            .take(exploration.within_top.max(1))
            .skip(1)
            .filter(|r| r.score.as_ref().map_or(0, |s| s.evidence) < exploration.below_evidence)
            .collect();
        if pool.is_empty() {
            return None;
        }
        let pick = (unit(&seed, 1) * pool.len() as f64) as usize;
        Some((pool[pick.min(pool.len() - 1)], draw))
    }

    fn selection(
        &self,
        task: &Task,
        chosen: RankedCandidate,
        reason: SelectionReason,
        ranked: Vec<RankedCandidate>,
        excluded: Vec<Exclusion>,
    ) -> Selection {
        Selection {
            id: uuid::Uuid::new_v4().to_string(),
            task: task.key.clone(),
            run_id: task.run_id.clone(),
            chosen: chosen.candidate,
            billing: chosen.billing,
            reason,
            ranked,
            excluded,
            policy: self.policy.clone(),
        }
    }
}

/// A number in `0.0..1.0` derived only from `seed` and `stream`.
fn unit(seed: &str, stream: u8) -> f64 {
    use sha2::{Digest, Sha256};
    let digest = Sha256::new()
        .chain_update([stream])
        .chain_update(seed.as_bytes())
        .finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    (u64::from_be_bytes(bytes) >> 11) as f64 / (1u64 << 53) as f64
}
