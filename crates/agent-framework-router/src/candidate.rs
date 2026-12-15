//! What the router chooses between, and the task it chooses for.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

/// How a candidate is paid for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Billing {
    /// A subscription the user is already signed in to, such as a coding
    /// agent's own sign-in.
    Subscription,
    /// Metered API usage, billed per request or per token.
    PaidApi,
    /// A model running on the host's own hardware.
    Local,
}

impl fmt::Display for Billing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Subscription => "subscription",
            Self::PaidApi => "paid API",
            Self::Local => "local",
        })
    }
}

/// Whether a candidate can take work right now, as the host found it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Availability {
    /// Installed, signed in and offering the model.
    Available,
    /// Not usable now, and why (not installed, signed out, model not
    /// offered).
    Unavailable {
        /// The host's reason.
        reason: String,
    },
}

/// A provider and one exact model it offers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CandidateId {
    /// The provider, such as `codex` or `claude-code`.
    pub provider: String,
    /// The exact model id the provider reports.
    pub model: String,
}

impl CandidateId {
    /// A provider and model.
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }
}

impl fmt::Display for CandidateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.provider, self.model)
    }
}

/// One provider-and-model pair the router may choose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Which provider and model.
    pub id: CandidateId,
    /// How it is paid for.
    pub billing: Billing,
    /// What it can do (`edit`, `shell`, `images`, …): the host's vocabulary.
    #[serde(default)]
    pub capabilities: BTreeSet<String>,
    /// Whether it can take work now.
    pub availability: Availability,
}

impl Candidate {
    /// An available candidate with no declared capabilities.
    pub fn new(provider: impl Into<String>, model: impl Into<String>, billing: Billing) -> Self {
        Self {
            id: CandidateId::new(provider, model),
            billing,
            capabilities: BTreeSet::new(),
            availability: Availability::Available,
        }
    }

    /// Declare a capability.
    pub fn capability(mut self, capability: impl Into<String>) -> Self {
        self.capabilities.insert(capability.into());
        self
    }

    /// Declare several capabilities.
    pub fn capabilities<I, S>(mut self, capabilities: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.capabilities
            .extend(capabilities.into_iter().map(Into::into));
        self
    }

    /// Mark the candidate unavailable.
    pub fn unavailable(mut self, reason: impl Into<String>) -> Self {
        self.availability = Availability::Unavailable {
            reason: reason.into(),
        };
        self
    }

    /// Whether the candidate can take work now.
    pub fn is_available(&self) -> bool {
        matches!(self.availability, Availability::Available)
    }
}

/// The scope learned scores are kept under: a workspace and a class of task
/// within it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TaskKey {
    /// The workspace (repository, project) the work is in.
    pub workspace: String,
    /// The kind of work, in the host's vocabulary (`scheduler-repair`,
    /// `ledger-repair`, …).
    pub task_class: String,
}

impl TaskKey {
    /// A workspace and task class.
    pub fn new(workspace: impl Into<String>, task_class: impl Into<String>) -> Self {
        Self {
            workspace: workspace.into(),
            task_class: task_class.into(),
        }
    }
}

impl fmt::Display for TaskKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.workspace, self.task_class)
    }
}

/// One piece of work to route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    /// Where scores for this work are kept.
    pub key: TaskKey,
    /// The run this routing belongs to. Exploration is derived from it, so
    /// routing the same run again (after a restart, say) chooses the same
    /// way.
    pub run_id: String,
    /// Capabilities a candidate must declare.
    #[serde(default)]
    pub requires: BTreeSet<String>,
}

impl Task {
    /// A task in `workspace` of class `task_class`, for run `run_id`.
    pub fn new(
        workspace: impl Into<String>,
        task_class: impl Into<String>,
        run_id: impl Into<String>,
    ) -> Self {
        Self {
            key: TaskKey::new(workspace, task_class),
            run_id: run_id.into(),
            requires: BTreeSet::new(),
        }
    }

    /// Require a capability.
    pub fn requires(mut self, capability: impl Into<String>) -> Self {
        self.requires.insert(capability.into());
        self
    }
}
