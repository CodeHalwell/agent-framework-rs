//! Model-specific prompt guidance: versioned, inspectable and reversible.
//!
//! Guidance is text a host adds to its prompt when a particular model does
//! the work ("run the tests before claiming success", "prefer small
//! patches"). Each change is a new version with its reason; nothing is
//! active until the host activates it; and every activation can be undone.

use serde::{Deserialize, Serialize};

use crate::signal::now;

/// What a piece of guidance applies to: a provider's exact model, either
/// for every task or for one task class.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GuidanceTarget {
    /// The provider.
    pub provider: String,
    /// The exact model.
    pub model: String,
    /// One task class, or `None` for all of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_class: Option<String>,
}

impl GuidanceTarget {
    /// Guidance for `provider`'s `model` on every task.
    pub fn model(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            task_class: None,
        }
    }

    /// Narrow to one task class.
    pub fn for_task_class(mut self, task_class: impl Into<String>) -> Self {
        self.task_class = Some(task_class.into());
        self
    }
}

/// One version of the guidance text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidanceVersion {
    /// Its number, from 1.
    pub version: u32,
    /// The text.
    pub text: String,
    /// Why it was written (the evidence or request behind it).
    pub reason: String,
    /// Seconds since the Unix epoch when it was proposed.
    pub created_at: u64,
}

/// A change to which version is active.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "change", rename_all = "snake_case")]
pub enum GuidanceChange {
    /// A version became active.
    Activated {
        /// The version.
        version: u32,
        /// When.
        at: u64,
    },
    /// The active version was withdrawn and the one before restored (or
    /// none).
    Reverted {
        /// The version withdrawn.
        from: u32,
        /// The version restored, if any.
        to: Option<u32>,
        /// When.
        at: u64,
    },
    /// Guidance was switched off.
    Disabled {
        /// When.
        at: u64,
    },
}

/// Every version of one target's guidance and how it has changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidanceEntry {
    /// What it applies to.
    pub target: GuidanceTarget,
    /// Every version proposed, oldest first.
    pub versions: Vec<GuidanceVersion>,
    /// The active version, if any.
    pub active: Option<u32>,
    /// The changes to `active`, oldest first.
    pub changes: Vec<GuidanceChange>,
    /// The versions that were active before the current one, most recent
    /// last, for [`revert`](crate::LearningStore::revert_guidance). Empty
    /// whenever guidance is off, so reverting an activation made from off
    /// goes back to off.
    #[serde(default)]
    pub(crate) previous: Vec<u32>,
}

impl GuidanceEntry {
    pub(crate) fn new(target: GuidanceTarget) -> Self {
        Self {
            target,
            versions: Vec::new(),
            active: None,
            changes: Vec::new(),
            previous: Vec::new(),
        }
    }

    /// The active version's text.
    pub fn active_version(&self) -> Option<&GuidanceVersion> {
        let active = self.active?;
        self.versions.iter().find(|v| v.version == active)
    }

    pub(crate) fn propose(&mut self, text: String, reason: String) -> u32 {
        let version = self.versions.len() as u32 + 1;
        self.versions.push(GuidanceVersion {
            version,
            text,
            reason,
            created_at: now(),
        });
        version
    }

    pub(crate) fn activate(&mut self, version: u32) -> bool {
        if !self.versions.iter().any(|v| v.version == version) {
            return false;
        }
        if self.active == Some(version) {
            return true;
        }
        if let Some(current) = self.active {
            self.previous.push(current);
        }
        self.active = Some(version);
        self.changes
            .push(GuidanceChange::Activated { version, at: now() });
        true
    }

    pub(crate) fn revert(&mut self) -> Option<Option<u32>> {
        let from = self.active?;
        let to = self.previous.pop();
        self.active = to;
        self.changes.push(GuidanceChange::Reverted {
            from,
            to,
            at: now(),
        });
        Some(to)
    }

    pub(crate) fn disable(&mut self) {
        if self.active.take().is_some() {
            // What was active before is withdrawn too: no later revert
            // should bring it back.
            self.previous.clear();
            self.changes.push(GuidanceChange::Disabled { at: now() });
        }
    }
}

/// The guidance to use for a model on a task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveGuidance {
    /// Where it came from.
    pub target: GuidanceTarget,
    /// The version.
    pub version: u32,
    /// The text.
    pub text: String,
}
