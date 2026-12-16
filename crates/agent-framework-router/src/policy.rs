//! What the host allows the router to choose.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::candidate::{Billing, CandidateId};

/// An explicit choice of provider, and optionally of its model, that
/// overrides ranking. A pin that cannot be honoured is an error, never a
/// quiet substitution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pin {
    /// The provider.
    pub provider: String,
    /// The exact model, or `None` for the provider's best-ranked model.
    pub model: Option<String>,
}

impl Pin {
    /// Whether `id` is what the pin names.
    pub fn matches(&self, id: &CandidateId) -> bool {
        self.provider == id.provider && self.model.as_ref().is_none_or(|m| *m == id.model)
    }
}

impl fmt::Display for Pin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.model {
            Some(model) => write!(f, "{}/{}", self.provider, model),
            None => write!(f, "{}/*", self.provider),
        }
    }
}

/// Bounded exploration: now and then, try a candidate that has little
/// evidence instead of the best-ranked one.
///
/// The decision is a pure function of the run id and task, so a run routed
/// again after a restart makes the same choice. Exploration only ever picks
/// among candidates the policy already allows, and never overrides a pin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Exploration {
    /// The share of runs that explore, from 0.0 (never) to 1.0.
    pub rate: f64,
    /// Only the candidates ranked within this many places of the top are
    /// considered (the best-ranked included, so 3 means ranks 2 and 3).
    pub within_top: usize,
    /// Only candidates with fewer signals than this are worth exploring.
    pub below_evidence: u32,
}

impl Default for Exploration {
    /// Off.
    fn default() -> Self {
        Self {
            rate: 0.0,
            within_top: 3,
            below_evidence: 3,
        }
    }
}

/// The host's rules for routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    /// How candidates may be paid for. A candidate billed any other way is
    /// excluded, whatever else is or is not available.
    pub billing: BTreeSet<Billing>,
    /// When set, only these providers.
    pub allow_providers: Option<BTreeSet<String>>,
    /// Never these providers.
    pub deny_providers: BTreeSet<String>,
    /// An explicit choice that overrides ranking.
    pub pin: Option<Pin>,
    /// Bounded exploration (off by default).
    pub exploration: Exploration,
    /// The value an unscored candidate ranks at.
    pub prior: f64,
}

impl Policy {
    /// Any billing, no pin, no exploration.
    pub fn any() -> Self {
        Self {
            billing: [Billing::Subscription, Billing::PaidApi, Billing::Local].into(),
            allow_providers: None,
            deny_providers: BTreeSet::new(),
            pin: None,
            exploration: Exploration::default(),
            prior: 0.5,
        }
    }

    /// Subscriptions only. With nothing on a subscription available, routing
    /// fails: it never falls back to a paid API or a local model.
    pub fn subscription_only() -> Self {
        Self {
            billing: [Billing::Subscription].into(),
            ..Self::any()
        }
    }

    /// Whether this policy allows only subscriptions.
    pub fn is_subscription_only(&self) -> bool {
        self.billing.len() == 1 && self.billing.contains(&Billing::Subscription)
    }

    /// Allow candidates billed this way too.
    pub fn allow_billing(mut self, billing: Billing) -> Self {
        self.billing.insert(billing);
        self
    }

    /// Allow only these providers.
    pub fn only_providers<I, S>(mut self, providers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allow_providers = Some(providers.into_iter().map(Into::into).collect());
        self
    }

    /// Never choose this provider.
    pub fn deny_provider(mut self, provider: impl Into<String>) -> Self {
        self.deny_providers.insert(provider.into());
        self
    }

    /// Pin a provider, and optionally its exact model.
    pub fn pin(mut self, provider: impl Into<String>, model: Option<&str>) -> Self {
        self.pin = Some(Pin {
            provider: provider.into(),
            model: model.map(str::to_string),
        });
        self
    }

    /// Explore at `rate`, among candidates ranked within `within_top` of the
    /// top that have fewer than `below_evidence` signals.
    pub fn explore(mut self, rate: f64, within_top: usize, below_evidence: u32) -> Self {
        self.exploration = Exploration {
            rate: if rate.is_nan() {
                0.0
            } else {
                rate.clamp(0.0, 1.0)
            },
            within_top,
            below_evidence,
        };
        self
    }

    /// Rank unscored candidates at `prior` (clamped to `0.0..=1.0`).
    pub fn prior(mut self, prior: f64) -> Self {
        self.prior = if prior.is_nan() {
            0.5
        } else {
            prior.clamp(0.0, 1.0)
        };
        self
    }
}
