//! Signals from the framework's own evaluation and harness types.

/// Verification signals from [`EvalResults`](agent_framework_core::evaluation::EvalResults).
#[cfg(feature = "experimental-evals")]
#[cfg_attr(docsrs, doc(cfg(feature = "experimental-evals")))]
pub mod evals {
    use agent_framework_core::evaluation::{EvalItemResult, EvalResults};

    use crate::signal::{Outcome, SignalKey, Verification};

    /// One verification per item of `results`, keyed by what `key` returns
    /// for it (items it returns `None` for are skipped).
    ///
    /// A passing item is [`Passed`](Outcome::Passed) and a failing one
    /// [`Failed`](Outcome::Failed). An item that errored is
    /// [`Unverified`](Outcome::Unverified): the evaluator could not judge
    /// it, which says nothing about the work. Signal ids are derived from
    /// the provider, evaluation, run and item ids, so recording the same
    /// results twice counts them once. Per-agent `sub_results` of a workflow
    /// evaluation are not included; pass each one in if wanted.
    pub fn verifications(
        results: &EvalResults,
        mut key: impl FnMut(&EvalItemResult) -> Option<SignalKey>,
    ) -> Vec<Verification> {
        results
            .items
            .iter()
            .filter_map(|item| {
                let key = key(item)?;
                let outcome = if item.is_passed() {
                    Outcome::Passed
                } else if item.is_failed() {
                    Outcome::Failed
                } else {
                    Outcome::Unverified
                };
                let id = format!(
                    "eval:{}:{}:{}:{}",
                    results.provider, results.eval_id, results.run_id, item.item_id
                );
                let mut verification =
                    Verification::new(id, key, outcome, format!("eval:{}", results.provider));
                let failing: Vec<&str> = item
                    .scores
                    .iter()
                    .filter(|s| s.passed == Some(false))
                    .map(|s| s.name.as_str())
                    .collect();
                if let Some(message) = &item.error_message {
                    verification = verification.detail(message.clone());
                } else if !failing.is_empty() {
                    verification = verification.detail(format!("failed: {}", failing.join(", ")));
                }
                Some(verification)
            })
            .collect()
    }
}

/// A verification signal from a harness judge's
/// [`JudgeVerdict`](agent_framework_core::harness::JudgeVerdict).
#[cfg(feature = "experimental-harness")]
#[cfg_attr(docsrs, doc(cfg(feature = "experimental-harness")))]
pub mod harness {
    use agent_framework_core::harness::JudgeVerdict;

    use crate::signal::{Outcome, SignalKey, Verification};

    /// The verdict as a verification with method `judge`. A judge is a
    /// model reading the transcript, not a test of the work: hosts that
    /// can run real checks should prefer those.
    pub fn verification(
        signal_id: impl Into<String>,
        key: SignalKey,
        verdict: &JudgeVerdict,
    ) -> Verification {
        let outcome = if verdict.answered {
            Outcome::Passed
        } else {
            Outcome::Failed
        };
        let verification = Verification::new(signal_id, key, outcome, "judge");
        if verdict.reasoning.is_empty() {
            verification
        } else {
            verification.detail(verdict.reasoning.clone())
        }
    }
}
