//! Speculative decoding scaffolding.
//!
//! Milestone 1 defines the contract and the acceptance rule (a draft token is
//! only accepted when it matches the target model's own sample) but does not
//! run a draft model yet. `plan()` returns an explicit `Unsupported` error so
//! callers cannot accidentally believe speculation is active.

use aether_core::{AetherError, Result};

/// Configuration for a speculative decoding session.
#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    /// Tokens proposed per step by the draft model.
    pub draft_tokens: usize,
    /// Minimum acceptance ratio observed before speculation is disabled again.
    pub min_acceptance: f32,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        SpeculativeConfig { draft_tokens: 4, min_acceptance: 0.55 }
    }
}

/// A draft proposal for the next positions.
#[derive(Clone, Debug)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    pub draft_logprobs: Vec<f32>,
}

/// Acceptance decision for one proposed token.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accept,
    Reject,
}

/// Decide whether a proposal matches the target model's chosen token.
///
/// Exactness rule: a proposal is accepted only if it equals the target token,
/// which keeps output identical to non-speculative greedy decoding.
pub fn verify(proposal: &Proposal, target_tokens: &[u32]) -> Vec<Verdict> {
    proposal
        .tokens
        .iter()
        .zip(target_tokens.iter())
        .map(|(a, b)| if a == b { Verdict::Accept } else { Verdict::Reject })
        .collect()
}

/// Speculative decoding is not enabled in this build.
pub fn plan(_cfg: &SpeculativeConfig) -> Result<()> {
    Err(AetherError::Unsupported(
        "speculative decoding is scaffolded but not implemented in milestone 1".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_accepts_only_matching_tokens() {
        let p = Proposal { tokens: vec![1, 2, 3], draft_logprobs: vec![-0.1, -0.2, -0.3] };
        let v = verify(&p, &[1, 9, 3]);
        assert_eq!(v, vec![Verdict::Accept, Verdict::Reject, Verdict::Accept]);
    }

    #[test]
    fn plan_reports_unsupported() {
        let e = plan(&SpeculativeConfig::default()).unwrap_err();
        assert!(format!("{e}").contains("not implemented"));
    }
}
