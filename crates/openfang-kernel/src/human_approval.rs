//! Applying signed human decisions to pending approvals.
//!
//! See `openfang_types::human_approval` for the trust model. This module adds
//! what needs kernel state: nonce reuse, the binding to a pending request, and
//! the resolution itself.

use crate::approval::ApprovalManager;
use crate::runtime_admission::RuntimeAdmissionService;
use chrono::{DateTime, Utc};
use openfang_types::approval::ApprovalDecision;
use openfang_types::human_approval::{
    verify_signed_decision, DecisionOutcome, DecisionPath, HumanApprovalConfig,
    HumanApprovalError, SignedHumanDecision,
};
use std::collections::HashMap;
use std::sync::Mutex;

/// Why a signed decision did not resolve anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecideError {
    /// Signature, key, shape or time window rejected (HTTP 403).
    Refused(&'static str),
    /// Valid decision, but nothing matching is pending (HTTP 409).
    Conflict(&'static str),
    /// The approval system is unavailable (HTTP 503).
    Unavailable(String),
}

impl DecideError {
    pub fn code(&self) -> &str {
        match self {
            Self::Refused(code) | Self::Conflict(code) => code,
            Self::Unavailable(_) => "freigabe_nicht_verfuegbar",
        }
    }
}

/// A successfully applied decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decided {
    pub path: DecisionPath,
    pub approval_ref: String,
    pub approved: bool,
    pub decided_by: String,
}

/// Verifies signed decisions against the boot-time `[human_approval]` config.
pub struct HumanApprovalGate {
    config: HumanApprovalConfig,
    seen_nonces: Mutex<HashMap<String, DateTime<Utc>>>,
}

impl HumanApprovalGate {
    pub fn new(config: HumanApprovalConfig) -> Self {
        Self {
            config,
            seen_nonces: Mutex::new(HashMap::new()),
        }
    }

    pub fn config(&self) -> &HumanApprovalConfig {
        &self.config
    }

    /// With `required`, approving needs a signed decision; denying does not.
    pub fn approve_requires_signature(&self) -> bool {
        self.config.required
    }

    /// Remember a nonce until its decision expires. `false` if already seen.
    fn claim_nonce(&self, nonce: &str, valid_until: DateTime<Utc>, now: DateTime<Utc>) -> bool {
        let mut seen = self.seen_nonces.lock().unwrap_or_else(|e| e.into_inner());
        let skew = chrono::Duration::seconds(self.config.clock_skew_secs as i64);
        seen.retain(|_, until| *until + skew >= now);
        if seen.contains_key(nonce) {
            return false;
        }
        seen.insert(nonce.to_string(), valid_until);
        true
    }

    /// Verify a signed decision and resolve the pending request it binds.
    pub fn apply(
        &self,
        signed: &SignedHumanDecision,
        approvals: &ApprovalManager,
        runtime: &RuntimeAdmissionService,
        now: DateTime<Utc>,
    ) -> Result<Decided, DecideError> {
        let decision = verify_signed_decision(&self.config, signed, now).map_err(|e| match e {
            HumanApprovalError::NotEnabled => DecideError::Refused("menschen_freigabe_aus"),
            other => DecideError::Refused(other.code()),
        })?;
        if !self.claim_nonce(&decision.nonce, decision.gueltig_bis, now) {
            return Err(DecideError::Refused("entscheidung_schon_verwendet"));
        }
        let approved = decision.ergebnis == DecisionOutcome::Zustimmen;
        let decided_by = decision.decided_by(&signed.schluessel_id);

        match decision.weg {
            DecisionPath::Werkzeug => {
                let id = uuid::Uuid::parse_str(decision.approval_ref.trim())
                    .map_err(|_| DecideError::Conflict("freigabe_nicht_wartend"))?;
                let pending = approvals
                    .list_pending()
                    .into_iter()
                    .find(|r| r.id == id)
                    .ok_or(DecideError::Conflict("freigabe_nicht_wartend"))?;
                if !decision.matches_tool_request(
                    &pending.agent_id,
                    &pending.tool_name,
                    &pending.action_summary,
                ) {
                    return Err(DecideError::Conflict("bindung_passt_nicht"));
                }
                let outcome = if approved {
                    ApprovalDecision::Approved
                } else {
                    ApprovalDecision::Denied
                };
                approvals
                    .resolve(id, outcome, Some(decided_by.clone()))
                    .map_err(|_| DecideError::Conflict("freigabe_nicht_wartend"))?;
            }
            DecisionPath::Plan => {
                let pending = runtime
                    .list_pending_plan_approvals()
                    .map_err(DecideError::Unavailable)?
                    .into_iter()
                    .find(|p| p.approval_ref == decision.approval_ref)
                    .ok_or(DecideError::Conflict("freigabe_nicht_wartend"))?;
                if !decision.matches_plan_request(
                    &pending.plan_id,
                    pending.plan_revision,
                    &pending.agent_id,
                    &pending.space_id,
                    pending.max_plan_cost_microusd,
                ) {
                    return Err(DecideError::Conflict("bindung_passt_nicht"));
                }
                runtime
                    .resolve(&decision.approval_ref, approved)
                    .map_err(|_| DecideError::Conflict("freigabe_nicht_wartend"))?;
            }
        }
        Ok(Decided {
            path: decision.weg,
            approval_ref: decision.approval_ref,
            approved,
            decided_by,
        })
    }
}
