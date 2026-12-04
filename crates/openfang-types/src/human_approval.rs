//! Human approval: a decision counts only when a trusted human-facing system
//! signed it.
//!
//! The general API key proves that a caller holds the key, not that a person
//! looked at the request. Every service that may *ask* for an approval holds
//! that key too, so with `[human_approval] required = true` an approval needs a
//! decision signed by an Ed25519 key whose public half is listed in
//! `trusted_keys`. The private half lives in the system that authenticated the
//! person (login, CSRF, same origin). This process only verifies.
//!
//! The decision travels as a JSON *string*. The signature covers exactly the
//! UTF-8 bytes of that string, so both sides never have to agree on a
//! canonical JSON form. It is parsed only after the signature is valid.

use chrono::{DateTime, Utc};
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// `[human_approval]` section of the kernel config. Read once at boot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HumanApprovalConfig {
    /// When true, approving (tool approvals and plan approvals) requires a
    /// signed human decision. Denying stays possible with the API key.
    pub required: bool,
    /// Public keys whose signatures count as a human decision.
    pub trusted_keys: Vec<TrustedApprovalKey>,
    /// Longest validity window of one signed decision (`gueltig_bis - ausgestellt`).
    pub max_age_secs: u64,
    /// Tolerated clock difference between the signing system and this host.
    pub clock_skew_secs: u64,
    /// With `required`, plans whose `max_plan_cost_microusd` is at most this
    /// value are admitted without a person. Costlier plans wait.
    pub plan_cost_threshold_microusd: u64,
    /// `file_write` without a workspace sandbox asks for approval. With a
    /// workspace root, paths outside it are already refused.
    pub file_write_outside_workspace: bool,
}

impl Default for HumanApprovalConfig {
    fn default() -> Self {
        Self {
            required: false,
            trusted_keys: Vec::new(),
            max_age_secs: 600,
            clock_skew_secs: 120,
            plan_cost_threshold_microusd: 0,
            file_write_outside_workspace: false,
        }
    }
}

/// One trusted verifying key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedApprovalKey {
    /// Short identifier, carried in each signed decision.
    pub id: String,
    /// Ed25519 public key, 32 bytes as 64 hex characters.
    pub public_key: String,
}

impl HumanApprovalConfig {
    /// Boot-time validation. `auto_approve_plans` comes from
    /// `[runtime_admission]`: together with `required` it would let plans pass
    /// while the operator believes they are guarded, so it is an error.
    pub fn validate(&self, auto_approve_plans: bool) -> Result<(), String> {
        if !self.required {
            return Ok(());
        }
        if auto_approve_plans {
            return Err(
                "human_approval.required = true conflicts with runtime_admission.auto_approve_plans = true; \
                 use human_approval.plan_cost_threshold_microusd for cheap plans"
                    .to_string(),
            );
        }
        if self.trusted_keys.is_empty() {
            return Err("human_approval.required = true needs at least one trusted_keys entry".to_string());
        }
        if self.max_age_secs == 0 || self.max_age_secs > 3600 {
            return Err("human_approval.max_age_secs must be between 1 and 3600".to_string());
        }
        if self.clock_skew_secs > 600 {
            return Err("human_approval.clock_skew_secs must be at most 600".to_string());
        }
        let mut seen = std::collections::HashSet::new();
        for key in &self.trusted_keys {
            if key.id.trim().is_empty() || key.id.len() > 64 {
                return Err("human_approval.trusted_keys: id must be 1..64 characters".to_string());
            }
            if !seen.insert(key.id.as_str()) {
                return Err(format!("human_approval.trusted_keys: duplicate id '{}'", key.id));
            }
            parse_verifying_key(&key.public_key)
                .map_err(|e| format!("human_approval.trusted_keys '{}': {e}", key.id))?;
        }
        Ok(())
    }

    /// Does a plan with this cost bound wait for a person?
    pub fn plan_needs_human(&self, max_plan_cost_microusd: u64) -> bool {
        self.required && max_plan_cost_microusd > self.plan_cost_threshold_microusd
    }

    /// Does `file_write` without a workspace root ask for approval?
    pub fn file_write_needs_approval_without_workspace(&self, tool_name: &str) -> bool {
        self.file_write_outside_workspace && tool_name == "file_write"
    }
}

fn parse_verifying_key(hex_key: &str) -> Result<VerifyingKey, String> {
    let bytes = hex::decode(hex_key.trim()).map_err(|_| "public_key is not hex".to_string())?;
    let bytes: [u8; 32] = bytes
        .try_into()
        .map_err(|_| "public_key must be 32 bytes".to_string())?;
    VerifyingKey::from_bytes(&bytes).map_err(|_| "public_key is not a valid Ed25519 key".to_string())
}

/// Which approval system a decision targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionPath {
    /// Tool approval (`approval_manager`), ref is the request UUID.
    Werkzeug,
    /// Plan approval (`runtime_admission`), ref is the `approval_ref`.
    Plan,
}

/// Approve or deny.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionOutcome {
    Zustimmen,
    Ablehnen,
}

/// What exactly the person saw. Must match the pending request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionBinding {
    pub agent_id: String,
    #[serde(default)]
    pub tool_name: Option<String>,
    /// Hex SHA-256 of the request's `action_summary`.
    #[serde(default)]
    pub summary_sha256: Option<String>,
    #[serde(default)]
    pub plan_id: Option<String>,
    #[serde(default)]
    pub plan_revision: Option<u64>,
    #[serde(default)]
    pub space_id: Option<String>,
    #[serde(default)]
    pub max_plan_cost_microusd: Option<u64>,
}

/// The signed content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanDecision {
    pub v: u32,
    pub weg: DecisionPath,
    #[serde(rename = "ref")]
    pub approval_ref: String,
    pub ergebnis: DecisionOutcome,
    pub bindung: DecisionBinding,
    pub ausgestellt: DateTime<Utc>,
    pub gueltig_bis: DateTime<Utc>,
    pub nonce: String,
    /// Opaque identifier of the person in the signing system. Never a name.
    pub entscheider: String,
    /// Identifier of the entry in the signing system.
    pub sales_kennung: String,
}

/// Request body of `POST /api/approvals/decide`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedHumanDecision {
    /// The decision as a JSON string; the signature covers its UTF-8 bytes.
    pub entscheidung: String,
    pub schluessel_id: String,
    /// Ed25519 signature, 64 bytes as 128 hex characters.
    pub signatur: String,
}

/// Why a signed decision was refused. `code()` is returned to the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HumanApprovalError {
    NotEnabled,
    UnknownKey,
    BadSignature,
    Malformed(String),
    Expired,
    NotYetValid,
    WindowTooLong,
}

impl HumanApprovalError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotEnabled => "menschen_freigabe_aus",
            Self::UnknownKey => "schluessel_unbekannt",
            Self::BadSignature => "unterschrift_ungueltig",
            Self::Malformed(_) => "entscheidung_unlesbar",
            Self::Expired => "entscheidung_abgelaufen",
            Self::NotYetValid => "entscheidung_noch_nicht_gueltig",
            Self::WindowTooLong => "entscheidung_zu_lange_gueltig",
        }
    }
}

impl std::fmt::Display for HumanApprovalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(detail) => write!(f, "{}: {detail}", self.code()),
            _ => f.write_str(self.code()),
        }
    }
}

const MAX_DECISION_BYTES: usize = 8 * 1024;

/// Verify signature, shape and time window. Binding to a pending request and
/// nonce reuse are checked by the caller, which knows the pending requests.
pub fn verify_signed_decision(
    config: &HumanApprovalConfig,
    signed: &SignedHumanDecision,
    now: DateTime<Utc>,
) -> Result<HumanDecision, HumanApprovalError> {
    if config.trusted_keys.is_empty() {
        return Err(HumanApprovalError::NotEnabled);
    }
    let key = config
        .trusted_keys
        .iter()
        .find(|k| k.id == signed.schluessel_id)
        .ok_or(HumanApprovalError::UnknownKey)?;
    let verifying_key =
        parse_verifying_key(&key.public_key).map_err(|_| HumanApprovalError::UnknownKey)?;
    let sig_bytes = hex::decode(signed.signatur.trim()).map_err(|_| HumanApprovalError::BadSignature)?;
    let sig_bytes: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| HumanApprovalError::BadSignature)?;
    let signature = Signature::from_bytes(&sig_bytes);
    if signed.entscheidung.len() > MAX_DECISION_BYTES {
        return Err(HumanApprovalError::Malformed("decision too large".to_string()));
    }
    verifying_key
        .verify_strict(signed.entscheidung.as_bytes(), &signature)
        .map_err(|_| HumanApprovalError::BadSignature)?;

    let decision: HumanDecision = serde_json::from_str(&signed.entscheidung)
        .map_err(|e| HumanApprovalError::Malformed(e.to_string()))?;
    if decision.v != 1 {
        return Err(HumanApprovalError::Malformed("unsupported version".to_string()));
    }
    check_text(&decision.approval_ref, 1, 128, "ref")?;
    check_text(&decision.entscheider, 1, 128, "entscheider")?;
    check_text(&decision.sales_kennung, 1, 64, "sales_kennung")?;
    check_text(&decision.bindung.agent_id, 1, 128, "bindung.agent_id")?;
    if decision.nonce.len() < 16
        || decision.nonce.len() > 128
        || !decision
            .nonce
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(HumanApprovalError::Malformed("nonce".to_string()));
    }

    let skew = chrono::Duration::seconds(config.clock_skew_secs as i64);
    if decision.gueltig_bis < decision.ausgestellt {
        return Err(HumanApprovalError::Malformed("gueltig_bis before ausgestellt".to_string()));
    }
    if decision.gueltig_bis - decision.ausgestellt
        > chrono::Duration::seconds(config.max_age_secs as i64)
    {
        return Err(HumanApprovalError::WindowTooLong);
    }
    if decision.ausgestellt > now + skew {
        return Err(HumanApprovalError::NotYetValid);
    }
    if now > decision.gueltig_bis + skew {
        return Err(HumanApprovalError::Expired);
    }
    Ok(decision)
}

fn check_text(value: &str, min: usize, max: usize, field: &str) -> Result<(), HumanApprovalError> {
    let len = value.chars().count();
    if len < min || len > max || value.chars().any(char::is_control) {
        return Err(HumanApprovalError::Malformed(field.to_string()));
    }
    Ok(())
}

/// Hex SHA-256 of an approval's `action_summary`, as carried in the binding.
pub fn summary_sha256(action_summary: &str) -> String {
    hex::encode(Sha256::digest(action_summary.as_bytes()))
}

impl HumanDecision {
    /// Does this decision bind exactly the given pending tool approval?
    pub fn matches_tool_request(&self, agent_id: &str, tool_name: &str, action_summary: &str) -> bool {
        self.weg == DecisionPath::Werkzeug
            && self.bindung.agent_id == agent_id
            && self.bindung.tool_name.as_deref() == Some(tool_name)
            && self.bindung.summary_sha256.as_deref() == Some(summary_sha256(action_summary).as_str())
            && self.bindung.plan_id.is_none()
    }

    /// Does this decision bind exactly the given pending plan approval?
    pub fn matches_plan_request(
        &self,
        plan_id: &str,
        plan_revision: u64,
        agent_id: &str,
        space_id: &str,
        max_plan_cost_microusd: u64,
    ) -> bool {
        self.weg == DecisionPath::Plan
            && self.bindung.agent_id == agent_id
            && self.bindung.plan_id.as_deref() == Some(plan_id)
            && self.bindung.plan_revision == Some(plan_revision)
            && self.bindung.space_id.as_deref() == Some(space_id)
            && self.bindung.max_plan_cost_microusd == Some(max_plan_cost_microusd)
            && self.bindung.tool_name.is_none()
    }

    /// Audit value for "decided by": key id and opaque person id, no names.
    pub fn decided_by(&self, key_id: &str) -> String {
        format!("mensch:{key_id}:{}", self.entscheider)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};

    fn signing_key() -> SigningKey {
        SigningKey::from_bytes(&[7u8; 32])
    }

    fn config() -> HumanApprovalConfig {
        HumanApprovalConfig {
            required: true,
            trusted_keys: vec![TrustedApprovalKey {
                id: "sales-1".to_string(),
                public_key: hex::encode(signing_key().verifying_key().to_bytes()),
            }],
            ..Default::default()
        }
    }

    fn now() -> DateTime<Utc> {
        "2026-12-04T12:00:00Z".parse().unwrap()
    }

    fn decision_json(extra: &str) -> String {
        format!(
            concat!(
                r#"{{"ausgestellt":"2026-12-04T11:59:00Z","bindung":{{"agent_id":"a1","summary_sha256":"{}","tool_name":"shell_exec"}},"#,
                r#""entscheider":"u-42","ergebnis":"zustimmen","gueltig_bis":"2026-12-04T12:05:00Z","#,
                r#""nonce":"0123456789abcdef0123","ref":"r-1","sales_kennung":"fg-abcdefghij","v":1,"weg":"werkzeug"{}}}"#
            ),
            summary_sha256("shell_exec: {\"cmd\":\"ls\"}"),
            extra
        )
    }

    fn sign(text: &str) -> SignedHumanDecision {
        SignedHumanDecision {
            entscheidung: text.to_string(),
            schluessel_id: "sales-1".to_string(),
            signatur: hex::encode(signing_key().sign(text.as_bytes()).to_bytes()),
        }
    }

    #[test]
    fn default_changes_nothing() {
        let cfg = HumanApprovalConfig::default();
        assert!(!cfg.required);
        assert!(cfg.validate(true).is_ok(), "off means no constraint on auto_approve_plans");
        assert!(!cfg.plan_needs_human(u64::MAX));
        assert!(!cfg.file_write_needs_approval_without_workspace("file_write"));
    }

    #[test]
    fn required_conflicts_with_auto_approve_plans() {
        let err = config().validate(true).unwrap_err();
        assert!(err.contains("auto_approve_plans"));
        assert!(config().validate(false).is_ok());
    }

    #[test]
    fn required_needs_a_valid_key() {
        let mut cfg = config();
        cfg.trusted_keys.clear();
        assert!(cfg.validate(false).is_err());
        let mut cfg = config();
        cfg.trusted_keys[0].public_key = "zz".to_string();
        assert!(cfg.validate(false).is_err());
        let mut cfg = config();
        cfg.trusted_keys.push(cfg.trusted_keys[0].clone());
        assert!(cfg.validate(false).unwrap_err().contains("duplicate"));
    }

    #[test]
    fn plan_threshold() {
        let mut cfg = config();
        cfg.plan_cost_threshold_microusd = 1_000;
        assert!(!cfg.plan_needs_human(1_000));
        assert!(cfg.plan_needs_human(1_001));
    }

    #[test]
    fn valid_signature_is_accepted_and_bound() {
        let d = verify_signed_decision(&config(), &sign(&decision_json("")), now()).unwrap();
        assert_eq!(d.ergebnis, DecisionOutcome::Zustimmen);
        assert!(d.matches_tool_request("a1", "shell_exec", "shell_exec: {\"cmd\":\"ls\"}"));
        assert!(!d.matches_tool_request("a1", "shell_exec", "shell_exec: {\"cmd\":\"rm\"}"));
        assert!(!d.matches_tool_request("a2", "shell_exec", "shell_exec: {\"cmd\":\"ls\"}"));
        assert!(!d.matches_plan_request("p", 1, "a1", "s", 0));
        assert_eq!(d.decided_by("sales-1"), "mensch:sales-1:u-42");
    }

    #[test]
    fn tampered_text_fails() {
        let mut signed = sign(&decision_json(""));
        signed.entscheidung = signed.entscheidung.replace("zustimmen", "ablehnen");
        assert_eq!(
            verify_signed_decision(&config(), &signed, now()).unwrap_err(),
            HumanApprovalError::BadSignature
        );
    }

    #[test]
    fn foreign_key_fails() {
        let other = SigningKey::from_bytes(&[9u8; 32]);
        let text = decision_json("");
        let signed = SignedHumanDecision {
            entscheidung: text.clone(),
            schluessel_id: "sales-1".to_string(),
            signatur: hex::encode(other.sign(text.as_bytes()).to_bytes()),
        };
        assert_eq!(
            verify_signed_decision(&config(), &signed, now()).unwrap_err(),
            HumanApprovalError::BadSignature
        );
        let mut unknown = sign(&text);
        unknown.schluessel_id = "x".to_string();
        assert_eq!(
            verify_signed_decision(&config(), &unknown, now()).unwrap_err(),
            HumanApprovalError::UnknownKey
        );
    }

    #[test]
    fn time_window_is_enforced() {
        let signed = sign(&decision_json(""));
        let late: DateTime<Utc> = "2026-12-04T12:07:01Z".parse().unwrap();
        assert_eq!(
            verify_signed_decision(&config(), &signed, late).unwrap_err(),
            HumanApprovalError::Expired
        );
        let early: DateTime<Utc> = "2026-12-04T11:56:59Z".parse().unwrap();
        assert_eq!(
            verify_signed_decision(&config(), &signed, early).unwrap_err(),
            HumanApprovalError::NotYetValid
        );
        let long = decision_json("").replace("2026-12-04T12:05:00Z", "2026-12-04T13:00:00Z");
        assert_eq!(
            verify_signed_decision(&config(), &sign(&long), now()).unwrap_err(),
            HumanApprovalError::WindowTooLong
        );
    }

    #[test]
    fn unknown_fields_and_bad_nonce_fail_after_signature() {
        let extra = decision_json(r#","mehr":1"#);
        assert!(matches!(
            verify_signed_decision(&config(), &sign(&extra), now()).unwrap_err(),
            HumanApprovalError::Malformed(_)
        ));
        let short = decision_json("").replace("0123456789abcdef0123", "kurz");
        assert!(matches!(
            verify_signed_decision(&config(), &sign(&short), now()).unwrap_err(),
            HumanApprovalError::Malformed(_)
        ));
    }

    #[test]
    fn no_trusted_keys_means_not_enabled() {
        let cfg = HumanApprovalConfig::default();
        assert_eq!(
            verify_signed_decision(&cfg, &sign(&decision_json("")), now()).unwrap_err(),
            HumanApprovalError::NotEnabled
        );
    }

    /// Shared with the signing side (sales-claw `tests/fixtures/openfang_entscheidung_vektor.json`):
    /// both repositories check the same bytes and signature.
    #[test]
    fn cross_language_vector_verifies() {
        let raw = include_str!("../tests/fixtures/human_decision_vector.json");
        let v: serde_json::Value = serde_json::from_str(raw).unwrap();
        let seed: [u8; 32] = hex::decode(v["seed_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap();
        let key = SigningKey::from_bytes(&seed);
        assert_eq!(
            hex::encode(key.verifying_key().to_bytes()),
            v["public_key_hex"].as_str().unwrap()
        );
        let cfg = HumanApprovalConfig {
            required: true,
            trusted_keys: vec![TrustedApprovalKey {
                id: v["schluessel_id"].as_str().unwrap().to_string(),
                public_key: v["public_key_hex"].as_str().unwrap().to_string(),
            }],
            ..Default::default()
        };
        let signed = SignedHumanDecision {
            entscheidung: v["entscheidung"].as_str().unwrap().to_string(),
            schluessel_id: v["schluessel_id"].as_str().unwrap().to_string(),
            signatur: v["signatur_hex"].as_str().unwrap().to_string(),
        };
        let at: DateTime<Utc> = v["pruefzeit"].as_str().unwrap().parse().unwrap();
        let decision = verify_signed_decision(&cfg, &signed, at).unwrap();
        assert!(decision.matches_tool_request(
            v["anfrage"]["agent_id"].as_str().unwrap(),
            v["anfrage"]["tool_name"].as_str().unwrap(),
            v["anfrage"]["action_summary"].as_str().unwrap(),
        ));
        // Deterministic Ed25519: signing the same bytes gives the same signature.
        assert_eq!(
            hex::encode(key.sign(signed.entscheidung.as_bytes()).to_bytes()),
            v["signatur_hex"].as_str().unwrap()
        );
    }
}
