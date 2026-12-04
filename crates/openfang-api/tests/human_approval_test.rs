//! HTTP tests for human-only approval (`[human_approval]`).
//!
//! Boots a real kernel with the production router and checks that, while
//! `required` is set, the API key alone can deny but never approve, and that a
//! signed human decision resolves exactly the request it is bound to.
//!
//! Run: cargo test -p openfang-api --test human_approval_test

use ed25519_dalek::{Signer, SigningKey};
use openfang_kernel::OpenFangKernel;
use openfang_types::config::{DefaultModelConfig, KernelConfig};
use openfang_types::human_approval::{summary_sha256, TrustedApprovalKey};
use std::sync::Arc;

const API_KEY: &str = "human-approval-test-key";
const KEY_ID: &str = "test-signer";
const PLAN_THRESHOLD: u64 = 1_000;

struct TestServer {
    base_url: String,
    state: Arc<openfang_api::routes::AppState>,
    _tmp: tempfile::TempDir,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.state.kernel.shutdown();
    }
}

fn signing_key() -> SigningKey {
    SigningKey::from_bytes(&[7u8; 32])
}

fn base_config(tmp: &tempfile::TempDir) -> KernelConfig {
    let mut config = KernelConfig {
        home_dir: tmp.path().to_path_buf(),
        data_dir: tmp.path().join("data"),
        api_key: API_KEY.to_string(),
        default_model: DefaultModelConfig {
            provider: "ollama".to_string(),
            model: "test-model".to_string(),
            api_key_env: "OLLAMA_API_KEY".to_string(),
            base_url: None,
            subprocess_timeout_secs: None,
        },
        ..KernelConfig::default()
    };
    config.runtime_admission.enabled = true;
    config.runtime_admission.auto_approve_plans = false;
    config
}

fn human_config(config: &mut KernelConfig) {
    config.human_approval.required = true;
    config.human_approval.plan_cost_threshold_microusd = PLAN_THRESHOLD;
    config.human_approval.trusted_keys = vec![TrustedApprovalKey {
        id: KEY_ID.to_string(),
        public_key: hex::encode(signing_key().verifying_key().to_bytes()),
    }];
}

async fn start(required: bool) -> TestServer {
    let tmp = tempfile::tempdir().expect("temp dir");
    let mut config = base_config(&tmp);
    if required {
        human_config(&mut config);
    }
    let kernel = Arc::new(OpenFangKernel::boot_with_config(config).expect("kernel boots"));
    kernel.set_self_handle();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (app, state) = openfang_api::server::build_router(kernel, addr).await;
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .expect("serve");
    });
    TestServer {
        base_url: format!("http://{addr}"),
        state,
        _tmp: tmp,
    }
}

fn authed(method: reqwest::Method, url: String) -> reqwest::RequestBuilder {
    reqwest::Client::new()
        .request(method, url)
        .bearer_auth(API_KEY)
}

/// Create a pending tool approval through the API; returns its id.
async fn pending_tool_request(server: &TestServer, summary: &str) -> String {
    let resp = authed(
        reqwest::Method::POST,
        format!("{}/api/approvals", server.base_url),
    )
    .json(&serde_json::json!({
        "agent_id": "agent-under-test",
        "tool_name": "shell_exec",
        "action_summary": summary,
    }))
    .send()
    .await
    .expect("create approval");
    assert_eq!(resp.status(), 201);
    let id = resp.json::<serde_json::Value>().await.expect("json")["id"]
        .as_str()
        .expect("id")
        .to_string();
    // The waiting task registers the request asynchronously.
    for _ in 0..50 {
        if server
            .state
            .kernel
            .approval_manager
            .list_pending()
            .iter()
            .any(|r| r.id.to_string() == id)
        {
            return id;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("approval request never became pending");
}

fn is_pending(server: &TestServer, id: &str) -> bool {
    server
        .state
        .kernel
        .approval_manager
        .list_pending()
        .iter()
        .any(|r| r.id.to_string() == id)
}

fn sign(decision: serde_json::Value, key: &SigningKey, key_id: &str) -> serde_json::Value {
    let text = serde_json::to_string(&decision).expect("decision json");
    let signature = key.sign(text.as_bytes());
    serde_json::json!({
        "entscheidung": text,
        "schluessel_id": key_id,
        "signatur": hex::encode(signature.to_bytes()),
    })
}

fn decision(
    weg: &str,
    approval_ref: &str,
    ergebnis: &str,
    bindung: serde_json::Value,
    nonce: &str,
) -> serde_json::Value {
    let now = chrono::Utc::now();
    serde_json::json!({
        "v": 1,
        "weg": weg,
        "ref": approval_ref,
        "ergebnis": ergebnis,
        "bindung": bindung,
        "ausgestellt": now.to_rfc3339(),
        "gueltig_bis": (now + chrono::Duration::seconds(300)).to_rfc3339(),
        "nonce": nonce,
        "entscheider": "u-test",
        "sales_kennung": "fg-test",
    })
}

fn tool_binding(summary: &str) -> serde_json::Value {
    serde_json::json!({
        "agent_id": "agent-under-test",
        "tool_name": "shell_exec",
        "summary_sha256": summary_sha256(summary),
    })
}

async fn decide(server: &TestServer, body: &serde_json::Value) -> (u16, serde_json::Value) {
    let resp = authed(
        reqwest::Method::POST,
        format!("{}/api/approvals/decide", server.base_url),
    )
    .json(body)
    .send()
    .await
    .expect("decide");
    let status = resp.status().as_u16();
    (status, resp.json().await.unwrap_or_default())
}

#[tokio::test]
async fn approvals_list_is_not_public() {
    let server = start(true).await;
    let anon = reqwest::Client::new()
        .get(format!("{}/api/approvals", server.base_url))
        .send()
        .await
        .expect("list");
    assert_eq!(anon.status(), 401);
    let with_key = authed(
        reqwest::Method::GET,
        format!("{}/api/approvals", server.base_url),
    )
    .send()
    .await
    .expect("list");
    assert_eq!(with_key.status(), 200);
}

#[tokio::test]
async fn api_key_can_reject_but_not_approve() {
    let server = start(true).await;
    let id = pending_tool_request(&server, "shell_exec: dir").await;

    let approve = authed(
        reqwest::Method::POST,
        format!("{}/api/approvals/{id}/approve", server.base_url),
    )
    .send()
    .await
    .expect("approve");
    assert_eq!(approve.status(), 403);
    let body: serde_json::Value = approve.json().await.expect("json");
    assert_eq!(body["error"], "menschen_freigabe_noetig");
    assert!(is_pending(&server, &id));

    let reject = authed(
        reqwest::Method::POST,
        format!("{}/api/approvals/{id}/reject", server.base_url),
    )
    .send()
    .await
    .expect("reject");
    assert_eq!(reject.status(), 200);
    assert!(!is_pending(&server, &id));
}

#[tokio::test]
async fn signed_decision_approves_once() {
    let server = start(true).await;
    let summary = "shell_exec: dir";
    let id = pending_tool_request(&server, summary).await;
    let body = sign(
        decision("werkzeug", &id, "zustimmen", tool_binding(summary), "nonce-once-00001"),
        &signing_key(),
        KEY_ID,
    );

    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 200, "{json}");
    assert_eq!(json["approved"], true);
    assert!(!is_pending(&server, &id));
    let recent = server.state.kernel.approval_manager.list_recent(5);
    let record = recent
        .iter()
        .find(|r| r.request.id.to_string() == id)
        .expect("resolved record");
    assert_eq!(
        record.decided_by.as_deref(),
        Some("mensch:test-signer:u-test")
    );

    // Replaying the same signed decision is refused.
    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 403);
    assert_eq!(json["error"], "entscheidung_schon_verwendet");
}

#[tokio::test]
async fn foreign_key_and_tampered_text_are_refused() {
    let server = start(true).await;
    let summary = "shell_exec: dir";
    let id = pending_tool_request(&server, summary).await;

    let foreign = SigningKey::from_bytes(&[9u8; 32]);
    let body = sign(
        decision("werkzeug", &id, "zustimmen", tool_binding(summary), "nonce-foreign-01"),
        &foreign,
        KEY_ID,
    );
    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 403);
    assert_eq!(json["error"], "unterschrift_ungueltig");

    let mut tampered = sign(
        decision("werkzeug", &id, "ablehnen", tool_binding(summary), "nonce-tamper-001"),
        &signing_key(),
        KEY_ID,
    );
    let text = tampered["entscheidung"].as_str().unwrap().replace("ablehnen", "zustimmen");
    tampered["entscheidung"] = serde_json::Value::String(text);
    let (status, json) = decide(&server, &tampered).await;
    assert_eq!(status, 403);
    assert_eq!(json["error"], "unterschrift_ungueltig");

    assert!(is_pending(&server, &id));
}

#[tokio::test]
async fn decision_bound_to_other_summary_does_not_resolve() {
    let server = start(true).await;
    let id = pending_tool_request(&server, "shell_exec: rm -rf build").await;
    let body = sign(
        decision(
            "werkzeug",
            &id,
            "zustimmen",
            tool_binding("shell_exec: dir"),
            "nonce-binding-01",
        ),
        &signing_key(),
        KEY_ID,
    );
    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 409);
    assert_eq!(json["error"], "bindung_passt_nicht");
    assert!(is_pending(&server, &id));
}

#[tokio::test]
async fn decide_is_refused_when_human_approval_is_off() {
    let server = start(false).await;
    let summary = "shell_exec: dir";
    let id = pending_tool_request(&server, summary).await;
    let body = sign(
        decision("werkzeug", &id, "zustimmen", tool_binding(summary), "nonce-off-000001"),
        &signing_key(),
        KEY_ID,
    );
    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 403);
    assert_eq!(json["error"], "menschen_freigabe_aus");
}

async fn spawn_agent(server: &TestServer) -> String {
    let manifest = r#"
name = "human-approval-agent"
version = "0.1.0"
description = "test"
author = "test"
module = "builtin:chat"

[model]
provider = "ollama"
model = "test-model"
system_prompt = "test"

[capabilities]
tools = ["file_read"]
"#;
    let resp = authed(
        reqwest::Method::POST,
        format!("{}/api/agents", server.base_url),
    )
    .json(&serde_json::json!({"manifest_toml": manifest}))
    .send()
    .await
    .expect("spawn");
    assert_eq!(resp.status(), 201);
    resp.json::<serde_json::Value>().await.expect("json")["agent_id"]
        .as_str()
        .expect("agent id")
        .to_string()
}

fn plan_request(agent_id: &str, cost: u64) -> serde_json::Value {
    serde_json::json!({
        "contract_version": "v1",
        "correlation_id": format!("corr-human-{cost}"),
        "plan_id": format!("plan-human-{cost}"),
        "plan_revision": 1,
        "space_id": "space-human",
        "agent_id": agent_id,
        "max_plan_cost_microusd": cost,
        "ttl_seconds": 600
    })
}

async fn admit(server: &TestServer, agent_id: &str, cost: u64) -> serde_json::Value {
    let resp = authed(
        reqwest::Method::POST,
        format!("{}/api/runtime/approvals/admit", server.base_url),
    )
    .json(&plan_request(agent_id, cost))
    .send()
    .await
    .expect("admit");
    assert_eq!(resp.status(), 200);
    resp.json().await.expect("json")
}

#[tokio::test]
async fn cheap_plan_is_admitted_expensive_plan_waits_for_a_human() {
    let server = start(true).await;
    let agent_id = spawn_agent(&server).await;

    let cheap = admit(&server, &agent_id, PLAN_THRESHOLD).await;
    assert_eq!(cheap["status"], "approved", "{cheap}");

    let expensive = admit(&server, &agent_id, PLAN_THRESHOLD + 1).await;
    assert_eq!(expensive["status"], "pending_approval", "{expensive}");
    let approval_ref = expensive["approval_ref"].as_str().expect("ref").to_string();

    // The API key alone cannot approve the plan.
    let resolve = authed(
        reqwest::Method::POST,
        format!("{}/api/runtime/approvals/resolve", server.base_url),
    )
    .json(&serde_json::json!({"approval_ref": approval_ref, "decision": "approved"}))
    .send()
    .await
    .expect("resolve");
    assert_eq!(resolve.status(), 403);

    // A signed human decision bound to this plan does.
    let bindung = serde_json::json!({
        "agent_id": agent_id,
        "plan_id": format!("plan-human-{}", PLAN_THRESHOLD + 1),
        "plan_revision": 1,
        "space_id": "space-human",
        "max_plan_cost_microusd": PLAN_THRESHOLD + 1,
    });
    let body = sign(
        decision("plan", &approval_ref, "zustimmen", bindung, "nonce-plan-00001"),
        &signing_key(),
        KEY_ID,
    );
    let (status, json) = decide(&server, &body).await;
    assert_eq!(status, 200, "{json}");
    let pending = server
        .state
        .kernel
        .runtime_admission
        .list_pending_plan_approvals()
        .expect("list");
    assert!(pending.iter().all(|p| p.approval_ref != approval_ref));
}

#[tokio::test]
async fn boot_refuses_auto_approve_plans_with_human_approval() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let mut config = base_config(&tmp);
    human_config(&mut config);
    config.runtime_admission.auto_approve_plans = true;
    assert!(OpenFangKernel::boot_with_config(config).is_err());
}
