//! Trait abstraction for kernel operations needed by the agent runtime.
//!
//! This trait allows `openfang-runtime` to call back into the kernel for
//! inter-agent operations (spawn, send, list, kill) without creating
//! a circular dependency. The kernel implements this trait and passes
//! it into the agent loop.

use async_trait::async_trait;

/// Agent info returned by list and discovery operations.
#[derive(Debug, Clone)]
pub struct AgentInfo {
    pub id: String,
    pub name: String,
    pub state: String,
    pub model_provider: String,
    pub model_name: String,
    pub description: String,
    pub tags: Vec<String>,
    pub tools: Vec<String>,
}

/// Handle to kernel operations, passed into the agent loop so agents
/// can interact with each other via tools.
#[allow(clippy::too_many_arguments)]
#[async_trait]
pub trait KernelHandle: Send + Sync {
    /// Spawn a new agent from a TOML manifest string.
    /// `parent_id` is the UUID string of the spawning agent (for lineage tracking).
    /// Returns (agent_id, agent_name) on success.
    async fn spawn_agent(
        &self,
        manifest_toml: &str,
        parent_id: Option<&str>,
    ) -> Result<(String, String), String>;

    /// Send a message to another agent and get the response.
    async fn send_to_agent(&self, agent_id: &str, message: &str) -> Result<String, String>;

    /// Admit one runtime invocation before any dispatch is attempted.
    async fn runtime_admit(
        &self,
        context: openfang_types::runtime_admission::RuntimeAdmissionContextV1,
    ) -> Result<openfang_types::runtime_admission::RuntimeAdmissionDecisionV1, String> {
        let _ = context;
        Err("runtime admission unavailable".to_string())
    }

    /// Record that a previously admitted invocation is being dispatched.
    async fn runtime_mark_dispatching(
        &self,
        invocation_id: &str,
    ) -> Result<openfang_types::runtime_admission::ExecutionReceiptV1, String> {
        let _ = invocation_id;
        Err("runtime admission unavailable".to_string())
    }

    /// Persist a final runtime outcome and its cost settlement.
    async fn runtime_finalize(
        &self,
        invocation_id: &str,
        update: openfang_types::runtime_admission::ReceiptFinalizationV1,
    ) -> Result<openfang_types::runtime_admission::ExecutionReceiptV1, String> {
        let _ = (invocation_id, update);
        Err("runtime admission unavailable".to_string())
    }

    /// Persist a non-replayable unknown outcome after a dispatch boundary failure.
    async fn runtime_mark_outcome_unknown(
        &self,
        invocation_id: &str,
        error_class: String,
    ) -> Result<openfang_types::runtime_admission::ExecutionReceiptV1, String> {
        let _ = (invocation_id, error_class);
        Err("runtime admission unavailable".to_string())
    }

    /// Read a durable receipt without causing another dispatch.
    async fn runtime_read_receipt(
        &self,
        invocation_id: &str,
    ) -> Result<Option<openfang_types::runtime_admission::ExecutionReceiptV1>, String> {
        let _ = invocation_id;
        Err("runtime admission unavailable".to_string())
    }

    /// Return the kernel-owned validated receipt retention bound.
    fn runtime_receipt_max_bytes(&self) -> Result<usize, String> {
        Err("runtime admission unavailable".to_string())
    }

    /// List all running agents.
    fn list_agents(&self) -> Vec<AgentInfo>;

    /// Kill an agent by ID.
    fn kill_agent(&self, agent_id: &str) -> Result<(), String>;

    /// Activate (wake up) an inactive agent by ID, flipping its state to Running.
    /// Used by orchestrator agents to dispatch work to currently inactive agents
    /// (Suspended, Crashed, or never-started). Terminated agents cannot be revived.
    /// Returns the agent's name on success.
    fn activate_agent(&self, agent_id: &str) -> Result<String, String> {
        let _ = agent_id;
        Err("Agent activation not available".to_string())
    }

    /// Store a value in shared memory (cross-agent accessible).
    fn memory_store(&self, key: &str, value: serde_json::Value) -> Result<(), String>;

    /// Recall a value from shared memory.
    fn memory_recall(&self, key: &str) -> Result<Option<serde_json::Value>, String>;

    /// Find agents by query (matches on name substring, tag, or tool name; case-insensitive).
    fn find_agents(&self, query: &str) -> Vec<AgentInfo>;

    /// Post a task to the shared task queue. Returns the task ID.
    async fn task_post(
        &self,
        title: &str,
        description: &str,
        assigned_to: Option<&str>,
        created_by: Option<&str>,
    ) -> Result<String, String>;

    /// Claim the next available task (optionally filtered by assignee). Returns task JSON or None.
    async fn task_claim(&self, agent_id: &str) -> Result<Option<serde_json::Value>, String>;

    /// Mark a task as completed with a result string.
    async fn task_complete(&self, task_id: &str, result: &str) -> Result<(), String>;

    /// List tasks, optionally filtered by status.
    async fn task_list(&self, status: Option<&str>) -> Result<Vec<serde_json::Value>, String>;

    /// Publish a custom event that can trigger proactive agents.
    async fn publish_event(
        &self,
        event_type: &str,
        payload: serde_json::Value,
    ) -> Result<(), String>;

    /// Add an entity to the knowledge graph.
    async fn knowledge_add_entity(
        &self,
        entity: openfang_types::memory::Entity,
    ) -> Result<String, String>;

    /// Add a relation to the knowledge graph.
    async fn knowledge_add_relation(
        &self,
        relation: openfang_types::memory::Relation,
    ) -> Result<String, String>;

    /// Query the knowledge graph with a pattern.
    async fn knowledge_query(
        &self,
        pattern: openfang_types::memory::GraphPattern,
    ) -> Result<Vec<openfang_types::memory::GraphMatch>, String>;

    /// Create a cron job for the calling agent.
    async fn cron_create(
        &self,
        agent_id: &str,
        job_json: serde_json::Value,
    ) -> Result<String, String> {
        let _ = (agent_id, job_json);
        Err("Cron scheduler not available".to_string())
    }

    /// List cron jobs for the calling agent.
    async fn cron_list(&self, agent_id: &str) -> Result<Vec<serde_json::Value>, String> {
        let _ = agent_id;
        Err("Cron scheduler not available".to_string())
    }

    /// Cancel a cron job by ID.
    async fn cron_cancel(&self, job_id: &str) -> Result<(), String> {
        let _ = job_id;
        Err("Cron scheduler not available".to_string())
    }

    /// Check if a tool requires approval based on current policy.
    fn requires_approval(&self, tool_name: &str) -> bool {
        let _ = tool_name;
        false
    }

    /// Does this tool ask for approval because the agent has no workspace
    /// sandbox (`[human_approval] file_write_outside_workspace`)? With a
    /// workspace root, paths outside it are refused anyway. Default: false.
    fn requires_approval_without_workspace(&self, tool_name: &str) -> bool {
        let _ = tool_name;
        false
    }

    /// Is this tool provided by an installed integration (vendor MCP server)?
    /// Ambiguous ownership counts as integration (fail closed). Default: false.
    fn is_integration_tool(&self, tool_name: &str) -> bool {
        let _ = tool_name;
        false
    }

    /// An integration tool call failed because the vendor rejected the key
    /// (HTTP 401/403). `unauthorized` is true for a 401 (credential invalid),
    /// false for a 403 (rights missing). The kernel marks the owning
    /// integration as `schluessel_abgelehnt`, or for OAuth integrations as
    /// `anmeldung_noetig` on a 401 (never overwriting `anmeldung_noetig`).
    /// Receives only the tool name and the class. Default: no-op.
    fn report_integration_key_rejected(&self, tool_name: &str, unauthorized: bool) {
        let _ = (tool_name, unauthorized);
    }

    /// Fingerprint (SHA-256 hex prefix, never the token) of the OAuth access
    /// token the integration's current connection was built with. The runtime
    /// reads it BEFORE a call so a later rejection names the token that was
    /// actually sent. Default: `None`.
    fn integration_credential_fingerprint(&self, tool_name: &str) -> Option<String> {
        let _ = tool_name;
        None
    }

    /// An OAuth integration tool call was rejected with HTTP 401. `sent` is
    /// the fingerprint read before the call (see
    /// `integration_credential_fingerprint`). The kernel refreshes only if the
    /// vault still holds that token (deduplication, spec 4.6) and reconnects
    /// if the connection does not carry the fresh token yet. Returns `true`
    /// only if a fresh token is in place, so the runtime may retry the call
    /// once. Without `sent`: `false`. Default: `false` (no refresh).
    async fn refresh_integration_after_rejection(&self, tool_name: &str, sent: Option<&str>) -> bool {
        let _ = (tool_name, sent);
        false
    }

    /// Record one integration tool call in the audit log. `approval` is one of
    /// `read_only`, `freigabe_erteilt`, `freigabe_abgelehnt`; `outcome` one of
    /// `ok`, `fehler`, `denied`. Must never receive tool inputs or outputs.
    fn record_integration_call(
        &self,
        agent_id: &str,
        tool_name: &str,
        approval: &str,
        outcome: &str,
    ) {
        let _ = (agent_id, tool_name, approval, outcome);
    }

    /// Request approval for a tool execution. Blocks until approved/denied/timed out.
    /// Returns `Ok(true)` if approved, `Ok(false)` if denied or timed out.
    async fn request_approval(
        &self,
        agent_id: &str,
        tool_name: &str,
        action_summary: &str,
    ) -> Result<bool, String> {
        let _ = (agent_id, tool_name, action_summary);
        Ok(true) // Default: auto-approve
    }

    /// List available Hands and their activation status.
    async fn hand_list(&self) -> Result<Vec<serde_json::Value>, String> {
        Err("Hands system not available".to_string())
    }

    /// Install a Hand from TOML content.
    async fn hand_install(
        &self,
        toml_content: &str,
        skill_content: &str,
    ) -> Result<serde_json::Value, String> {
        let _ = (toml_content, skill_content);
        Err("Hands system not available".to_string())
    }

    /// Activate a Hand — spawns a specialized autonomous agent.
    async fn hand_activate(
        &self,
        hand_id: &str,
        config: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        let _ = (hand_id, config);
        Err("Hands system not available".to_string())
    }

    /// Check the status and dashboard metrics of an active Hand.
    async fn hand_status(&self, hand_id: &str) -> Result<serde_json::Value, String> {
        let _ = hand_id;
        Err("Hands system not available".to_string())
    }

    /// Deactivate a running Hand and stop its agent.
    async fn hand_deactivate(&self, instance_id: &str) -> Result<(), String> {
        let _ = instance_id;
        Err("Hands system not available".to_string())
    }

    /// List discovered external A2A agents as (name, url) pairs.
    fn list_a2a_agents(&self) -> Vec<(String, String)> {
        vec![]
    }

    /// Get the URL of a discovered external A2A agent by name.
    fn get_a2a_agent_url(&self, name: &str) -> Option<String> {
        let _ = name;
        None
    }

    /// Send a message to a user on a named channel adapter (e.g., "email", "telegram").
    /// When `thread_id` is provided, the message is sent as a thread reply.
    /// Returns a confirmation string on success.
    /// Get the default recipient for a channel (e.g. default_chat_id for Telegram).
    async fn get_channel_default_recipient(&self, channel: &str) -> Option<String> {
        let _ = channel;
        None
    }

    async fn send_channel_message(
        &self,
        channel: &str,
        recipient: &str,
        message: &str,
        thread_id: Option<&str>,
    ) -> Result<String, String> {
        let _ = (channel, recipient, message, thread_id);
        Err("Channel send not available".to_string())
    }

    /// Send media content (image/file) to a user on a named channel adapter.
    /// `media_type` is "image" or "file", `media_url` is the URL, `caption` is optional text.
    /// When `thread_id` is provided, the media is sent as a thread reply.
    async fn send_channel_media(
        &self,
        channel: &str,
        recipient: &str,
        media_type: &str,
        media_url: &str,
        caption: Option<&str>,
        filename: Option<&str>,
        thread_id: Option<&str>,
    ) -> Result<String, String> {
        let _ = (
            channel, recipient, media_type, media_url, caption, filename, thread_id,
        );
        Err("Channel media send not available".to_string())
    }

    /// Send a local file (raw bytes) to a user on a named channel adapter.
    /// Used by the `channel_send` tool when `file_path` is provided.
    /// When `thread_id` is provided, the file is sent as a thread reply.
    async fn send_channel_file_data(
        &self,
        channel: &str,
        recipient: &str,
        data: Vec<u8>,
        filename: &str,
        mime_type: &str,
        thread_id: Option<&str>,
    ) -> Result<String, String> {
        let _ = (channel, recipient, data, filename, mime_type, thread_id);
        Err("Channel file data send not available".to_string())
    }

    /// Refresh an agent's last_active timestamp without changing any other state.
    /// Called by the agent loop before long LLM calls to prevent heartbeat false-positives.
    fn touch_agent(&self, agent_id: &str) {
        let _ = agent_id;
    }

    /// Spawn an agent with capability inheritance enforcement.
    /// `parent_caps` are the parent's granted capabilities. The kernel MUST verify
    /// that every capability in the child manifest is covered by `parent_caps`.
    async fn spawn_agent_checked(
        &self,
        manifest_toml: &str,
        parent_id: Option<&str>,
        parent_caps: &[openfang_types::capability::Capability],
    ) -> Result<(String, String), String> {
        // Default: delegate to spawn_agent (no enforcement)
        // The kernel MUST override this with real enforcement
        let _ = parent_caps;
        self.spawn_agent(manifest_toml, parent_id).await
    }
}
