//! Claude Code CLI backend driver.
//!
//! Spawns the `claude` CLI (Claude Code) as a subprocess in print mode (`-p`),
//! which is non-interactive and handles its own authentication.
//! This allows users with Claude Code installed to use it as an LLM provider
//! without needing a separate API key.
//!
//! Tracks active subprocess PIDs and enforces message timeouts to prevent
//! hung CLI processes from blocking agents indefinitely.

use crate::llm_driver::{CompletionRequest, CompletionResponse, LlmDriver, LlmError, StreamEvent};
use async_trait::async_trait;
use dashmap::DashMap;
use openfang_types::message::{ContentBlock, MessageContent, Role, StopReason, TokenUsage};
use serde::Deserialize;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
use tracing::{debug, info, warn};

/// Environment variable names (and suffixes) to strip from the subprocess
/// to prevent leaking API keys from other providers. We keep the full env
/// intact (so Node.js, NVM, SSL, proxies, etc. all work) and only remove
/// secrets that belong to other LLM providers.
const SENSITIVE_ENV_EXACT: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "OPENROUTER_API_KEY",
    "PERPLEXITY_API_KEY",
    "COHERE_API_KEY",
    "AI21_API_KEY",
    "CEREBRAS_API_KEY",
    "SAMBANOVA_API_KEY",
    "HUGGINGFACE_API_KEY",
    "XAI_API_KEY",
    "REPLICATE_API_TOKEN",
    "BRAVE_API_KEY",
    "TAVILY_API_KEY",
    "ELEVENLABS_API_KEY",
];

/// Suffixes that indicate a secret — remove any env var ending with these
/// unless it starts with `CLAUDE_`.
const SENSITIVE_SUFFIXES: &[&str] = &["_SECRET", "_TOKEN", "_PASSWORD"];

/// Default subprocess timeout in seconds (5 minutes).
const DEFAULT_MESSAGE_TIMEOUT_SECS: u64 = 300;

/// LLM driver that delegates to the Claude Code CLI.
pub struct ClaudeCodeDriver {
    cli_path: String,
    skip_permissions: bool,
    /// Active subprocess PIDs keyed by a caller-provided label (e.g. agent name).
    /// Allows external code to check if a subprocess is running and kill it.
    active_pids: Arc<DashMap<String, u32>>,
    /// Message timeout in seconds. CLI subprocesses that exceed this are killed.
    message_timeout_secs: u64,
}

impl ClaudeCodeDriver {
    /// Create a new Claude Code driver.
    ///
    /// `cli_path` overrides the CLI binary path; defaults to `"claude"` on PATH.
    /// `skip_permissions` adds `--dangerously-skip-permissions` to the spawned
    /// command so that the CLI runs non-interactively (required for daemon mode).
    pub fn new(cli_path: Option<String>, skip_permissions: bool) -> Self {
        if skip_permissions {
            warn!(
                "Claude Code driver: --dangerously-skip-permissions enabled. \
                 The CLI will not prompt for tool approvals. \
                 OpenFang's own capability/RBAC system enforces access control."
            );
        }

        Self {
            cli_path: cli_path
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "claude".to_string()),
            skip_permissions,
            active_pids: Arc::new(DashMap::new()),
            message_timeout_secs: DEFAULT_MESSAGE_TIMEOUT_SECS,
        }
    }

    /// Create a new Claude Code driver with a custom timeout.
    pub fn with_timeout(
        cli_path: Option<String>,
        skip_permissions: bool,
        timeout_secs: u64,
    ) -> Self {
        let mut driver = Self::new(cli_path, skip_permissions);
        driver.message_timeout_secs = timeout_secs;
        driver
    }

    /// Get a snapshot of active subprocess PIDs.
    /// Returns a vec of (label, pid) pairs.
    pub fn active_pids(&self) -> Vec<(String, u32)> {
        self.active_pids
            .iter()
            .map(|entry| (entry.key().clone(), *entry.value()))
            .collect()
    }

    /// Get the shared PID map for external monitoring.
    pub fn pid_map(&self) -> Arc<DashMap<String, u32>> {
        Arc::clone(&self.active_pids)
    }

    /// Detect if the Claude Code CLI is available on PATH.
    pub fn detect() -> Option<String> {
        let output = std::process::Command::new("claude")
            .arg("--version")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;

        if output.status.success() {
            Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
        } else {
            None
        }
    }

    /// Build a text prompt from the completion request messages.
    ///
    /// The Claude Code CLI is text-only (`-p <prompt>`), so non-text content
    /// blocks (images, etc.) cannot be sent natively. Rather than dropping
    /// them silently — which causes the model to hallucinate about content
    /// it can't see — we render each non-text block as a synthetic
    /// `[attachment: ...]` marker. The model still can't *view* the
    /// attachment, but it knows the attachment exists and can acknowledge
    /// it coherently instead of confabulating.
    fn build_prompt(request: &CompletionRequest) -> String {
        let mut parts = Vec::new();

        for msg in &request.messages {
            let role_label = match msg.role {
                Role::User => "User",
                Role::Assistant => "Assistant",
                Role::System => "System",
            };
            let rendered = Self::render_content(&msg.content);
            if !rendered.is_empty() {
                parts.push(format!("[{role_label}]\n{rendered}"));
            }
        }

        parts.join("\n\n")
    }

    /// Stdin for the CLI and its `--input-format`.
    ///
    /// Without images: the text prompt (`text`), unchanged. With images in a user
    /// message: one stream-json user message carrying the text (without attachment
    /// markers) and the images as base64 blocks (`stream-json`), so the model sees
    /// them. The VibeMind subscription wrapper validates exactly this shape.
    fn stdin_payload(request: &CompletionRequest) -> (String, &'static str) {
        let images: Vec<(&str, &str)> = request
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .filter_map(|m| match &m.content {
                MessageContent::Blocks(blocks) => Some(blocks),
                MessageContent::Text(_) => None,
            })
            .flatten()
            .filter_map(|b| match b {
                ContentBlock::Image { media_type, data } => Some((media_type.as_str(), data.as_str())),
                _ => None,
            })
            .collect();
        if images.is_empty() {
            return (Self::build_prompt(request), "text");
        }
        let text = request
            .messages
            .iter()
            .filter_map(|msg| {
                let role_label = match msg.role {
                    Role::User => "User",
                    Role::Assistant => "Assistant",
                    Role::System => "System",
                };
                let rendered = match &msg.content {
                    MessageContent::Text(s) => s.clone(),
                    MessageContent::Blocks(blocks) => blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } if !text.is_empty() => Some(text.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                };
                (!rendered.is_empty()).then(|| format!("[{role_label}]\n{rendered}"))
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut content = vec![serde_json::json!({"type": "text", "text": text})];
        content.extend(images.into_iter().map(|(media_type, data)| {
            serde_json::json!({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            })
        }));
        let message = serde_json::json!({
            "type": "user",
            "message": {"role": "user", "content": content},
        });
        (message.to_string(), "stream-json")
    }

    /// Render message content for the text-only CLI prompt.
    ///
    /// Text blocks pass through verbatim. Image blocks are rendered as
    /// `[attachment: <media_type> image, ~N KB — not viewable on this
    /// provider]` so the model receives a positive signal that an
    /// attachment arrived. ToolUse/ToolResult/Thinking are omitted —
    /// the CLI manages its own tool loop.
    fn render_content(content: &MessageContent) -> String {
        match content {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text, .. } => {
                        if text.is_empty() {
                            None
                        } else {
                            Some(text.clone())
                        }
                    }
                    ContentBlock::Image { media_type, data } => {
                        // base64 → ~3/4 the length in decoded bytes.
                        let approx_kb = (data.len().saturating_mul(3) / 4) / 1024;
                        Some(format!(
                            "[attachment: {media_type} image, ~{approx_kb} KB — not viewable on this provider]"
                        ))
                    }
                    ContentBlock::ToolUse { .. }
                    | ContentBlock::ToolResult { .. }
                    | ContentBlock::Thinking { .. }
                    | ContentBlock::RedactedThinking { .. }
                    | ContentBlock::Unknown => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    /// Map a model ID like "claude-code/opus" to CLI --model flag value.
    fn model_flag(model: &str) -> Option<String> {
        let stripped = model.strip_prefix("claude-code/").unwrap_or(model);
        match stripped {
            "opus" => Some("opus".to_string()),
            "sonnet" => Some("sonnet".to_string()),
            "haiku" => Some("haiku".to_string()),
            _ => Some(stripped.to_string()),
        }
    }

    /// Apply security env filtering to a command.
    ///
    /// Instead of `env_clear()` (which breaks Node.js, NVM, SSL, proxies),
    /// we keep the full environment and only remove known sensitive API keys
    /// from other LLM providers.
    fn apply_env_filter(cmd: &mut tokio::process::Command) {
        for key in SENSITIVE_ENV_EXACT {
            cmd.env_remove(key);
        }
        // Remove any env var with a sensitive suffix, unless it's CLAUDE_*
        for (key, _) in std::env::vars() {
            if key.starts_with("CLAUDE_") {
                continue;
            }
            let upper = key.to_uppercase();
            for suffix in SENSITIVE_SUFFIXES {
                if upper.ends_with(suffix) {
                    cmd.env_remove(&key);
                    break;
                }
            }
        }
    }
}

/// JSON output from `claude -p --output-format json`.
///
/// The CLI may return the response text in different fields depending on
/// version: `result`, `content`, or `text`. We try all three.
/// All fields use `#[serde(default)]` so deserialization never fails on
/// missing keys — older and newer CLI versions differ in which fields are emitted.
#[derive(Debug, Deserialize)]
struct ClaudeJsonOutput {
    // Fix: `result` now has #[serde(default)] so deserialization succeeds
    // even when the CLI emits the response in `content` or `text` instead.
    #[serde(default)]
    result: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    usage: Option<ClaudeUsage>,
    #[serde(default)]
    #[allow(dead_code)]
    cost_usd: Option<f64>,
}

/// Usage stats from Claude CLI JSON output.
#[derive(Debug, Deserialize, Default)]
struct ClaudeUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
}

/// A single content block inside an `assistant` stream-json event.
/// The CLI emits `{"type":"text","text":"..."}` blocks inside `message.content`.
#[derive(Debug, Deserialize, Default)]
struct ClaudeMessageBlock {
    #[serde(default, rename = "type")]
    block_type: String,
    #[serde(default)]
    text: String,
    /// For `type=tool_use` blocks: the tool/skill name the model invoked on its
    /// own. Empty for text blocks. Used for observability logging so we can see
    /// which skills/commands Claude picks up without explicit specification.
    #[serde(default)]
    name: String,
}

/// Nested `message` object carried by `type=assistant` stream-json events.
#[derive(Debug, Deserialize, Default)]
struct ClaudeAssistantMessage {
    #[serde(default)]
    content: Vec<ClaudeMessageBlock>,
}

/// Stream JSON event from `claude -p --output-format stream-json --verbose`.
///
/// Newer CLI versions (≥2.x) carry the response text inside the nested
/// `message.content[].text` of `type=assistant` events rather than a
/// flat `content` string.  Both layouts are handled here so that real-time
/// token streaming works across CLI versions.
#[derive(Debug, Deserialize)]
struct ClaudeStreamEvent {
    #[serde(default)]
    r#type: String,
    /// Flat content string — used by older CLI versions and some event types.
    #[serde(default)]
    content: Option<String>,
    /// Final result text carried by `type=result` events.
    #[serde(default)]
    result: Option<String>,
    /// Nested assistant message — used by newer CLI `type=assistant` events.
    #[serde(default)]
    message: Option<ClaudeAssistantMessage>,
    #[serde(default)]
    usage: Option<ClaudeUsage>,
}

/// True when a parsed line carries none of the fields of a stream-json event:
/// no `type`, no text, no result, no message, no usage. Such a line is not an
/// event of the CLI but the answer text itself, which happens to be JSON.
fn is_plain_json_answer(event: &ClaudeStreamEvent) -> bool {
    event.r#type.is_empty()
        && event.content.is_none()
        && event.result.is_none()
        && event.message.is_none()
        && event.usage.is_none()
}

/// Owned system-prompt tempfile for one CLI invocation.
///
/// The wrapper receives only this path. Its contents never enter argv or logs,
/// and the owner removes the file on every normal or early-return path.
struct SystemPromptFile {
    path: std::path::PathBuf,
}

impl SystemPromptFile {
    fn create(bytes: &[u8], validate_for_cmd: bool) -> Result<Self, std::io::Error> {
        use std::io::Write;

        for _ in 0..4 {
            let path = std::env::temp_dir()
                .join(format!("openfang-sysprompt-{}.txt", uuid::Uuid::new_v4()));
            if validate_for_cmd {
                validate_cmd_value(path.as_os_str())?;
            }
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }

            let mut file = match options.open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            };
            if let Err(error) = file.write_all(bytes).and_then(|()| file.flush()) {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(error);
            }
            drop(file);
            return Ok(Self { path });
        }

        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique system-prompt tempfile",
        ))
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for SystemPromptFile {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.path) {
            if error.kind() != std::io::ErrorKind::NotFound {
                warn!(error = %error, "Failed to remove Claude Code system-prompt tempfile");
            }
        }
    }
}

fn build_cli_args(
    model: Option<&str>,
    system_prompt_file: Option<&std::path::Path>,
    skip_permissions: bool,
) -> Vec<String> {
    build_cli_args_with_input(model, system_prompt_file, skip_permissions, "text")
}

fn build_cli_args_with_input(
    model: Option<&str>,
    system_prompt_file: Option<&std::path::Path>,
    skip_permissions: bool,
    input_format: &str,
) -> Vec<String> {
    let mut args = vec![
        "-p".to_string(),
        "--input-format".to_string(),
        input_format.to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
        "--verbose".to_string(),
    ];
    if let Some(path) = system_prompt_file {
        args.push("--system-prompt-file".to_string());
        args.push(path.to_string_lossy().into_owned());
    }
    if skip_permissions {
        args.push("--dangerously-skip-permissions".to_string());
    }
    if let Some(model) = model {
        args.push("--model".to_string());
        args.push(model.to_string());
    }
    args
}

/// Build a `tokio::process::Command` for the Claude Code CLI.
///
/// On Windows, npm-installed CLIs are shipped as `.cmd` shims that wrap a
/// nodejs script (`node node_modules/.../cli.js "$@"`). When tokio invokes a
/// `.cmd`/`.bat` directly, Windows' batch-file argument parser rejects long
/// prompts containing newlines or `"`, producing the spurious error
/// "batch file arguments are invalid". Routing through `cmd.exe /C` preserves
/// the args correctly because cmd.exe quotes them itself.
///
/// On non-Windows platforms (or when the CLI path is not a `.cmd`/`.bat`),
/// fall back to spawning the binary directly.
const SUBSCRIPTION_WRAPPERS: [&str; 2] = [
    "openfang_opencode_wrapper.cmd",
    "openfang_claude_subscription_wrapper.cmd",
];

fn resolve_subscription_wrapper(
    cli_path: &str,
    configured_directory: Option<&std::path::Path>,
) -> Result<std::path::PathBuf, std::io::Error> {
    let directory = configured_directory.ok_or_else(subscription_wrapper_config_error)?;
    if !directory.is_absolute() {
        return Err(subscription_wrapper_config_error());
    }
    let canonical_directory = directory
        .canonicalize()
        .map_err(|_| subscription_wrapper_config_error())?;
    if !canonical_directory.is_dir() {
        return Err(subscription_wrapper_config_error());
    }
    let canonical_wrapper = canonical_directory
        .join(cli_path)
        .canonicalize()
        .map_err(|_| subscription_wrapper_config_error())?;
    if !canonical_wrapper.is_file()
        || canonical_wrapper.parent() != Some(canonical_directory.as_path())
    {
        return Err(subscription_wrapper_config_error());
    }
    Ok(canonical_wrapper)
}

fn subscription_wrapper_config_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "subscription wrapper configuration is invalid",
    )
}

fn cli_uses_windows_cmd(cli_path: &str) -> bool {
    cfg!(windows)
        && (SUBSCRIPTION_WRAPPERS.contains(&cli_path)
            || cli_path.to_ascii_lowercase().ends_with(".cmd")
            || cli_path.to_ascii_lowercase().ends_with(".bat"))
}

#[cfg(windows)]
fn validate_cmd_value(value: &std::ffi::OsStr) -> Result<(), std::io::Error> {
    use std::os::windows::ffi::OsStrExt;

    let unsafe_value = value.encode_wide().any(|unit| {
        unit <= 0x1f
            || unit == 0x7f
            || matches!(
                unit,
                0x22 | 0x21 | 0x25 | 0x26 | 0x28 | 0x29 | 0x3c | 0x3e | 0x5e | 0x7c
            )
    });
    if unsafe_value {
        Err(subscription_wrapper_config_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn validate_cmd_value(_value: &std::ffi::OsStr) -> Result<(), std::io::Error> {
    Ok(())
}

fn validate_cmd_args(args: &[String]) -> Result<(), std::io::Error> {
    for arg in args {
        validate_cmd_value(std::ffi::OsStr::new(arg))?;
    }
    Ok(())
}

fn build_cli_command(cli_path: &str) -> Result<tokio::process::Command, LlmError> {
    let configured_wrapper = if SUBSCRIPTION_WRAPPERS.contains(&cli_path) {
        let configured_directory =
            std::env::var_os("VIBEMIND_SUBSCRIPTION_WRAPPER_DIR").map(std::path::PathBuf::from);
        Some(
            resolve_subscription_wrapper(cli_path, configured_directory.as_deref()).map_err(
                |_| LlmError::Http("Subscription wrapper configuration is invalid".to_string()),
            )?,
        )
    } else {
        None
    };
    build_cli_command_for_path(cli_path, configured_wrapper.as_deref())
        .map_err(|_| LlmError::Http("Subscription wrapper configuration is invalid".to_string()))
}

fn build_cli_command_for_path(
    cli_path: &str,
    configured_wrapper: Option<&std::path::Path>,
) -> Result<tokio::process::Command, std::io::Error> {
    #[cfg(windows)]
    {
        if let Some(wrapper) = configured_wrapper {
            validate_cmd_value(wrapper.as_os_str())?;
            let mut cmd = tokio::process::Command::new("cmd.exe");
            cmd.arg("/D")
                .arg("/C")
                .arg("call")
                .arg(path_for_cmd(wrapper)?);
            return Ok(cmd);
        }
        let lower = cli_path.to_ascii_lowercase();
        if lower.ends_with(".cmd") || lower.ends_with(".bat") {
            validate_cmd_value(std::ffi::OsStr::new(cli_path))?;
            let mut cmd = tokio::process::Command::new("cmd.exe");
            cmd.arg("/D").arg("/C").arg("call").arg(cli_path);
            return Ok(cmd);
        }
    }
    Ok(tokio::process::Command::new(
        configured_wrapper.unwrap_or_else(|| std::path::Path::new(cli_path)),
    ))
}

#[cfg(windows)]
fn path_for_cmd(path: &std::path::Path) -> Result<std::path::PathBuf, std::io::Error> {
    let candidate =
        normalized_extended_path_for_cmd(path).ok_or_else(subscription_wrapper_config_error)?;
    let canonical_candidate = candidate
        .canonicalize()
        .map_err(|_| subscription_wrapper_config_error())?;
    if canonical_candidate != path {
        return Err(subscription_wrapper_config_error());
    }
    Ok(candidate)
}

#[cfg(windows)]
fn normalized_extended_path_for_cmd(path: &std::path::Path) -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    let wide = path.as_os_str().encode_wide().collect::<Vec<_>>();
    let extended_unc_prefix = [
        b'\\' as u16,
        b'\\' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];
    if let Some(unc_path) = wide.strip_prefix(&extended_unc_prefix) {
        let mut normal_unc_path = vec![b'\\' as u16, b'\\' as u16];
        normal_unc_path.extend_from_slice(unc_path);
        return Some(std::ffi::OsString::from_wide(&normal_unc_path).into());
    }
    let extended_length_prefix = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
    if let Some(normal_path) = wide.strip_prefix(&extended_length_prefix) {
        let is_drive_path = normal_path.len() >= 3
            && ((b'A' as u16..=b'Z' as u16).contains(&normal_path[0])
                || (b'a' as u16..=b'z' as u16).contains(&normal_path[0]))
            && normal_path[1] == b':' as u16
            && normal_path[2] == b'\\' as u16;
        if is_drive_path {
            return Some(std::ffi::OsString::from_wide(normal_path).into());
        }
    }
    None
}

#[async_trait]
impl LlmDriver for ClaudeCodeDriver {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError> {
        let (prompt, input_format) = Self::stdin_payload(&request);
        let model_flag = Self::model_flag(&request.model);
        let uses_cmd = cli_uses_windows_cmd(&self.cli_path);
        if uses_cmd {
            validate_cmd_value(std::ffi::OsStr::new(
                model_flag.as_deref().unwrap_or_default(),
            ))
            .map_err(|_| {
                LlmError::Http("Subscription wrapper arguments are invalid".to_string())
            })?;
        }

        let mut cmd = build_cli_command(&self.cli_path)?;
        let sys_prompt_tempfile = request
            .system
            .as_deref()
            .map(|system_prompt| SystemPromptFile::create(system_prompt.as_bytes(), uses_cmd))
            .transpose()
            .map_err(|error| {
                warn!(error = %error, "Failed to create Claude Code system-prompt tempfile");
                LlmError::Http("Failed to prepare Claude Code system prompt".to_string())
            })?;

        // Prompt is fed via stdin (`--input-format text`) instead of `-p <prompt>`
        // argv. Windows enforces a ~8191 char command-line limit; voice/agent
        // prompts with conversation history blow past it easily. Stdin has no
        // such cap and works identically on all platforms.
        // stream-json (not plain `json`) so the per-event tool_use blocks are
        // visible — the flat `json` output only carries the final summarised
        // text, which hid whether the model invoked any skills/tools. We still
        // return only the final text (behaviour preserved); the tool_use blocks
        // are logged for observability. --verbose is required by stream-json.
        let cli_args = build_cli_args_with_input(
            model_flag.as_deref(),
            sys_prompt_tempfile.as_ref().map(SystemPromptFile::path),
            self.skip_permissions,
            input_format,
        );
        if uses_cmd {
            validate_cmd_args(&cli_args).map_err(|_| {
                LlmError::Http("Subscription wrapper arguments are invalid".to_string())
            })?;
        }
        cmd.args(cli_args);

        Self::apply_env_filter(&mut cmd);

        // Inject HOME so the CLI can find its credentials (~/.claude/) when
        // OpenFang runs as a service without a login shell.
        if let Some(home) = home_dir() {
            cmd.env("HOME", &home);
        }
        // Pipe stdin so we can write the prompt into the subprocess.
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        debug!(cli = %self.cli_path, skip_permissions = self.skip_permissions, prompt_bytes = prompt.len(), has_system_prompt = sys_prompt_tempfile.is_some(), "Spawning Claude Code CLI");

        // Spawn child process instead of cmd.output() so we can track PID and timeout
        let mut child = cmd.spawn().map_err(|e| {
            LlmError::Http(format!(
                "Claude Code CLI not found or failed to start ({}). \
                 Install: npm install -g @anthropic-ai/claude-code && claude auth",
                e
            ))
        })?;

        // Write the prompt to the child's stdin and close it (EOF signals end of input).
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(prompt.as_bytes()).await {
                warn!(error = %e, "Failed to write prompt to Claude Code CLI stdin");
                return Err(LlmError::Http(format!(
                    "Failed to write prompt to Claude Code CLI stdin: {e}"
                )));
            }
            drop(stdin);
        }

        // Track the PID using the model name as label (best identifier available)
        let pid_label = request.model.clone();
        if let Some(pid) = child.id() {
            self.active_pids.insert(pid_label.clone(), pid);
            debug!(pid = pid, model = %pid_label, "Claude Code CLI subprocess started");
        }

        // Drain stdout and stderr concurrently while waiting for the process.
        // Sequential drain (wait → read) deadlocks when the subprocess writes
        // more than the OS pipe buffer (~64 KB): the child blocks on write,
        // child.wait() never returns, the timeout fires, and output is lost.
        let child_stdout = child.stdout.take();
        let child_stderr = child.stderr.take();

        let stdout_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(mut out) = child_stdout {
                let _ = out.read_to_end(&mut buf).await;
            }
            buf
        });
        let stderr_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(mut err) = child_stderr {
                let _ = err.read_to_end(&mut buf).await;
            }
            buf
        });

        // Wait with timeout
        let timeout_duration = std::time::Duration::from_secs(self.message_timeout_secs);
        let wait_result = tokio::time::timeout(timeout_duration, child.wait()).await;

        // Collect pipe output — tasks complete once the process closes its end
        let stdout_bytes = stdout_task.await.unwrap_or_default();
        let stderr_bytes = stderr_task.await.unwrap_or_default();

        // Clear PID tracking regardless of outcome
        self.active_pids.remove(&pid_label);

        let status = match wait_result {
            Ok(Ok(status)) => status,
            Ok(Err(e)) => {
                warn!(error = %e, model = %pid_label, "Claude Code CLI subprocess failed");
                return Err(LlmError::Http(format!(
                    "Claude Code CLI subprocess failed: {e}"
                )));
            }
            Err(_elapsed) => {
                // Timeout — kill the process
                warn!(
                    timeout_secs = self.message_timeout_secs,
                    model = %pid_label,
                    "Claude Code CLI subprocess timed out, killing process"
                );
                let _ = child.kill().await;
                return Err(LlmError::Http(format!(
                    "Claude Code CLI subprocess timed out after {}s — process killed",
                    self.message_timeout_secs
                )));
            }
        };

        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
            let stdout_str = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
            let detail = if !stderr.is_empty() {
                &stderr
            } else {
                &stdout_str
            };
            let code = status.code().unwrap_or(1);

            warn!(
                exit_code = code,
                model = %pid_label,
                stderr = %detail,
                "Claude Code CLI exited with error"
            );

            // Provide actionable error messages
            let message = if detail.contains("not authenticated")
                || detail.contains("auth")
                || detail.contains("login")
                || detail.contains("credentials")
            {
                format!("Claude Code CLI is not authenticated. Run: claude auth\nDetail: {detail}")
            } else if detail.contains("permission")
                || detail.contains("--dangerously-skip-permissions")
            {
                format!(
                    "Claude Code CLI requires permissions acceptance. \
                     Run: claude --dangerously-skip-permissions (once to accept)\nDetail: {detail}"
                )
            } else {
                format!("Claude Code CLI exited with code {code}: {detail}")
            };

            return Err(LlmError::Api {
                status: code as u16,
                message,
            });
        }

        info!(model = %pid_label, "Claude Code CLI subprocess completed successfully");

        let stdout = String::from_utf8_lossy(&stdout_bytes);

        // Parse the stream-json output line by line. We accumulate the final
        // text (assistant text blocks + the `result` event) AND — for
        // OBSERVABILITY — collect every tool_use block's name, so we can see
        // which skills/tools the model invoked on its own. The old flat `json`
        // output discarded this entirely (tool usage was invisible; that's why
        // usage_events.tool_calls was always 0). Final-text behaviour preserved;
        // a fallback handles any non-stream-json output (legacy CLI / fork).
        let mut text = String::new();
        let mut usage = ClaudeUsage::default();
        let mut tool_uses: Vec<String> = Vec::new();
        for line in stdout.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<ClaudeStreamEvent>(line) {
                if let Some(msg) = event.message.as_ref() {
                    for block in &msg.content {
                        match block.block_type.as_str() {
                            "text" => text.push_str(&block.text),
                            "tool_use" if !block.name.is_empty() => {
                                tool_uses.push(block.name.clone());
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(ref result) = event.result {
                    if text.is_empty() {
                        text = result.clone();
                    }
                }
                if let Some(u) = event.usage {
                    usage = u;
                }
            }
        }

        if tool_uses.is_empty() {
            info!(model = %pid_label, "Claude Code CLI invoked no tools/skills");
        } else {
            info!(
                model = %pid_label,
                count = tool_uses.len(),
                tools = %tool_uses.join(","),
                "Claude Code CLI invoked tools/skills"
            );
        }

        // Fallback: output wasn't line-delimited stream-json (legacy single
        // json object, or plain text). Preserves the previous behaviour exactly.
        if text.is_empty() {
            if let Ok(parsed) = serde_json::from_str::<ClaudeJsonOutput>(&stdout) {
                text = parsed
                    .result
                    .or(parsed.content)
                    .or(parsed.text)
                    .unwrap_or_default();
                if let Some(u) = parsed.usage {
                    usage = u;
                }
            }
            if text.is_empty() {
                text = stdout.trim().to_string();
            }
        }

        Ok(CompletionResponse {
            content: vec![ContentBlock::Text {
                text,
                provider_metadata: None,
            }],
            stop_reason: StopReason::EndTurn,
            tool_calls: Vec::new(),
            usage: TokenUsage {
                input_tokens: usage.input_tokens,
                output_tokens: usage.output_tokens,
            },
        })
    }

    async fn stream(
        &self,
        request: CompletionRequest,
        tx: tokio::sync::mpsc::Sender<StreamEvent>,
    ) -> Result<CompletionResponse, LlmError> {
        let prompt = Self::build_prompt(&request);
        let model_flag = Self::model_flag(&request.model);
        let uses_cmd = cli_uses_windows_cmd(&self.cli_path);
        if uses_cmd {
            validate_cmd_value(std::ffi::OsStr::new(
                model_flag.as_deref().unwrap_or_default(),
            ))
            .map_err(|_| {
                LlmError::Http("Subscription wrapper arguments are invalid".to_string())
            })?;
        }

        let mut cmd = build_cli_command(&self.cli_path)?;
        let sys_prompt_tempfile = request
            .system
            .as_deref()
            .map(|system_prompt| SystemPromptFile::create(system_prompt.as_bytes(), uses_cmd))
            .transpose()
            .map_err(|error| {
                warn!(error = %error, "Failed to create Claude Code system-prompt tempfile");
                LlmError::Http("Failed to prepare Claude Code system prompt".to_string())
            })?;

        // See `complete()` above for why prompt is routed via stdin instead of argv.
        let cli_args = build_cli_args(
            model_flag.as_deref(),
            sys_prompt_tempfile.as_ref().map(SystemPromptFile::path),
            self.skip_permissions,
        );
        if uses_cmd {
            validate_cmd_args(&cli_args).map_err(|_| {
                LlmError::Http("Subscription wrapper arguments are invalid".to_string())
            })?;
        }
        cmd.args(cli_args);

        Self::apply_env_filter(&mut cmd);

        // Same HOME and stdin hygiene as the non-streaming path.
        if let Some(home) = home_dir() {
            cmd.env("HOME", &home);
        }
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        debug!(cli = %self.cli_path, prompt_bytes = prompt.len(), "Spawning Claude Code CLI (streaming)");

        let mut child = cmd.spawn().map_err(|e| {
            LlmError::Http(format!(
                "Claude Code CLI not found or failed to start ({}). \
                 Install: npm install -g @anthropic-ai/claude-code && claude auth",
                e
            ))
        })?;

        // Feed prompt via stdin, then close.
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(prompt.as_bytes()).await {
                warn!(error = %e, "Failed to write prompt to Claude Code CLI stdin (streaming)");
                return Err(LlmError::Http(format!(
                    "Failed to write prompt to Claude Code CLI stdin: {e}"
                )));
            }
            drop(stdin);
        }

        // Track PID
        let pid_label = format!("{}-stream", request.model);
        if let Some(pid) = child.id() {
            self.active_pids.insert(pid_label.clone(), pid);
            debug!(pid = pid, model = %pid_label, "Claude Code CLI streaming subprocess started");
        }

        let stdout = child.stdout.take().ok_or_else(|| {
            self.active_pids.remove(&pid_label);
            LlmError::Http("No stdout from claude CLI".to_string())
        })?;

        let reader = tokio::io::BufReader::new(stdout);
        let mut lines = reader.lines();

        let mut full_text = String::new();
        let mut final_usage = TokenUsage {
            input_tokens: 0,
            output_tokens: 0,
        };

        let timeout_duration = std::time::Duration::from_secs(self.message_timeout_secs);
        let stream_result = tokio::time::timeout(timeout_duration, async {
            while let Ok(Some(line)) = lines.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }

                match serde_json::from_str::<ClaudeStreamEvent>(&line) {
                    Ok(event) => {
                        match event.r#type.as_str() {
                            "content" | "text" | "assistant" | "content_block_delta" => {
                                // Older CLI: flat `content` string.
                                // CLI ≥2.x (type=assistant): text is nested in
                                // `message.content[].text`; the flat `content`
                                // field is absent or null.
                                let chunk = event.content.clone().unwrap_or_default();
                                let nested: String = event
                                    .message
                                    .as_ref()
                                    .map(|msg| {
                                        msg.content
                                            .iter()
                                            .filter(|b| b.block_type == "text")
                                            .map(|b| b.text.as_str())
                                            .collect::<Vec<_>>()
                                            .join("")
                                    })
                                    .unwrap_or_default();
                                let text_chunk = if !chunk.is_empty() { chunk } else { nested };
                                if !text_chunk.is_empty() {
                                    full_text.push_str(&text_chunk);
                                    let _ =
                                        tx.send(StreamEvent::TextDelta { text: text_chunk }).await;
                                }
                            }
                            "result" | "done" | "complete" => {
                                if let Some(ref result) = event.result {
                                    if full_text.is_empty() {
                                        full_text = result.clone();
                                        let _ = tx
                                            .send(StreamEvent::TextDelta {
                                                text: result.clone(),
                                            })
                                            .await;
                                    }
                                }
                                if let Some(usage) = event.usage {
                                    final_usage = TokenUsage {
                                        input_tokens: usage.input_tokens,
                                        output_tokens: usage.output_tokens,
                                    };
                                }
                            }
                            _ => {
                                // Unknown event type — try content field as fallback
                                if let Some(ref content) = event.content {
                                    full_text.push_str(content);
                                    let _ = tx
                                        .send(StreamEvent::TextDelta {
                                            text: content.clone(),
                                        })
                                        .await;
                                } else if is_plain_json_answer(&event) {
                                    // A wrapper may print the model's answer as plain text.
                                    // When that answer is itself a one-line JSON object
                                    // (an agent told to reply with JSON), it parses as an
                                    // event with no known field and was dropped: the
                                    // response looked empty and the loop retried.
                                    if !full_text.is_empty() {
                                        full_text.push('\n');
                                    }
                                    full_text.push_str(&line);
                                    let _ = tx.send(StreamEvent::TextDelta { text: line }).await;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        // Not valid JSON — treat as raw text
                        warn!(line = %line, error = %e, "Non-JSON line from Claude CLI");
                        full_text.push_str(&line);
                        let _ = tx.send(StreamEvent::TextDelta { text: line }).await;
                    }
                }
            }
        })
        .await;

        // Clear PID tracking
        self.active_pids.remove(&pid_label);

        if stream_result.is_err() {
            warn!(
                timeout_secs = self.message_timeout_secs,
                model = %pid_label,
                "Claude Code CLI streaming subprocess timed out, killing process"
            );
            let _ = child.kill().await;
            return Err(LlmError::Http(format!(
                "Claude Code CLI streaming subprocess timed out after {}s — process killed",
                self.message_timeout_secs
            )));
        }

        // Wait for process to finish
        let status = child
            .wait()
            .await
            .map_err(|e| LlmError::Http(format!("Claude CLI wait failed: {e}")))?;

        if !status.success() {
            let code = status.code().unwrap_or(1);
            // Read stderr for diagnostic info
            let stderr_text = if let Some(mut err) = child.stderr.take() {
                let mut buf = Vec::new();
                let _ = err.read_to_end(&mut buf).await;
                String::from_utf8_lossy(&buf).trim().to_string()
            } else {
                String::new()
            };
            warn!(
                exit_code = code,
                model = %pid_label,
                stderr = %stderr_text,
                "Claude Code CLI streaming subprocess exited with error"
            );
            return Err(LlmError::Api {
                status: code as u16,
                message: format!(
                    "Claude Code CLI streaming exited with code {code}: {}",
                    if stderr_text.is_empty() {
                        "no stderr"
                    } else {
                        &stderr_text
                    }
                ),
            });
        }

        let _ = tx
            .send(StreamEvent::ContentComplete {
                stop_reason: StopReason::EndTurn,
                usage: final_usage,
            })
            .await;

        Ok(CompletionResponse {
            content: vec![ContentBlock::Text {
                text: full_text,
                provider_metadata: None,
            }],
            stop_reason: StopReason::EndTurn,
            tool_calls: Vec::new(),
            usage: final_usage,
        })
    }
}

/// Check if the Claude Code CLI is available.
pub fn claude_code_available() -> bool {
    ClaudeCodeDriver::detect().is_some() || claude_credentials_exist()
}

/// Check if Claude credentials file exists.
///
/// Different Claude CLI versions store credentials at different paths:
/// - `~/.claude/.credentials.json` (older versions)
/// - `~/.claude/credentials.json` (newer versions)
fn claude_credentials_exist() -> bool {
    if let Some(home) = home_dir() {
        let claude_dir = home.join(".claude");
        claude_dir.join(".credentials.json").exists()
            || claude_dir.join("credentials.json").exists()
    } else {
        false
    }
}

/// Cross-platform home directory.
fn home_dir() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var("USERPROFILE")
            .ok()
            .map(std::path::PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var("HOME").ok().map(std::path::PathBuf::from)
    }
}

#[cfg(test)]
mod plain_json_answer_tests {
    use super::{is_plain_json_answer, ClaudeStreamEvent};

    fn parse(line: &str) -> ClaudeStreamEvent {
        serde_json::from_str(line).expect("valid json")
    }

    #[test]
    fn a_json_answer_without_event_fields_is_text() {
        assert!(is_plain_json_answer(&parse(r#"{"aktion":"fertig","ergebnis":"ok"}"#)));
    }

    #[test]
    fn real_cli_events_are_not_text() {
        assert!(!is_plain_json_answer(&parse(r#"{"type":"result","result":"ok"}"#)));
        assert!(!is_plain_json_answer(&parse(r#"{"type":"system","subtype":"init"}"#)));
        assert!(!is_plain_json_answer(&parse(r#"{"result":"ok"}"#)));
        assert!(!is_plain_json_answer(&parse(r#"{"usage":{"input_tokens":3}}"#)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    fn subscription_test_request() -> CompletionRequest {
        use openfang_types::message::{Message, MessageContent};

        CompletionRequest {
            model: "claude-code/sonnet".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::text("local producer gate test"),
                ..Default::default()
            }],
            tools: vec![],
            max_tokens: 32,
            temperature: 0.0,
            system: Some("non-secret system fixture".to_string()),
            thinking: None,
        }
    }

    #[cfg(windows)]
    #[test]
    fn cmd_gate_behavior_child() {
        let Some(mode) = std::env::var_os("OPENFANG_CMD_GATE_CHILD") else {
            return;
        };
        let marker = std::path::PathBuf::from(
            std::env::var_os("OPENFANG_CMD_GATE_MARKER").expect("child marker path"),
        );
        let driver = ClaudeCodeDriver::with_timeout(
            Some("openfang_claude_subscription_wrapper.cmd".to_string()),
            true,
            5,
        );
        let mut request = subscription_test_request();
        if mode == "model" {
            request.model = "claude-code/sonnet&echo injected".to_string();
        }
        let result = tokio_test::block_on(driver.complete(request));

        match mode.to_str() {
            Some("temp") | Some("model") => {
                assert!(result.is_err());
                assert!(
                    !marker.exists(),
                    "unsafe value must fail before wrapper spawn"
                );
            }
            Some("safe") => assert_eq!(result.unwrap().text(), "SAFE_OK"),
            _ => panic!("invalid child mode"),
        }
    }

    #[cfg(windows)]
    fn run_cmd_gate_child(
        root: &std::path::Path,
        wrapper_dir: &std::path::Path,
        temp_dir: &std::path::Path,
        marker: &std::path::Path,
        mode: &str,
    ) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("drivers::claude_code::tests::cmd_gate_behavior_child")
            .arg("--nocapture")
            .current_dir(root)
            .env("VIBEMIND_SUBSCRIPTION_WRAPPER_DIR", wrapper_dir)
            .env("TEMP", temp_dir)
            .env("TMP", temp_dir)
            .env("OPENFANG_CMD_GATE_CHILD", mode)
            .env("OPENFANG_CMD_GATE_MARKER", marker)
            .status()
            .unwrap();
        assert!(status.success(), "isolated cmd gate child failed");
    }

    #[cfg(windows)]
    #[test]
    fn test_cmd_wrapper_rejects_injected_temp_before_spawn_and_allows_safe_spaces_unicode() {
        let root = tempfile::tempdir().unwrap();
        let wrapper_dir = root.path().join("trusted wrappers ü space");
        std::fs::create_dir(&wrapper_dir).unwrap();
        let wrapper = wrapper_dir.join("openfang_claude_subscription_wrapper.cmd");
        std::fs::write(
            &wrapper,
            "@echo off\r\necho {\"type\":\"result\",\"result\":\"SAFE_OK\"}\r\n",
        )
        .unwrap();
        let marker_name = format!("openfang-cmd-marker-{}.tmp", uuid::Uuid::new_v4());
        let marker = root.path().join(&marker_name);
        let injected_temp = root.path().join(format!("unsafe&copy NUL {marker_name}&"));
        std::fs::create_dir(&injected_temp).unwrap();
        run_cmd_gate_child(root.path(), &wrapper_dir, &injected_temp, &marker, "temp");

        let safe_temp = root.path().join("safe temp ü space");
        std::fs::create_dir(&safe_temp).unwrap();
        let spawned_marker = root.path().join("model-spawned.tmp");
        std::fs::write(
            &wrapper,
            format!(
                "@echo off\r\necho spawned>\"{}\"\r\n",
                spawned_marker.display()
            ),
        )
        .unwrap();
        run_cmd_gate_child(
            root.path(),
            &wrapper_dir,
            &safe_temp,
            &spawned_marker,
            "model",
        );

        std::fs::write(
            &wrapper,
            "@echo off\r\necho {\"type\":\"result\",\"result\":\"SAFE_OK\"}\r\n",
        )
        .unwrap();
        run_cmd_gate_child(
            root.path(),
            &wrapper_dir,
            &safe_temp,
            &spawned_marker,
            "safe",
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_cmd_argument_gate_rejects_shell_and_control_hazards() {
        for hazard in [
            "&", "|", "<", ">", "^", "%", "!", "(", ")", "\r", "\n", "\t", "\"",
        ] {
            let candidate = format!("safe{hazard}unsafe");
            assert!(
                validate_cmd_value(std::ffi::OsStr::new(&candidate)).is_err(),
                "hazard must be rejected"
            );
        }
        assert!(validate_cmd_value(std::ffi::OsStr::new(r"C:\safe path ü\name=value.txt")).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn test_cmd_wrapper_path_rejects_metacharacters_before_command_build() {
        let root = tempfile::tempdir().unwrap();
        let unsafe_directory = root.path().join("unsafe&wrapper");
        std::fs::create_dir(&unsafe_directory).unwrap();
        let wrapper = unsafe_directory.join("openfang_claude_subscription_wrapper.cmd");
        std::fs::write(&wrapper, "@echo must-not-run").unwrap();
        let resolved = wrapper.canonicalize().unwrap();

        assert!(build_cli_command_for_path(
            "openfang_claude_subscription_wrapper.cmd",
            Some(&resolved)
        )
        .is_err());
    }

    #[test]
    fn test_system_prompt_file_is_removed_when_owner_drops() {
        let path = {
            let prompt_file = SystemPromptFile::create(b"subscription system sentinel", false)
                .expect("create system prompt tempfile");
            let path = prompt_file.path().to_path_buf();
            assert!(path.is_file());
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                "subscription system sentinel"
            );
            path
        };

        assert!(
            !path.exists(),
            "system prompt tempfile must not leak after drop"
        );
    }

    #[test]
    fn test_system_prompt_files_use_unique_uuid_names_and_owner_scoped_cleanup() {
        let first =
            SystemPromptFile::create(b"first prompt", false).expect("create first prompt file");
        let second =
            SystemPromptFile::create(b"second prompt", false).expect("create second prompt file");
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();

        assert_ne!(first_path, second_path);
        for path in [&first_path, &second_path] {
            let filename = path.file_name().and_then(|name| name.to_str()).unwrap();
            let uuid = filename
                .strip_prefix("openfang-sysprompt-")
                .and_then(|name| name.strip_suffix(".txt"))
                .expect("random prompt filename");
            uuid::Uuid::parse_str(uuid).expect("UUID prompt filename");
        }

        drop(first);
        assert!(
            !first_path.exists(),
            "first owner removes only its own tempfile"
        );
        assert!(
            second_path.exists(),
            "second owner tempfile remains available"
        );
        drop(second);
        assert!(!second_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_system_prompt_file_has_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let prompt_file =
            SystemPromptFile::create(b"private prompt", false).expect("create prompt file");
        let mode = std::fs::metadata(prompt_file.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn test_custom_wrapper_argv_preserves_system_prompt_file_abi() {
        let model = ClaudeCodeDriver::model_flag("claude-code/sonnet");
        let args = build_cli_args(
            model.as_deref(),
            Some(std::path::Path::new("C:/temp/openfang-sysprompt.txt")),
            true,
        );

        assert_eq!(
            args,
            [
                "-p",
                "--input-format",
                "text",
                "--output-format",
                "stream-json",
                "--verbose",
                "--system-prompt-file",
                "C:/temp/openfang-sysprompt.txt",
                "--dangerously-skip-permissions",
                "--model",
                "sonnet",
            ]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
        );
        assert!(!args
            .iter()
            .any(|arg| arg.contains("subscription system sentinel")));
    }

    #[test]
    fn test_subscription_wrappers_resolve_only_from_trusted_absolute_directory() {
        let trusted = tempfile::tempdir().unwrap();
        let malicious = tempfile::tempdir().unwrap();
        for name in [
            "openfang_opencode_wrapper.cmd",
            "openfang_claude_subscription_wrapper.cmd",
        ] {
            let trusted_wrapper = trusted.path().join(name);
            let malicious_wrapper = malicious.path().join(name);
            std::fs::write(&trusted_wrapper, "@echo trusted").unwrap();
            std::fs::write(&malicious_wrapper, "@echo malicious").unwrap();

            let resolved = resolve_subscription_wrapper(name, Some(trusted.path())).unwrap();
            assert_eq!(resolved, trusted_wrapper.canonicalize().unwrap());
            assert_ne!(resolved, malicious_wrapper.canonicalize().unwrap());
        }
    }

    #[test]
    fn test_subscription_wrapper_resolution_rejects_missing_relative_nonexistent_and_escape_paths()
    {
        let trusted = tempfile::tempdir().unwrap();
        assert!(resolve_subscription_wrapper("openfang_opencode_wrapper.cmd", None).is_err());
        assert!(resolve_subscription_wrapper(
            "openfang_opencode_wrapper.cmd",
            Some(std::path::Path::new("relative/scripts")),
        )
        .is_err());
        assert!(resolve_subscription_wrapper(
            "openfang_opencode_wrapper.cmd",
            Some(trusted.path())
        )
        .is_err());

        let outside = tempfile::NamedTempFile::new().unwrap();
        let escaped = trusted.path().join("openfang_opencode_wrapper.cmd");
        #[cfg(windows)]
        std::os::windows::fs::symlink_file(outside.path(), &escaped).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), &escaped).unwrap();
        assert!(resolve_subscription_wrapper(
            "openfang_opencode_wrapper.cmd",
            Some(trusted.path())
        )
        .is_err());
    }

    #[cfg(windows)]
    #[test]
    fn test_trusted_wrapper_command_uses_resolved_os_path_not_bare_name() {
        let trusted = tempfile::tempdir().unwrap();
        let wrapper = trusted.path().join("openfang_opencode_wrapper.cmd");
        std::fs::write(&wrapper, "@echo trusted").unwrap();
        let resolved = wrapper.canonicalize().unwrap();

        let command =
            build_cli_command_for_path("openfang_opencode_wrapper.cmd", Some(&resolved)).unwrap();
        let args = command.as_std().get_args().collect::<Vec<_>>();
        assert_eq!(
            args,
            vec![
                std::ffi::OsStr::new("/D"),
                std::ffi::OsStr::new("/C"),
                std::ffi::OsStr::new("call"),
                wrapper.as_os_str(),
            ]
        );
        assert!(!args.contains(&std::ffi::OsStr::new("openfang_opencode_wrapper.cmd")));
    }

    #[cfg(windows)]
    #[test]
    fn test_trusted_wrapper_command_removes_extended_length_prefix_before_cmd() {
        let trusted = tempfile::tempdir().unwrap();
        let wrapper = trusted.path().join("openfang_opencode_wrapper.cmd");
        std::fs::write(&wrapper, "@echo trusted").unwrap();
        let resolved = wrapper.canonicalize().unwrap();

        let command =
            build_cli_command_for_path("openfang_opencode_wrapper.cmd", Some(&resolved)).unwrap();
        let args = command.as_std().get_args().collect::<Vec<_>>();

        assert_eq!(args[3], wrapper.as_os_str());
    }

    #[cfg(windows)]
    #[test]
    fn test_path_for_cmd_converts_extended_unc_path() {
        let extended = std::path::Path::new(r"\\?\UNC\server\share\openfang_opencode_wrapper.cmd");

        assert_eq!(
            normalized_extended_path_for_cmd(extended).unwrap(),
            std::path::Path::new(r"\\server\share\openfang_opencode_wrapper.cmd")
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_path_for_cmd_rejects_unsupported_extended_volume_path() {
        let extended = std::path::Path::new(
            r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\openfang_opencode_wrapper.cmd",
        );

        assert!(path_for_cmd(extended).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn test_normalized_extended_path_for_cmd_rejects_non_ascii_drive_letter() {
        let extended = std::path::Path::new(r"\\?\Ń:\openfang_opencode_wrapper.cmd");

        assert!(normalized_extended_path_for_cmd(extended).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn test_path_for_cmd_rejects_trailing_dot_alias_to_different_file() {
        let trusted = tempfile::tempdir().unwrap();
        let normal_wrapper = trusted.path().join("openfang_opencode_wrapper.cmd");
        std::fs::write(&normal_wrapper, "@echo normal").unwrap();
        let canonical_directory = trusted.path().canonicalize().unwrap();
        let trailing_dot_wrapper = canonical_directory.join("openfang_opencode_wrapper.cmd.");
        std::fs::write(&trailing_dot_wrapper, "@echo trailing dot").unwrap();
        let canonical_trailing_dot_wrapper = trailing_dot_wrapper.canonicalize().unwrap();

        let normalized_alias =
            normalized_extended_path_for_cmd(&canonical_trailing_dot_wrapper).unwrap();
        assert_eq!(
            normalized_alias.canonicalize().unwrap(),
            normal_wrapper.canonicalize().unwrap()
        );
        assert_ne!(
            normalized_alias.canonicalize().unwrap(),
            canonical_trailing_dot_wrapper
        );
        let result = path_for_cmd(&canonical_trailing_dot_wrapper);
        std::fs::remove_file(&trailing_dot_wrapper).unwrap();

        assert!(result.is_err());
    }

    #[test]
    fn test_build_prompt_simple() {
        use openfang_types::message::{Message, MessageContent};

        let request = CompletionRequest {
            model: "claude-code/sonnet".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::text("Hello"),
                ..Default::default()
            }],
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.7,
            system: Some("You are helpful.".to_string()),
            thinking: None,
        };

        let prompt = ClaudeCodeDriver::build_prompt(&request);
        assert!(!prompt.contains("[System]"));
        assert!(!prompt.contains("You are helpful."));
        assert!(prompt.contains("[User]"));
        assert!(prompt.contains("Hello"));
    }

    fn image_request() -> CompletionRequest {
        use openfang_types::message::{ContentBlock, Message, MessageContent};
        CompletionRequest {
            model: "claude-code/sonnet".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "grade this drawing".to_string(),
                        provider_metadata: None,
                    },
                    ContentBlock::Image {
                        media_type: "image/png".to_string(),
                        data: "iVBORw0KGgo=".to_string(),
                    },
                ]),
                ..Default::default()
            }],
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.0,
            system: None,
            thinking: None,
        }
    }

    #[test]
    fn test_text_request_keeps_the_text_stdin_path() {
        let mut request = image_request();
        request.messages[0].content = MessageContent::Text("plain".to_string());
        let (payload, format) = ClaudeCodeDriver::stdin_payload(&request);
        assert_eq!(format, "text");
        assert_eq!(payload, ClaudeCodeDriver::build_prompt(&request));
    }

    #[test]
    fn test_image_request_sends_one_stream_json_user_message() {
        // The subscription wrapper validates exactly this shape and lets the CLI
        // see the image; the text-only path rendered it as "not viewable".
        let (payload, format) = ClaudeCodeDriver::stdin_payload(&image_request());
        assert_eq!(format, "stream-json");
        assert!(!payload.contains('\n'), "one line");
        let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(value["type"], "user");
        assert_eq!(value["message"]["role"], "user");
        let content = value["message"]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "text");
        assert!(content[0]["text"].as_str().unwrap().contains("grade this drawing"));
        assert!(!content[0]["text"].as_str().unwrap().contains("[attachment"));
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["source"]["type"], "base64");
        assert_eq!(content[1]["source"]["media_type"], "image/png");
        assert_eq!(content[1]["source"]["data"], "iVBORw0KGgo=");
    }

    #[test]
    fn test_cli_args_carry_the_input_format() {
        let args = build_cli_args_with_input(Some("sonnet"), None, false, "stream-json");
        let at = args.iter().position(|a| a == "--input-format").unwrap();
        assert_eq!(args[at + 1], "stream-json");
        assert_eq!(build_cli_args(Some("sonnet"), None, false), build_cli_args_with_input(Some("sonnet"), None, false, "text"));
    }

    #[test]
    fn test_build_prompt_renders_image_attachment_marker() {
        use openfang_types::message::{ContentBlock, Message, MessageContent};

        // ~12 KB of base64 — decoded ~9 KB.
        let fake_b64 = "A".repeat(12 * 1024);
        let request = CompletionRequest {
            model: "claude-code/sonnet".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "what's in this?".to_string(),
                        provider_metadata: None,
                    },
                    ContentBlock::Image {
                        media_type: "image/png".to_string(),
                        data: fake_b64,
                    },
                ]),
                ..Default::default()
            }],
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.7,
            system: None,
            thinking: None,
        };

        let prompt = ClaudeCodeDriver::build_prompt(&request);
        assert!(prompt.contains("what's in this?"), "text preserved");
        assert!(
            prompt.contains("[attachment: image/png image"),
            "image rendered as synthetic attachment marker, got: {prompt}"
        );
        assert!(
            prompt.contains("not viewable on this provider"),
            "marker explains the limitation, got: {prompt}"
        );
    }

    #[test]
    fn test_build_prompt_image_only_still_emits_marker() {
        use openfang_types::message::{ContentBlock, Message, MessageContent};

        let request = CompletionRequest {
            model: "claude-code/sonnet".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Blocks(vec![ContentBlock::Image {
                    media_type: "image/jpeg".to_string(),
                    data: "Zm9v".to_string(),
                }]),
                ..Default::default()
            }],
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.7,
            system: None,
            thinking: None,
        };

        let prompt = ClaudeCodeDriver::build_prompt(&request);
        assert!(
            prompt.contains("[User]"),
            "user role label emitted even with image-only content, got: {prompt}"
        );
        assert!(
            prompt.contains("[attachment: image/jpeg image"),
            "bare image renders marker, got: {prompt}"
        );
    }

    #[test]
    fn test_model_flag_mapping() {
        assert_eq!(
            ClaudeCodeDriver::model_flag("claude-code/opus"),
            Some("opus".to_string())
        );
        assert_eq!(
            ClaudeCodeDriver::model_flag("claude-code/sonnet"),
            Some("sonnet".to_string())
        );
        assert_eq!(
            ClaudeCodeDriver::model_flag("claude-code/haiku"),
            Some("haiku".to_string())
        );
        assert_eq!(
            ClaudeCodeDriver::model_flag("custom-model"),
            Some("custom-model".to_string())
        );
    }

    #[test]
    fn test_new_defaults_to_claude() {
        let driver = ClaudeCodeDriver::new(None, true);
        assert_eq!(driver.cli_path, "claude");
        assert_eq!(driver.message_timeout_secs, DEFAULT_MESSAGE_TIMEOUT_SECS);
        assert!(driver.active_pids().is_empty());
    }

    #[test]
    fn test_new_with_custom_path() {
        let driver = ClaudeCodeDriver::new(Some("/usr/local/bin/claude".to_string()), true);
        assert_eq!(driver.cli_path, "/usr/local/bin/claude");
    }

    #[test]
    fn test_new_with_empty_path() {
        let driver = ClaudeCodeDriver::new(Some(String::new()), true);
        assert_eq!(driver.cli_path, "claude");
    }

    #[test]
    fn test_with_timeout() {
        let driver = ClaudeCodeDriver::with_timeout(None, true, 600);
        assert_eq!(driver.message_timeout_secs, 600);
        assert_eq!(driver.cli_path, "claude");
    }

    #[test]
    fn test_pid_map_shared() {
        let driver = ClaudeCodeDriver::new(None, true);
        let map = driver.pid_map();
        map.insert("test-agent".to_string(), 12345);
        assert_eq!(driver.active_pids().len(), 1);
        assert_eq!(driver.active_pids()[0], ("test-agent".to_string(), 12345));
    }

    #[test]
    fn test_sensitive_env_list_coverage() {
        // Ensure all major provider keys are in the strip list
        assert!(SENSITIVE_ENV_EXACT.contains(&"OPENAI_API_KEY"));
        assert!(SENSITIVE_ENV_EXACT.contains(&"ANTHROPIC_API_KEY"));
        assert!(SENSITIVE_ENV_EXACT.contains(&"GEMINI_API_KEY"));
        assert!(SENSITIVE_ENV_EXACT.contains(&"GROQ_API_KEY"));
        assert!(SENSITIVE_ENV_EXACT.contains(&"DEEPSEEK_API_KEY"));
    }
}
