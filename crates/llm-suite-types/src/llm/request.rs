use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeadLoopDetectionConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Character-length checkpoints at which detection runs
    /// (default: [500, 1000, 2000]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoints: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub short_sequence_window: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_repeat_unit_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_repeat_count: Option<u32>,
    /// Minimum number of consecutive equal elements (paragraphs / normalized
    /// lines) that must repeat to be flagged as a loop (default: 6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_period_elements: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_period_length: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallProtocolViolationPolicy {
    Ignore,
    Warn,
    Fail,
    AutoConvert,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LlmRequest {
    pub profile_id: String,
    pub messages: Vec<super::super::message::Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation: Option<super::generation::LlmGenerationParams>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<super::super::tool::Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_protocol: Option<super::ToolCallProtocol>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locked_tool_call_protocol: Option<super::tool_call_protocol::ToolCallProtocolConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub violation_policy: Option<ToolCallProtocolViolationPolicy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dead_loop_detection: Option<DeadLoopDetectionConfig>,
    /// Set by the gateway when a locked tool call protocol conflict was resolved
    /// via the `auto_convert` policy; observed by codecs for observability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protocol_auto_converted: Option<bool>,
    /// Per-request wall-clock bound in milliseconds for the gateway call
    /// (covers the full transport retry chain of one generate). Callers
    /// derive it from node/agent execution config; absent means the client
    /// falls back to the profile-level per-attempt timeout only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// Per-request prompt-caching override (currently honored by the
    /// Anthropic codec). When present it wins over `LlmProfile.prompt_caching`,
    /// including explicitly disabling caching for a caching profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_caching: Option<super::profile::LlmRequestCaching>,
    /// Per-request token-estimation override. Local-only: used by
    /// context-budget/compression estimates and provider count-tokens
    /// fallbacks, never serialized to the provider request.
    #[serde(default, skip_serializing)]
    pub token_estimation: Option<super::TokenEstimationConfig>,
    /// Gemini-native `cachedContent` resource name (e.g.
    /// `"cachedContents/abc123"`) referencing a pre-built context cache.
    /// Honored by the Gemini native codec; ignored by other codecs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_content: Option<String>,
    /// Per-request retry budget override. Wins over `LlmProfile.max_retries`
    /// for this call only; absent keeps the profile default (3). Consumed by
    /// the client retry policy, so no codec change is needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retries: Option<u32>,
    /// Per-request retry base delay in milliseconds. Wins over
    /// `LlmProfile.retry_delay` for this call only; absent keeps the profile
    /// default (1000ms). Consumed by the client retry policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_delay_ms: Option<u64>,
    /// Per-request extra HTTP headers merged after the codec-built request
    /// (codec auth/profile/identity headers first). Wins per header name for
    /// this call only; non-string JSON values are rendered as empty strings
    /// mirroring profile header handling. Consumed by the client, so the
    /// codec trait stays unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_headers: Option<crate::Metadata>,
    /// WebSocket conversation linkage (`previous_response_id` / `stream_id` /
    /// `store` / `generate`). Ignored by every HTTP path, so a host may set it
    /// unconditionally on requests that can route either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation: Option<super::transport::WsConversation>,
}
