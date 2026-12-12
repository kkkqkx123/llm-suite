use crate::error::LlmResult;
use llm_suite_types::llm::{
    LlmFormat, LlmProfile, LlmRequest, LlmResult as LlmResponseType, MessageStreamEvent,
};
use llm_suite_types::tool::Tool;
use std::sync::Arc;

pub mod anthropic;
pub mod gemini_native;
pub mod helpers;
pub mod openai_chat;
pub mod openai_response;
// Public so the facade can re-export the shared URL and auth primitives.
pub mod shared;

pub use anthropic::AnthropicCodec;
pub use gemini_native::GeminiNativeCodec;
pub use openai_chat::OpenaiChatCodec;
pub use openai_response::ws::WsFrame;
pub use openai_response::OpenaiResponseCodec;

/// Wire protocol codec with three responsibility bands:
/// - core encoding (required): `build_request`, `parse_response`,
///   `parse_stream_chunk_events`;
/// - tool protocol companion (required): `convert_tools`, `parse_tool_calls`;
/// - optional extensions: count-tokens (`build_count_tokens_request`,
///   `parse_count_tokens_response`) and the WebSocket surface
///   (`build_ws_body`, `ws_endpoint`, `parse_ws_frame`), all with default
///   implementations.
///
/// New capabilities must follow the optional-extension band with defaults
/// instead of widening the required surface.
pub trait LlmCodec: Send + Sync {
    fn build_request(
        &self,
        request: &LlmRequest,
        profile: &LlmProfile,
    ) -> LlmResult<reqwest::Request>;
    /// Parse a non-streaming response. `request` carries the effective tool
    /// call protocol so the codec can route to text-mode parsing when needed.
    fn parse_response(&self, body: &str, request: &LlmRequest) -> LlmResult<LlmResponseType>;
    /// Parse one SSE chunk into the logical events it carries.
    ///
    /// A single wire chunk can pack several events (Gemini parts plus
    /// `finishReason`, a trailing `usageMetadata`, an Anthropic `message_delta`
    /// carrying both usage and the stop reason). The whole list is returned
    /// so no event is ever dropped.
    fn parse_stream_chunk_events(&self, _data: &str) -> LlmResult<Vec<MessageStreamEvent>> {
        Ok(Vec::new())
    }
    fn convert_tools(&self, tools: &[Tool]) -> LlmResult<Vec<serde_json::Value>>;
    fn parse_tool_calls(
        &self,
        result: &LlmResponseType,
    ) -> Vec<llm_suite_types::message::LlmToolCall>;

    /// Build a count-tokens request. Returns `Ok(None)` when the format
    /// does not support a token counting API (the caller falls back to
    /// an estimate). Default implementation returns `None`.
    ///
    /// Format support: Anthropic (`POST /messages/count_tokens`), OpenAI
    /// Responses (`POST /responses/input_tokens`) and Gemini native
    /// (`POST /models/*:countTokens`) expose a counting API. OpenAI Chat
    /// Completions and custom OpenAI-compatible formats have no counting
    /// endpoint and keep the default `None`.
    fn build_count_tokens_request(
        &self,
        _request: &LlmRequest,
        _profile: &LlmProfile,
    ) -> LlmResult<Option<reqwest::Request>> {
        Ok(None)
    }

    /// Parse a count-tokens response body into input tokens. Default reads
    /// `input_tokens` (Anthropic and OpenAI Responses shape); formats
    /// with a different shape (Gemini `totalTokens`) override it.
    fn parse_count_tokens_response(&self, body: &serde_json::Value) -> LlmResult<u32> {
        Ok(body
            .get("input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32)
    }

    /// Build the WebSocket `response.create` payload for this request.
    ///
    /// Default fails with `ConfigError`: a format without a WebSocket
    /// transport must say so loudly rather than silently produce an HTTP
    /// body that the socket would reject.
    fn build_ws_body(
        &self,
        _request: &LlmRequest,
        _profile: &LlmProfile,
    ) -> LlmResult<serde_json::Value> {
        Err(crate::error::LlmError::ConfigError(
            "this format has no WebSocket transport".to_string(),
        ))
    }

    /// Derive the `ws(s)://` endpoint of this profile.
    ///
    /// The default is format-agnostic (scheme swap plus `/responses`); codecs
    /// that know a different socket path override it. A codec with no
    /// WebSocket transport at all still resolves an endpoint, because the
    /// transport decision is made from `LlmProfile::ws`, not from here.
    fn ws_endpoint(&self, profile: &LlmProfile) -> LlmResult<String> {
        let base_url = profile.base_url.as_deref().ok_or_else(|| {
            crate::error::LlmError::ConfigError(format!(
                "Profile '{}' has no base_url; cannot derive a WebSocket endpoint",
                profile.id
            ))
        })?;
        let http_url = shared::endpoint_url(base_url, "responses");
        let (scheme, rest) = http_url.split_once("://").ok_or_else(|| {
            crate::error::LlmError::ConfigError(format!(
                "base_url '{base_url}' is not an absolute URL"
            ))
        })?;
        let ws_scheme = match scheme.to_ascii_lowercase().as_str() {
            "https" | "wss" => "wss",
            "http" | "ws" => "ws",
            other => {
                return Err(crate::error::LlmError::ConfigError(format!(
                    "base_url scheme '{other}' has no WebSocket equivalent"
                )))
            }
        };
        Ok(format!("{ws_scheme}://{rest}"))
    }

    /// Parse one WebSocket server frame. Default `None` means "this format
    /// has no socket transport"; the WS client only reaches this method after
    /// `build_ws_body` succeeded, so the two cannot disagree in practice.
    fn parse_ws_frame(&self, _data: &str) -> LlmResult<Option<WsFrame>> {
        Ok(None)
    }

    /// Build a context-compaction request (`POST /responses/compact`).    ///
    /// Compaction is an HTTP call even for WebSocket profiles: the socket
    /// protocol has no compact event. The response is a *compacted input
    /// window*, not a response id, so the caller starts a fresh socket chain
    /// with that window as `input`. Default `None` = no compaction endpoint.
    fn build_compact_request(
        &self,
        _request: &LlmRequest,
        _profile: &LlmProfile,
    ) -> LlmResult<Option<reqwest::Request>> {
        Ok(None)
    }

    /// Parse the authoritative `response` object of a terminal WebSocket
    /// frame.
    ///
    /// The socket does not guarantee every setup event an SSE stream sends, so
    /// the accumulated view can miss a tool call's name or an entire text
    /// block. This hook lets the transport reconcile against the truth at the
    /// end of the turn instead of silently returning a corrupt snapshot.
    /// Default `None`: the format has no socket transport to reconcile.
    fn parse_terminal_snapshot(
        &self,
        _snapshot: &serde_json::Value,
        _request: &LlmRequest,
    ) -> LlmResult<Option<LlmResponseType>> {
        Ok(None)
    }
}

/// Create the codec for a built-in format. Custom formats are not
/// handled here: they are resolved through `CodecRegistry` and yield
/// `UnsupportedFormat` when passed to this factory.
pub fn create_codec(format: &LlmFormat) -> LlmResult<Arc<dyn LlmCodec>> {
    match format {
        LlmFormat::OpenaiChat => Ok(Arc::new(OpenaiChatCodec::new())),
        LlmFormat::OpenaiResponse => Ok(Arc::new(OpenaiResponseCodec::new())),
        LlmFormat::Anthropic => Ok(Arc::new(AnthropicCodec::new())),
        LlmFormat::GeminiNative => Ok(Arc::new(GeminiNativeCodec::new())),
        LlmFormat::Custom(_) => Err(crate::error::LlmError::UnsupportedFormat(format.clone())),
    }
}
