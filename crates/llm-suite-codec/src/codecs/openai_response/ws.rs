//! WebSocket transport for the Responses API: body assembly, endpoint
//! derivation and frame parsing.
//!
//! The socket carries the *same* server events as the SSE stream, so frame
//! parsing delegates to [`super::stream::parse_stream_events`] instead of
//! growing a second parser. What this module adds on top is the three things
//! the SSE path never needs:
//!
//! - the WS-only request fields (`stream_id`, `previous_response_id`,
//!   `store`, `generate`) and the removal of the HTTP-only ones (`stream`,
//!   `background`), because `POST /responses` rejects unknown fields;
//! - the `ws(s)://` endpoint, derived from `base_url` the way the reference
//!   implementation does it;
//! - error-frame classification, so `previous_response_not_found` and the two
//!   WebSocket limit errors stay distinguishable (the SSE path collapses every
//!   error payload into its `message` string).

use llm_suite_types::llm::{LlmProfile, LlmRequest, MessageStreamEvent};

use crate::error::{LlmError, LlmResult};

/// What one server frame means to the stream adapter.
#[derive(Debug, Default)]
pub struct WsFrame {
    /// Events for the accumulator, already in the order the codec produced.
    pub events: Vec<MessageStreamEvent>,
    /// The frame ends the turn (`response.completed` / `.incomplete` /
    /// `.failed`).
    pub terminal: bool,
    /// `response` object of a terminal frame, used for reconciliation: it is
    /// the authoritative view of the output and may carry fields the
    /// incremental events never mentioned.
    pub snapshot: Option<serde_json::Value>,
    /// Response id announced by the frame (`response.created` or a terminal
    /// frame). Needed to cancel server-side and to chain the next turn.
    pub response_id: Option<String>,
    /// Lane the frame belongs to. Absent for frames on the implicit default
    /// channel (the server omits `stream_id` there).
    pub stream_id: Option<String>,
    /// Classified request-level error. The adapter turns this into a stream
    /// error so a caller can distinguish "the chain is gone" from "the
    /// connection died".
    pub error: Option<LlmError>,
}

impl WsFrame {
    /// True when the frame carries nothing the caller needs to see.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty() && self.error.is_none()
    }
}

/// Build the `response.create` payload body for the WebSocket transport.
///
/// Shares the whole common body with the HTTP path and then diverges in both
/// directions: the WS-only fields are added, the HTTP-only ones are stripped.
/// `type` and `stream_id` are *not* set here — the connection stamps them from
/// the lane it actually allocated, which may differ from the requested one
/// when the pool picks a free lane.
pub fn build_ws_body(request: &LlmRequest, profile: &LlmProfile) -> LlmResult<serde_json::Value> {
    let mut body = super::request::build_common_body(request, profile)?;

    // The socket payload mirrors a create request but must not carry
    // transport-specific fields: `stream` and `background` both exist only on
    // the HTTP surface.
    if let Some(object) = body.as_object_mut() {
        object.remove("stream");
        object.remove("background");
    }

    body["store"] = serde_json::json!(request
        .conversation
        .as_ref()
        .and_then(|c| c.store)
        .unwrap_or(false));

    if let Some(previous) = request
        .conversation
        .as_ref()
        .and_then(|c| c.previous_response_id.as_deref())
    {
        body["previous_response_id"] = serde_json::json!(previous);
    }

    // `generate: true` is the default and is omitted; only the warm-up form
    // is worth serializing.
    if request.conversation.as_ref().is_some_and(|c| c.is_warmup()) {
        body["generate"] = serde_json::json!(false);
    }

    Ok(body)
}

/// Derive the `ws(s)://` endpoint from a profile's `base_url`.
///
/// Mirrors the reference implementation: `http → ws`, `https → wss`, path
/// suffixed with `/responses`, query preserved. A base URL that already ends
/// with the path is used as-is (§`endpoint_url`), so a deployment that pins the
/// full endpoint keeps working.
pub fn ws_endpoint(base_url: &str) -> LlmResult<String> {
    let http_url = super::super::shared::endpoint_url(base_url, "responses");
    let (scheme, rest) = http_url.split_once("://").ok_or_else(|| {
        LlmError::ConfigError(format!(
            "base_url '{base_url}' is not an absolute URL; cannot derive a WebSocket endpoint"
        ))
    })?;

    let ws_scheme = match scheme.to_ascii_lowercase().as_str() {
        "https" | "wss" => "wss",
        "http" | "ws" => "ws",
        other => {
            return Err(LlmError::ConfigError(format!(
                "base_url scheme '{other}' has no WebSocket equivalent"
            )))
        }
    };

    Ok(format!("{ws_scheme}://{rest}"))
}

/// Parse one server frame into events plus, when relevant, the terminal
/// snapshot and a classified error.
pub fn parse_ws_frame(data: &str) -> LlmResult<WsFrame> {
    if data.trim().is_empty() {
        return Ok(WsFrame::default());
    }

    // The socket never sends the SSE `[DONE]` sentinel, but tolerating it
    // costs one comparison and keeps recorded SSE fixtures replayable here.
    if data.trim() == "[DONE]" {
        let mut frame = WsFrame {
            terminal: true,
            ..Default::default()
        };
        frame.events = vec![MessageStreamEvent::End(
            llm_suite_types::llm::MessageStreamEnd {},
        )];
        return Ok(frame);
    }

    let value: serde_json::Value = serde_json::from_str(data)?;
    let event_type = value.get("type").and_then(|v| v.as_str()).unwrap_or("");

    let mut frame = WsFrame {
        terminal: matches!(
            event_type,
            "response.completed" | "response.incomplete" | "response.failed"
        ),
        response_id: response_id_of(&value, event_type),
        stream_id: value
            .get("stream_id")
            .and_then(|v| v.as_str())
            .map(String::from),
        ..Default::default()
    };

    if event_type == "error" {
        frame.error = Some(classify_error_frame(&value));
        // The SSE parser also emits `Error` + `End` for this payload; keep the
        // event stream shape identical so a shared fixture yields the same
        // events on both transports.
        frame.events = super::stream::parse_stream_events(data)?;
        return Ok(frame);
    }

    if frame.terminal {
        frame.snapshot = value.get("response").cloned();
    }

    frame.events = super::stream::parse_stream_events(data)?;
    Ok(frame)
}

/// `response.created` and the terminal frames both carry the response object;
/// the id is read from the top level first because `response.failed` nests it.
fn response_id_of(value: &serde_json::Value, event_type: &str) -> Option<String> {
    match event_type {
        "response.created" | "response.completed" | "response.incomplete" | "response.failed" => {
            value
                .pointer("/response/id")
                .and_then(|v| v.as_str())
                .map(String::from)
        }
        _ => None,
    }
}

/// Map a WS error frame onto the closed `LlmError` set.
///
/// The reference implementation distinguishes these codes because the recovery
/// differs: a lost `previous_response_id` needs the caller to re-send the whole
/// input, while a lane/connection limit only needs a different connection.
fn classify_error_frame(value: &serde_json::Value) -> LlmError {
    let code = value
        .pointer("/error/code")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let message = value
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .unwrap_or("websocket error")
        .to_string();
    let status = value.get("status").and_then(|v| v.as_u64());

    match code {
        "previous_response_not_found" => LlmError::PreviousResponseNotFound(message),
        // Both limits are fixed by moving to another connection.
        "websocket_stream_limit_reached" | "websocket_connection_limit_reached" => {
            LlmError::WsLaneLimitReached
        }
        "invalid_stream_id" => LlmError::ConfigError(message),
        _ => LlmError::ProviderError {
            status: status.map(|s| s as u16),
            message,
            retry_after_ms: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::openai_response::test_support::{count_profile, count_request};

    #[test]
    fn ws_body_carries_the_conversation_and_drops_http_flags() {
        use llm_suite_types::llm::WsConversation;

        let mut request = count_request();
        request.stream = Some(true);
        request.conversation = Some(WsConversation {
            previous_response_id: Some("resp_1".to_string()),
            stream_id: Some("planner".to_string()),
            store: None,
            generate: None,
        });

        let body = build_ws_body(&request, &count_profile()).expect("body must build");
        assert!(
            body.get("stream").is_none(),
            "the socket payload must not carry the HTTP stream flag: {body}"
        );
        assert_eq!(body["previous_response_id"], serde_json::json!("resp_1"));
        // `store` is always explicit: the socket defaults to false, and the
        // caller must be able to read back what was actually requested.
        assert_eq!(body["store"], serde_json::json!(false));
        assert!(
            body.get("generate").is_none(),
            "generate is only serialized for a warm-up"
        );
        assert!(
            body.get("stream_id").is_none(),
            "the lane stamps stream_id, not the body builder"
        );
    }

    #[test]
    fn ws_warmup_serializes_generate_false() {
        use llm_suite_types::llm::WsConversation;

        let mut request = count_request();
        request.conversation = Some(WsConversation {
            generate: Some(false),
            ..Default::default()
        });
        let body = build_ws_body(&request, &count_profile()).expect("body must build");
        assert_eq!(body["generate"], serde_json::json!(false));
    }

    #[test]
    fn http_body_never_carries_the_ws_fields() {
        // `POST /responses` rejects unknown fields, so the HTTP builder must
        // stay clean even when the request carries conversation state.
        use llm_suite_types::llm::WsConversation;

        let mut request = count_request();
        request.conversation = Some(WsConversation {
            previous_response_id: Some("resp_1".to_string()),
            stream_id: Some("planner".to_string()),
            store: Some(true),
            generate: Some(false),
        });
        let body = super::super::request::build_body(&request, &count_profile()).expect("builds");
        for forbidden in ["stream_id", "previous_response_id", "store", "generate"] {
            assert!(
                body.get(forbidden).is_none(),
                "{forbidden} must not reach the HTTP body: {body}"
            );
        }
    }

    #[test]
    fn ws_endpoint_switches_scheme_and_appends_the_path() {
        assert_eq!(
            ws_endpoint("https://api.openai.com/v1").unwrap(),
            "wss://api.openai.com/v1/responses"
        );
        assert_eq!(
            ws_endpoint("http://127.0.0.1:8080/v1/").unwrap(),
            "ws://127.0.0.1:8080/v1/responses"
        );
        // A deployment that pins the full endpoint is used as-is.
        assert_eq!(
            ws_endpoint("https://gw.test/v1/responses").unwrap(),
            "wss://gw.test/v1/responses"
        );
        // The query survives: Azure-style base URLs carry the api-version.
        assert_eq!(
            ws_endpoint("https://gw.test/v1?api-version=2024").unwrap(),
            "wss://gw.test/v1/responses?api-version=2024"
        );
        // An already-websocket base URL is accepted unchanged.
        assert_eq!(
            ws_endpoint("wss://gw.test/v1").unwrap(),
            "wss://gw.test/v1/responses"
        );
    }

    #[test]
    fn ws_endpoint_rejects_schemes_without_a_websocket_equivalent() {
        assert!(matches!(
            ws_endpoint("ftp://gw.test/v1"),
            Err(LlmError::ConfigError(_))
        ));
        assert!(matches!(
            ws_endpoint("api.openai.com/v1"),
            Err(LlmError::ConfigError(_))
        ));
    }

    #[test]
    fn text_delta_frames_reuse_the_sse_parser() {
        let frame = parse_ws_frame(
            r#"{"type":"response.output_text.delta","delta":"hi","stream_id":"main"}"#,
        )
        .expect("frame must parse");
        assert_eq!(frame.events.len(), 1);
        assert!(!frame.terminal);
        assert!(frame.error.is_none());
    }

    #[test]
    fn completed_frame_exposes_the_authoritative_snapshot() {
        let frame = parse_ws_frame(
            r#"{"type":"response.completed","response":{"id":"resp_9","usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7},"output":[]}}"#,
        )
        .expect("frame must parse");
        assert!(frame.terminal);
        assert_eq!(frame.response_id.as_deref(), Some("resp_9"));
        let snapshot = frame.snapshot.expect("terminal frame keeps the response");
        assert_eq!(snapshot["id"], serde_json::json!("resp_9"));
        // Usage still flows through the normal event path.
        assert!(frame
            .events
            .iter()
            .any(|e| matches!(e, MessageStreamEvent::Usage(_))));
    }

    #[test]
    fn previous_response_not_found_is_classified_not_flattened() {
        let frame = parse_ws_frame(
            r#"{"type":"error","status":400,"stream_id":"main","error":{"type":"invalid_request_error","code":"previous_response_not_found","message":"Previous response with id 'resp_abc' not found.","param":"previous_response_id"}}"#,
        )
        .expect("frame must parse");
        match frame.error {
            Some(LlmError::PreviousResponseNotFound(message)) => {
                assert!(message.contains("resp_abc"));
            }
            other => panic!("expected PreviousResponseNotFound, got {other:?}"),
        }
        // The event shape still matches the SSE parser so callers that only
        // watch events see no difference.
        assert!(frame
            .events
            .iter()
            .any(|e| matches!(e, MessageStreamEvent::Error(_))));
    }

    #[test]
    fn stream_limit_errors_map_to_the_lane_limit() {
        for code in [
            "websocket_stream_limit_reached",
            "websocket_connection_limit_reached",
        ] {
            let payload = serde_json::json!({
                "type": "error",
                "status": 400,
                "stream_id": "agent_33",
                "error": {"type": "invalid_request_error", "code": code, "message": "limit"}
            });
            match classify_error_frame(&payload) {
                LlmError::WsLaneLimitReached => {}
                other => panic!("{code} must map to WsLaneLimitReached, got {other:?}"),
            }
        }
    }

    #[test]
    fn unknown_error_codes_stay_provider_errors_with_their_status() {
        let payload = serde_json::json!({
            "type": "error",
            "status": 503,
            "error": {"code": "server_error", "message": "overloaded"}
        });
        match classify_error_frame(&payload) {
            LlmError::ProviderError {
                status, message, ..
            } => {
                assert_eq!(status, Some(503));
                assert_eq!(message, "overloaded");
            }
            other => panic!("expected ProviderError, got {other:?}"),
        }
    }
}
