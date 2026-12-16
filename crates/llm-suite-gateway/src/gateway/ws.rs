//! Gateway-side WebSocket wiring: decide per profile, build the connector,
//! expose the pool for observability and eviction.
//!
//! The transport decision lives here rather than in the client because it is a
//! *profile* decision: the same request object may run over HTTP on one profile
//! and over a socket on another. Everything the socket needs that only the
//! gateway knows — the endpoint derived from the codec, the auth headers from a
//! codec-built request, the proxy resolution — is computed once here and handed
//! to the client as an inert connector.

use std::time::Duration;

use llm_suite_client::client::LlmClientImpl;
use llm_suite_client::ws::{TlsPolicy, WsConnectConfig, WsConnector, WsOptions, WsPool};
use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_codec::LlmCodec;
use llm_suite_types::llm::{LlmProfile, LlmRequest};
use llm_suite_types::message::{Message, MessageContentValue, MessageRole};

use super::client_cache::client_cache_key;

/// One pooled connection as seen from outside, for metrics and health checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsConnectionSnapshot {
    /// Pool key (the transport cache key of the owning profile).
    pub key: String,
    /// Endpoint the socket was opened against.
    pub endpoint: String,
    /// Age of the connection in seconds; rotation happens before 3600s.
    pub age_secs: u64,
    /// Turns currently running on this connection.
    pub in_flight: usize,
    /// Lanes that could take another turn right now.
    pub idle_lanes: usize,
}

/// Attach a WebSocket connector when the profile opts in.
///
/// Returns the client untouched when `profile.ws` is absent or not enabled, so
/// every existing profile keeps the HTTP path with zero new branches on the hot
/// path (the check happens once, at client build time).
pub(super) fn attach_ws(
    client: LlmClientImpl,
    profile: &LlmProfile,
    codec: &std::sync::Arc<dyn LlmCodec>,
    pool: &std::sync::Arc<WsPool>,
) -> LlmResult<LlmClientImpl> {
    let Some(ws) = profile.ws.as_ref().filter(|ws| ws.is_enabled()) else {
        return Ok(client);
    };

    // A socket endpoint only exists for formats that declare one; failing here
    // (at client build time) beats failing on the first streamed turn.
    let endpoint = codec.ws_endpoint(profile)?;
    let http_endpoint = http_endpoint_of(&endpoint);
    let headers = handshake_headers(codec, profile)?;

    let config = WsConnectConfig {
        endpoint,
        http_endpoint,
        headers,
        proxy: profile.proxy.clone(),
        no_proxy: profile.no_proxy.clone().unwrap_or_default(),
        connect_timeout: ws
            .connect_timeout_secs
            .map(|secs| Duration::from_secs(secs.max(1))),
        rotate_after: Duration::from_secs(ws.rotate_after()),
        limit: llm_suite_client::ws::LaneLimit::clamped(
            ws.lane_budget(),
            llm_suite_types::llm::LlmWsTransport::SERVER_MAX_IN_FLIGHT,
        ),
        cancel_remote: ws.cancels_remote(),
        http_timeout: Duration::from_secs(profile.timeout.unwrap_or(60).max(1)),
    };

    // A local endpoint with a self-signed certificate opts into an unverified
    // handshake explicitly. Default stays `Verify` so production traffic is
    // byte-for-byte unchanged; the warning is emitted once here, at build time.
    let tls = if ws.accepts_invalid_certs() {
        tracing::warn!(
            profile_id = profile.id.as_str(),
            endpoint = config.endpoint.as_str(),
            "WebSocket TLS verification disabled for this profile (self-signed endpoint)"
        );
        TlsPolicy::AcceptInvalid
    } else {
        TlsPolicy::Verify
    };

    tracing::debug!(
        profile_id = profile.id.as_str(),
        endpoint = config.endpoint.as_str(),
        rotate_after_secs = config.rotate_after.as_secs(),
        lane_budget = config.limit.named,
        fallback_to_http = ws.falls_back_to_http(),
        tls_verify = matches!(tls, TlsPolicy::Verify),
        "profile routed over the WebSocket transport"
    );

    let connector = WsConnector::new(
        std::sync::Arc::clone(pool),
        // Same key as the transport client cache: eviction, metrics and reuse
        // all agree on what "one profile" means.
        client_cache_key(profile),
        config,
        ws.falls_back_to_http(),
    )
    .with_options(WsOptions { tls });
    Ok(client.with_ws(connector))
}

/// `wss://…` → `https://…`, `ws://…` → `http://…`. The auxiliary calls
/// (cancel, compact) are plain HTTP on the same host and path.
fn http_endpoint_of(ws_endpoint: &str) -> String {
    match ws_endpoint.split_once("://") {
        Some(("wss", rest)) => format!("https://{rest}"),
        Some(("ws", rest)) => format!("http://{rest}"),
        _ => ws_endpoint.to_string(),
    }
}

/// Headers to replay on the handshake.
///
/// Built by asking the codec for a request once, then copying its headers:
/// that keeps authentication, identity and custom headers in a single place
/// instead of growing a second auth implementation. Content headers are
/// dropped (the handshake has no body) and so are the reserved upgrade
/// headers, which the socket client generates itself.
fn handshake_headers(
    codec: &std::sync::Arc<dyn LlmCodec>,
    profile: &LlmProfile,
) -> LlmResult<Vec<(String, String)>> {
    let probe = codec.build_request(&probe_request(profile), profile)?;
    let mut headers = Vec::new();
    for (name, value) in probe.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "content-type"
                | "content-length"
                | "host"
                | "connection"
                | "upgrade"
                | "accept"
                | "accept-encoding"
        ) || lower.starts_with("sec-websocket-")
        {
            continue;
        }
        let Ok(rendered) = value.to_str() else {
            continue;
        };
        headers.push((name.as_str().to_string(), rendered.to_string()));
    }
    Ok(headers)
}

/// A body-less request used only to force the codec to compute its headers.
///
/// One empty user message keeps every codec on its normal path (no special
/// "empty conversation" branch), and the result is discarded immediately.
fn probe_request(profile: &LlmProfile) -> LlmRequest {
    LlmRequest {
        profile_id: profile.id.clone(),
        messages: vec![Message {
            id: llm_suite_types::Id::new(),
            role: MessageRole::User,
            content: MessageContentValue::Text(String::new()),
            timestamp: 0,
            tool_call_id: None,
            tool_name: None,
            tool_calls: None,
            thinking: None,
            thinking_signature: None,
            metadata: None,
        }],
        parameters: None,
        generation: None,
        tools: None,
        tool_call_protocol: None,
        locked_tool_call_protocol: None,
        violation_policy: None,
        execution_id: None,
        stream: None,
        dead_loop_detection: None,
        protocol_auto_converted: None,
        timeout_ms: None,
        prompt_caching: None,
        token_estimation: None,
        cached_content: None,
        max_retries: None,
        retry_delay_ms: None,
        extra_headers: None,
        conversation: None,
    }
}

/// Snapshot of the pool for metrics: one entry per live connection.
pub(super) fn snapshot(pool: &WsPool) -> Vec<WsConnectionSnapshot> {
    pool.snapshot()
        .into_iter()
        .map(|entry| WsConnectionSnapshot {
            key: entry.key,
            endpoint: entry.endpoint,
            age_secs: entry.age.as_secs(),
            in_flight: entry.in_flight,
            idle_lanes: entry.idle_lanes,
        })
        .collect()
}

impl super::LlmGateway {
    /// One entry per pooled WebSocket connection.
    ///
    /// This is the observability contract for the socket transport: connection
    /// age (the rotation trigger), in-flight turns (the 16-response cap) and
    /// idle lanes (headroom before a new connection is needed).
    #[cfg(feature = "ws")]
    pub fn ws_connections(&self) -> Vec<WsConnectionSnapshot> {
        snapshot(&self.ws_pool)
    }

    /// Rotate away every pooled socket without waiting for its age.
    ///
    /// Useful after a network change (VPN toggle, DNS failover) where the
    /// sockets are technically young but pointed at a path that no longer
    /// works.
    #[cfg(feature = "ws")]
    pub fn reset_ws_connections(&self) {
        self.ws_pool.clear();
    }

    /// Validate that a profile can actually run over its socket before it is
    /// used, so a misconfiguration fails at registration instead of mid-turn.
    pub(super) fn validate_ws_profile(
        &self,
        profile: &LlmProfile,
        codec: &std::sync::Arc<dyn LlmCodec>,
    ) -> LlmResult<()> {
        let Some(ws) = profile.ws.as_ref().filter(|ws| ws.is_enabled()) else {
            return Ok(());
        };
        if !matches!(
            profile.format,
            llm_suite_types::llm::LlmFormat::OpenaiResponse
        ) {
            return Err(LlmError::ConfigError(format!(
                "Profile '{}' enables the WebSocket transport but its format '{}' has none",
                profile.id,
                profile.format.as_str()
            )));
        }
        let endpoint = codec.ws_endpoint(profile)?;
        if !endpoint.starts_with("ws://") && !endpoint.starts_with("wss://") {
            return Err(LlmError::ConfigError(format!(
                "Profile '{}' produced a non-websocket endpoint",
                profile.id
            )));
        }
        if let Some(secs) = ws.rotate_after_secs {
            if secs > llm_suite_types::llm::LlmWsTransport::SERVER_MAX_AGE_SECS {
                tracing::warn!(
                    profile_id = profile.id.as_str(),
                    rotate_after_secs = secs,
                    "rotate_after_secs exceeds the server's 60-minute cap; it will be clamped"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_endpoint_mirrors_the_socket_scheme() {
        assert_eq!(
            http_endpoint_of("wss://api.openai.com/v1/responses"),
            "https://api.openai.com/v1/responses"
        );
        assert_eq!(
            http_endpoint_of("ws://127.0.0.1:8080/v1/responses"),
            "http://127.0.0.1:8080/v1/responses"
        );
        // Anything unexpected is passed through instead of being mangled.
        assert_eq!(
            http_endpoint_of("https://gw.test/v1/responses"),
            "https://gw.test/v1/responses"
        );
    }

    #[test]
    fn the_probe_request_keeps_a_neutral_shape() {
        let profile = LlmProfile {
            ws: None,
            id: "p1".to_string(),
            name: "p1".to_string(),
            format: llm_suite_types::llm::LlmFormat::OpenaiResponse,
            provider_id: None,
            model: "gpt-5.6".to_string(),
            supported_thinking_levels: Vec::new(),
            api_key: None,
            base_url: None,
            parameters: None,
            generation: None,
            timeout: None,
            max_retries: None,
            retry_delay: None,
            headers: None,
            metadata: None,
            tool_call_protocol: None,
            auth_type: None,
            custom_headers: None,
            custom_body: None,
            custom_body_enabled: None,
            query_params: None,
            stream_options: None,
            prompt_caching: None,
            token_estimation: None,
            context_window_size: None,
            max_output_tokens: None,
            proxy: None,
            no_proxy: None,
            circuit_breaker: None,
            auth: None,
            compat: None,
            identity: None,
            transport: None,
            env: None,
        };
        let request = probe_request(&profile);
        assert_eq!(request.profile_id, "p1");
        assert_eq!(request.messages.len(), 1, "codecs expect a conversation");
        assert!(request.stream.is_none(), "the probe is not a stream turn");
        assert!(request.conversation.is_none());
    }
}
