use serde::{Deserialize, Serialize};

/// Client identity headers sent with every request (Phase 4).
///
/// Mirrors pi's `identity` (User-Agent / attribution): `user_agent` becomes
/// the `User-Agent` header, while `app_url` / `app_name` become the
/// OpenRouter-style attribution pair `HTTP-Referer` / `X-Title`. All fields
/// are optional; absent fields send no header so existing traffic is
/// byte-identical until a host opts in.
///
/// Merge rule (mirrors `ProviderCompat`): a profile-level value wins per
/// field over the referenced provider definition. The codec injects the
/// merged result; per-request `LlmRequest.extra_headers` still win over
/// both because the client applies them after the codec builds the request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmIdentity {
    /// Value for the `User-Agent` header (e.g. `"my-app/1.2.3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<String>,
    /// Application display name, sent as `X-Title` for gateway analytics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    /// Application URL, sent as `HTTP-Referer` for gateway analytics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_url: Option<String>,
}

impl LlmIdentity {
    /// True when no identity header would be emitted.
    pub fn is_empty(&self) -> bool {
        self.user_agent.is_none() && self.app_name.is_none() && self.app_url.is_none()
    }

    /// Overlay `over` on top of `self` field by field; `Some` wins.
    pub fn merge_over(&mut self, over: &LlmIdentity) {
        if over.user_agent.is_some() {
            self.user_agent = over.user_agent.clone();
        }
        if over.app_name.is_some() {
            self.app_name = over.app_name.clone();
        }
        if over.app_url.is_some() {
            self.app_url = over.app_url.clone();
        }
    }
}

/// Connection-level HTTP transport tuning shared by every client of a
/// profile (Phase 4).
///
/// Only knobs the transport constructor consumes live here: adding a field
/// requires a branch in `llm-suite-proxy` plus a transport-cache-key entry
/// and a test. Per-request overrides (`LlmRequest.timeout_ms`,
/// `max_retries`, `extra_headers`) stay on the request; payload mutation
/// stays on `custom_body`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmHttpTransport {
    /// TCP/TLS connect timeout in seconds for the HTTP client. Absent keeps
    /// the reqwest default. Part of the transport cache key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_secs: Option<u64>,
    /// Accept invalid TLS certificates (self-signed local gateways). Must be
    /// an explicit opt-in; absent/`false` keeps verification. Part of the
    /// transport cache key; enabling it logs a warning at client build time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub danger_accept_invalid_certs: Option<bool>,
}

impl LlmHttpTransport {
    /// True when no transport knob deviates from the default client.
    pub fn is_empty(&self) -> bool {
        self.connect_timeout_secs.is_none() && self.danger_accept_invalid_certs.is_none()
    }

    /// Overlay `over` on top of `self` field by field; `Some` wins.
    pub fn merge_over(&mut self, over: &LlmHttpTransport) {
        if over.connect_timeout_secs.is_some() {
            self.connect_timeout_secs = over.connect_timeout_secs;
        }
        if over.danger_accept_invalid_certs.is_some() {
            self.danger_accept_invalid_certs = over.danger_accept_invalid_certs;
        }
    }
}

/// Connection-level WebSocket transport tuning for one profile.
///
/// Absent (`None` on `LlmProfile::ws`) means no profile on this endpoint ever
/// takes the WebSocket path, which keeps every existing deployment byte
/// identical. Present but `enabled != Some(true)` keeps the HTTP path while
/// letting a host pre-stage knobs.
///
/// Only knobs the socket constructor consumes live here: adding a field
/// requires a branch in `llm-suite-client::ws` plus a pool-key entry. Per-turn
/// conversation state (`previous_response_id`, `stream_id`) stays on
/// `LlmRequest::conversation` — it changes every turn, this struct does not.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmWsTransport {
    /// Opt in to the WebSocket transport. Absent/`false` keeps HTTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// TCP/TLS connect timeout for the socket. Absent keeps the connector
    /// default. Independent from `LlmHttpTransport::connect_timeout_secs`
    /// because the two clients are built by different constructors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_secs: Option<u64>,
    /// Proactive rotation age in seconds. The server caps a connection at
    /// 60 minutes; rotating earlier avoids losing lanes mid-generation.
    /// Defaults to 3360s (56 min) when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotate_after_secs: Option<u64>,
    /// Named lanes per connection. The server cap is 32 distinct
    /// `stream_id` values; defaults to 16 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_lanes: Option<u16>,
    /// Default lane for requests that do not pin `conversation.stream_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_id: Option<String>,
    /// Fall back to HTTP when the socket cannot be established at all.
    /// Only honored before any `response.create` is written — once a request
    /// is on the wire, falling back could bill the caller twice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_to_http: Option<bool>,
    /// Issue `POST /responses/{id}/cancel` on cancel in addition to the local
    /// lane detach. The socket protocol has no `response.cancel` client event,
    /// so a detached lane keeps generating (and billing) server-side unless
    /// this is enabled. Defaults to `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_remote: Option<bool>,
    /// Accept invalid TLS certificates on the socket handshake. Only useful for
    /// a local endpoint with a self-signed certificate (the same reason
    /// `LlmHttpTransport::danger_accept_invalid_certs` exists); part of the
    /// transport cache key, and enabling it logs a warning at client build
    /// time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub danger_accept_invalid_certs: Option<bool>,
}

impl LlmWsTransport {
    /// Server-imposed ceiling on distinct named lanes per connection.
    pub const SERVER_MAX_LANES: u16 = 32;
    /// Server-imposed ceiling on concurrent in-flight responses per connection.
    pub const SERVER_MAX_IN_FLIGHT: u16 = 16;
    /// Server-imposed connection lifetime (60 minutes).
    pub const SERVER_MAX_AGE_SECS: u64 = 3600;
    /// Default proactive rotation age (56 minutes).
    pub const DEFAULT_ROTATE_AFTER_SECS: u64 = 3360;
    /// Default named-lane budget per connection.
    pub const DEFAULT_MAX_LANES: u16 = 16;

    /// True when WS is explicitly opted in.
    pub fn is_enabled(&self) -> bool {
        self.enabled == Some(true)
    }

    /// True when no knob deviates from the default socket.
    pub fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.connect_timeout_secs.is_none()
            && self.rotate_after_secs.is_none()
            && self.max_lanes.is_none()
            && self.stream_id.is_none()
            && self.fallback_to_http.is_none()
            && self.cancel_remote.is_none()
            && self.danger_accept_invalid_certs.is_none()
    }

    /// Rotation age, clamped to the server cap so a bad config cannot keep a
    /// socket past the point the server will drop it anyway.
    pub fn rotate_after(&self) -> u64 {
        self.rotate_after_secs
            .unwrap_or(Self::DEFAULT_ROTATE_AFTER_SECS)
            .clamp(1, Self::SERVER_MAX_AGE_SECS)
    }

    /// Named-lane budget, clamped to the server cap.
    pub fn lane_budget(&self) -> u16 {
        self.max_lanes
            .unwrap_or(Self::DEFAULT_MAX_LANES)
            .clamp(1, Self::SERVER_MAX_LANES)
    }

    /// True when the caller wants a socket failure to fall back to HTTP.
    pub fn falls_back_to_http(&self) -> bool {
        self.fallback_to_http == Some(true)
    }

    /// True when cancel should also ask the server to stop generating.
    pub fn cancels_remote(&self) -> bool {
        self.cancel_remote == Some(true)
    }

    /// True when the socket handshake should accept any certificate.
    pub fn accepts_invalid_certs(&self) -> bool {
        self.danger_accept_invalid_certs == Some(true)
    }

    /// Overlay `over` on top of `self` field by field; `Some` wins.
    pub fn merge_over(&mut self, over: &LlmWsTransport) {
        if over.enabled.is_some() {
            self.enabled = over.enabled;
        }
        if over.connect_timeout_secs.is_some() {
            self.connect_timeout_secs = over.connect_timeout_secs;
        }
        if over.rotate_after_secs.is_some() {
            self.rotate_after_secs = over.rotate_after_secs;
        }
        if over.max_lanes.is_some() {
            self.max_lanes = over.max_lanes;
        }
        if over.stream_id.is_some() {
            self.stream_id = over.stream_id.clone();
        }
        if over.fallback_to_http.is_some() {
            self.fallback_to_http = over.fallback_to_http;
        }
        if over.cancel_remote.is_some() {
            self.cancel_remote = over.cancel_remote;
        }
        if over.danger_accept_invalid_certs.is_some() {
            self.danger_accept_invalid_certs = over.danger_accept_invalid_certs;
        }
    }
}

/// Per-request WebSocket conversation linkage.
///
/// `stream_id` names a pipe on one connection; `previous_response_id` names
/// the parent response that gives that pipe its context. Keeping them separate
/// is what allows parallel conversations and forks over a single socket.
///
/// Every field is optional and the whole struct is ignored by every HTTP codec,
/// so a host can set it unconditionally on requests that may route either way.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WsConversation {
    /// Parent response to continue from. Absent starts a new chain; the
    /// server only resolves it while the connection-local cache (or, with
    /// `store = true`, persisted state) still holds that response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Lane to run this turn on. Absent uses `LlmWsTransport::stream_id`,
    /// then the default (implicit) lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_id: Option<String>,
    /// Ask the server to persist the response. Responses WS defaults to
    /// `store = false`, which is what makes it ZDR-compatible; setting this
    /// trades that away for a recoverable chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// `generate: false` warm-up: prepare request state, emit no output.
    /// The server still returns a response id usable as
    /// `previous_response_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate: Option<bool>,
}

impl WsConversation {
    /// True when no conversation state is pinned.
    pub fn is_empty(&self) -> bool {
        self.previous_response_id.is_none()
            && self.stream_id.is_none()
            && self.store.is_none()
            && self.generate.is_none()
    }

    /// True when this turn only warms the request state.
    pub fn is_warmup(&self) -> bool {
        self.generate == Some(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_merge_prefers_profile_fields() {
        let mut base = LlmIdentity {
            user_agent: Some("base/1.0".to_string()),
            app_name: Some("base".to_string()),
            app_url: None,
        };
        base.merge_over(&LlmIdentity {
            user_agent: None,
            app_name: Some("override".to_string()),
            app_url: Some("https://example.com".to_string()),
        });
        assert_eq!(base.user_agent.as_deref(), Some("base/1.0"));
        assert_eq!(base.app_name.as_deref(), Some("override"));
        assert_eq!(base.app_url.as_deref(), Some("https://example.com"));
        assert!(!base.is_empty());
        assert!(LlmIdentity::default().is_empty());
    }

    #[test]
    fn transport_merge_prefers_profile_fields() {
        let mut base = LlmHttpTransport {
            connect_timeout_secs: Some(5),
            danger_accept_invalid_certs: None,
        };
        base.merge_over(&LlmHttpTransport {
            connect_timeout_secs: None,
            danger_accept_invalid_certs: Some(true),
        });
        assert_eq!(base.connect_timeout_secs, Some(5));
        assert_eq!(base.danger_accept_invalid_certs, Some(true));
        assert!(!base.is_empty());
        assert!(LlmHttpTransport::default().is_empty());
    }

    #[test]
    fn ws_transport_defaults_are_off_and_bounded() {
        let ws = LlmWsTransport::default();
        assert!(ws.is_empty());
        assert!(!ws.is_enabled());
        assert!(!ws.falls_back_to_http());
        assert!(!ws.cancels_remote());
        // Absent knobs resolve to the documented defaults.
        assert_eq!(ws.rotate_after(), LlmWsTransport::DEFAULT_ROTATE_AFTER_SECS);
        assert_eq!(ws.lane_budget(), LlmWsTransport::DEFAULT_MAX_LANES);
    }

    #[test]
    fn ws_transport_clamps_to_server_caps() {
        let ws = LlmWsTransport {
            enabled: Some(true),
            max_lanes: Some(999),
            rotate_after_secs: Some(99_999),
            ..Default::default()
        };
        assert!(ws.is_enabled());
        // Exceeding the server's 32 lanes / 60 minutes would fail at runtime;
        // clamping keeps a bad config merely suboptimal instead of broken.
        assert_eq!(ws.lane_budget(), LlmWsTransport::SERVER_MAX_LANES);
        assert_eq!(ws.rotate_after(), LlmWsTransport::SERVER_MAX_AGE_SECS);
    }

    #[test]
    fn ws_transport_merge_prefers_profile_fields() {
        let mut base = LlmWsTransport {
            enabled: Some(true),
            max_lanes: Some(8),
            ..Default::default()
        };
        base.merge_over(&LlmWsTransport {
            enabled: None,
            max_lanes: Some(24),
            stream_id: Some("planner".to_string()),
            ..Default::default()
        });
        assert_eq!(base.enabled, Some(true));
        assert_eq!(base.max_lanes, Some(24));
        assert_eq!(base.stream_id.as_deref(), Some("planner"));
        assert!(!base.is_empty());
    }

    #[test]
    fn ws_conversation_flags() {
        let idle = WsConversation::default();
        assert!(idle.is_empty());
        assert!(!idle.is_warmup());

        let warmup = WsConversation {
            generate: Some(false),
            ..Default::default()
        };
        assert!(!warmup.is_empty());
        assert!(warmup.is_warmup());
    }
}
