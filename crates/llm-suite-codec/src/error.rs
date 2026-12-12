use thiserror::Error;

#[derive(Error, Debug)]
pub enum LlmError {
    #[error("HTTP request failed: {0}")]
    HttpError(#[from] reqwest::Error),

    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    #[error("Provider error: {message}")]
    ProviderError {
        status: Option<u16>,
        message: String,
        /// Parsed `Retry-After` for 429 responses; `None` when absent.
        retry_after_ms: Option<u64>,
    },

    /// The provider rejected the request because the actual payload exceeds
    /// its context window (anthropic `context_length_exceeded`, openai
    /// `context_length_exceeded` / "maximum context length", ...). This is
    /// the safety-net trigger for forced compression events when local
    /// estimation undercounted.
    #[error("Context length exceeded: {0}")]
    ContextLengthExceeded(String),

    #[error("Invalid configuration: {0}")]
    ConfigError(String),

    #[error("Stream error: {0}")]
    StreamError(String),

    #[error("Profile not found: {0}")]
    ProfileNotFound(String),

    #[error("Unsupported format: {0:?}")]
    UnsupportedFormat(llm_suite_types::llm::LlmFormat),

    #[error("Codec not registered for format: {0}")]
    CodecNotFound(String),

    #[error("Request timed out after {0}ms")]
    Timeout(u64),

    #[error("Authentication failed: {0}")]
    AuthError(String),

    #[error("Tool not found: {0}")]
    ToolNotFound(String),

    #[error("Invalid response format: {0}")]
    InvalidResponse(String),

    #[error("Request was cancelled")]
    Cancelled,

    /// The provider returned 429. `retry_after_ms` carries the parsed
    /// `Retry-After` header when present.
    #[error("Rate limited by provider (retry after {}ms)", retry_after_ms.unwrap_or(0))]
    RateLimited { retry_after_ms: Option<u64> },

    /// The circuit breaker for this endpoint is open; requests are rejected
    /// until the breaker transitions to half-open.
    #[error("Circuit breaker is open")]
    CircuitOpen,

    /// Establishing or using the configured proxy failed.
    #[error("Proxy error: {0}")]
    ProxyError(String),

    /// The WebSocket handshake failed (DNS, TLS, proxy tunnel, or an
    /// `Upgrade` rejection). Nothing was written to the socket, so retrying
    /// on a fresh connection is always safe.
    #[error("WebSocket connect failed: {0}")]
    WsConnect(String),

    /// The socket closed while a response was in flight. `code` is the RFC
    /// 6455 close code when the peer sent one (`None` for a transport reset).
    /// Retryability depends on the code: see `is_retryable`.
    #[error("WebSocket closed (code {code:?}): {reason}")]
    WsClosed { code: Option<u16>, reason: String },

    /// A second turn was submitted on a lane whose previous response has not
    /// finished. The server serializes one lane FIFO, so this is a caller bug,
    /// never a transient condition.
    #[error("WebSocket lane busy: {0}")]
    WsLaneBusy(String),

    /// The server no longer holds `previous_response_id`. With `store=false`
    /// (the default, and the only ZDR-compatible mode) the chain lives in the
    /// connection-local cache and disappears with the connection.
    ///
    /// Deliberately not retryable: recovering means re-sending the full input,
    /// which costs the caller tokens and must be their explicit decision.
    #[error("WebSocket previous response not found: {0}")]
    PreviousResponseNotFound(String),

    /// The per-connection lane budget is exhausted (16 in-flight / 32 named
    /// `stream_id` values). Retryable by moving to another connection.
    #[error("WebSocket lane limit reached")]
    WsLaneLimitReached,
}

impl LlmError {
    /// Close codes worth retrying after. 1001 (going away), 1005/1006
    /// (no status / abnormal closure), 1011 (internal error), 1012 (service
    /// restart), 1013 (try again later) and 1015 (TLS handshake failure) all
    /// mean "the connection ended, a new one may work". 1000 (normal), 1002
    /// (protocol error), 1003 (unsupported data), 1007 (invalid payload),
    /// 1008 (policy violation), 1009 (too big) and 1010 (mandatory extension)
    /// describe a condition a reconnect would hit again.
    fn ws_close_code_is_retryable(code: Option<u16>) -> bool {
        matches!(
            code,
            Some(1001 | 1005 | 1006 | 1011 | 1012 | 1013 | 1015) | None
        )
    }

    pub fn is_retryable(&self) -> bool {
        match self {
            LlmError::HttpError(e) => e.is_timeout() || e.is_connect() || e.is_request(),
            // Retryability comes from the structured status, never from
            // parsing the message text.
            LlmError::ProviderError { status, .. } => matches!(status, Some(429) | Some(500..=599)),
            LlmError::Timeout(_) | LlmError::StreamError(_) | LlmError::RateLimited { .. } => true,
            LlmError::CircuitOpen | LlmError::ProxyError(_) => false,
            LlmError::WsConnect(_) | LlmError::WsLaneLimitReached => true,
            LlmError::WsClosed { code, .. } => Self::ws_close_code_is_retryable(*code),
            LlmError::Cancelled
            | LlmError::SerializationError(_)
            | LlmError::ConfigError(_)
            | LlmError::ProfileNotFound(_)
            | LlmError::UnsupportedFormat(_)
            | LlmError::CodecNotFound(_)
            | LlmError::AuthError(_)
            | LlmError::ToolNotFound(_)
            | LlmError::InvalidResponse(_)
            | LlmError::ContextLengthExceeded(_)
            | LlmError::WsLaneBusy(_)
            | LlmError::PreviousResponseNotFound(_) => false,
        }
    }

    /// Low-cardinality label of the error, used as a metrics series label.
    ///
    /// The label set is closed on purpose: it must stay bounded so the
    /// error series never multiply by request-specific detail.
    pub fn metric_class(&self) -> &'static str {
        match self {
            LlmError::HttpError(_) => "http_error",
            LlmError::SerializationError(_) => "serialization_error",
            LlmError::ProviderError { .. } => "provider_error",
            LlmError::ContextLengthExceeded(_) => "context_length_exceeded",
            LlmError::ConfigError(_) => "config_error",
            LlmError::StreamError(_) => "stream_error",
            LlmError::ProfileNotFound(_) => "profile_not_found",
            LlmError::UnsupportedFormat(_) => "unsupported_format",
            LlmError::CodecNotFound(_) => "codec_not_found",
            LlmError::Timeout(_) => "timeout",
            LlmError::AuthError(_) => "auth_error",
            LlmError::ToolNotFound(_) => "tool_not_found",
            LlmError::InvalidResponse(_) => "invalid_response",
            LlmError::Cancelled => "cancelled",
            LlmError::RateLimited { .. } => "rate_limited",
            LlmError::CircuitOpen => "circuit_open",
            LlmError::ProxyError(_) => "proxy_error",
            LlmError::WsConnect(_) => "ws_connect",
            LlmError::WsClosed { .. } => "ws_closed",
            LlmError::WsLaneBusy(_) => "ws_lane_busy",
            LlmError::PreviousResponseNotFound(_) => "ws_prev_not_found",
            LlmError::WsLaneLimitReached => "ws_lane_limit",
        }
    }

    /// Classify an error as a context-length-exceeded rejection of the
    /// *actual* request payload. Matches the format error codes across the
    /// supported formats (anthropic `context_length_exceeded`, openai
    /// `context_length_exceeded` / "maximum context length").
    pub fn is_context_length_exceeded(&self) -> bool {
        fn matches(msg: &str) -> bool {
            msg.contains("context_length_exceeded")
                || msg.contains("maximum context length")
                || msg.contains("context length exceeded")
                || msg.contains("Context length exceeded")
        }
        match self {
            LlmError::ContextLengthExceeded(_) => true,
            LlmError::ProviderError { message, .. } | LlmError::StreamError(message) => {
                matches(message)
            }
            _ => false,
        }
    }
}

pub type LlmResult<T> = Result<T, LlmError>;

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::LlmFormat;

    async fn http_err() -> reqwest::Error {
        // A real reqwest error from an impossible request (port 1, no HTTP).
        // The client-level timeout bounds the call: on some environments a
        // connect to a closed port hangs instead of being refused instantly.
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(1))
            .build()
            .expect("client must build");
        let request = client
            .request(reqwest::Method::GET, "http://127.0.0.1:1")
            .build()
            .expect("request must build");
        client
            .execute(request)
            .await
            .expect_err("connection must be refused")
    }

    #[test]
    fn provider_5xx_is_retryable() {
        for status in [500, 503, 429] {
            assert!(
                LlmError::ProviderError {
                    status: Some(status),
                    message: "boom".to_string(),
                    retry_after_ms: None,
                }
                .is_retryable(),
                "status {status} must be retryable"
            );
        }
    }

    #[test]
    fn provider_4xx_is_not_retryable() {
        for status in [400, 401, 404] {
            assert!(
                !LlmError::ProviderError {
                    status: Some(status),
                    message: "bad".to_string(),
                    retry_after_ms: None,
                }
                .is_retryable(),
                "status {status} must not be retryable"
            );
        }
    }

    #[test]
    fn provider_error_without_status_is_not_retryable() {
        assert!(!LlmError::ProviderError {
            status: None,
            message: "500 internal".to_string(),
            retry_after_ms: None,
        }
        .is_retryable());
    }

    #[test]
    fn timeout_and_stream_errors_are_retryable() {
        assert!(LlmError::Timeout(5000).is_retryable());
        assert!(LlmError::StreamError("stream reset".to_string()).is_retryable());
    }

    #[test]
    fn non_retryable_variants() {
        for err in [
            LlmError::SerializationError(
                serde_json::from_str::<serde_json::Value>("{").unwrap_err(),
            ),
            LlmError::ConfigError("bad".to_string()),
            LlmError::ProfileNotFound("p".to_string()),
            LlmError::UnsupportedFormat(LlmFormat::Custom("x".to_string())),
            LlmError::CodecNotFound("x".to_string()),
            LlmError::AuthError("denied".to_string()),
            LlmError::ToolNotFound("t".to_string()),
            LlmError::InvalidResponse("bad body".to_string()),
            LlmError::ContextLengthExceeded("too long".to_string()),
            LlmError::Cancelled,
        ] {
            assert!(!err.is_retryable(), "must not retry: {err:?}");
        }
    }

    #[tokio::test]
    async fn http_connect_errors_are_retryable() {
        let err = LlmError::HttpError(http_err().await);
        assert!(err.is_retryable(), "connect errors must be retryable");
    }

    #[test]
    fn explicit_context_length_exceeded_is_detected() {
        assert!(LlmError::ContextLengthExceeded("nope".to_string()).is_context_length_exceeded());
    }

    #[test]
    fn rate_limited_is_retryable_and_carryes_retry_after() {
        let err = LlmError::RateLimited {
            retry_after_ms: Some(1500),
        };
        assert!(err.is_retryable(), "429 must be retryable");
        assert!(matches!(
            err,
            LlmError::RateLimited {
                retry_after_ms: Some(1500)
            }
        ));
        let bare = LlmError::RateLimited {
            retry_after_ms: None,
        };
        assert!(bare.is_retryable());
    }

    #[test]
    fn circuit_open_is_not_retryable() {
        assert!(!LlmError::CircuitOpen.is_retryable());
    }

    #[test]
    fn proxy_error_is_not_retryable() {
        assert!(!LlmError::ProxyError("connect refused".to_string()).is_retryable());
    }

    #[test]
    fn new_variants_are_not_context_length() {
        assert!(!LlmError::RateLimited {
            retry_after_ms: None
        }
        .is_context_length_exceeded());
        assert!(!LlmError::CircuitOpen.is_context_length_exceeded());
        assert!(!LlmError::ProxyError("x".to_string()).is_context_length_exceeded());
    }

    #[test]
    fn provider_messages_classify_as_context_length() {
        for msg in [
            "Error: context_length_exceeded",
            "This model's maximum context length is 200000",
            "context length exceeded while processing the request",
            "Context length exceeded: the request exceeds the limit",
        ] {
            let err = LlmError::ProviderError {
                status: Some(400),
                message: msg.to_string(),
                retry_after_ms: None,
            };
            assert!(err.is_context_length_exceeded(), "must classify: {msg}");
        }
        let err = LlmError::StreamError("stream failed with context_length_exceeded".to_string());
        assert!(err.is_context_length_exceeded());
    }

    #[test]
    fn unrelated_messages_are_not_context_length() {
        let err = LlmError::ProviderError {
            status: Some(429),
            message: "rate limit".to_string(),
            retry_after_ms: None,
        };
        assert!(!err.is_context_length_exceeded());
        assert!(!LlmError::Timeout(100).is_context_length_exceeded());
        assert!(!LlmError::AuthError("denied".to_string()).is_context_length_exceeded());
    }

    #[test]
    fn metric_class_is_low_cardinality() {
        assert_eq!(LlmError::Timeout(1).metric_class(), "timeout");
        assert_eq!(
            LlmError::StreamError("boom".to_string()).metric_class(),
            "stream_error"
        );
        assert_eq!(LlmError::CircuitOpen.metric_class(), "circuit_open");
    }

    #[test]
    fn ws_connect_and_lane_limit_are_retryable() {
        // Nothing reached the server in either case, so a new connection is
        // always a legitimate retry.
        assert!(LlmError::WsConnect("dns".to_string()).is_retryable());
        assert!(LlmError::WsLaneLimitReached.is_retryable());
    }

    #[test]
    fn ws_close_retryability_follows_the_close_code() {
        for code in [Some(1001), Some(1005), Some(1006), Some(1011), None] {
            assert!(
                LlmError::WsClosed {
                    code,
                    reason: "closed".to_string(),
                }
                .is_retryable(),
                "close code {code:?} must be retryable"
            );
        }
        // A protocol or policy violation would hit the same wall again.
        for code in [Some(1000), Some(1002), Some(1008), Some(1009)] {
            assert!(
                !LlmError::WsClosed {
                    code,
                    reason: "closed".to_string(),
                }
                .is_retryable(),
                "close code {code:?} must not be retryable"
            );
        }
    }

    #[test]
    fn ws_semantic_errors_are_not_retryable() {
        // A busy lane and a lost `previous_response_id` are caller decisions,
        // not transient transport conditions: retrying them silently would
        // duplicate work or duplicate billing.
        assert!(!LlmError::WsLaneBusy("lane-1".to_string()).is_retryable());
        assert!(!LlmError::PreviousResponseNotFound("resp_1".to_string()).is_retryable());
    }

    #[test]
    fn ws_errors_have_distinct_metric_classes() {
        assert_eq!(
            LlmError::WsConnect("x".to_string()).metric_class(),
            "ws_connect"
        );
        assert_eq!(
            LlmError::WsClosed {
                code: Some(1006),
                reason: String::new()
            }
            .metric_class(),
            "ws_closed"
        );
        assert_eq!(
            LlmError::WsLaneBusy("x".to_string()).metric_class(),
            "ws_lane_busy"
        );
        assert_eq!(
            LlmError::PreviousResponseNotFound("x".to_string()).metric_class(),
            "ws_prev_not_found"
        );
        assert_eq!(LlmError::WsLaneLimitReached.metric_class(), "ws_lane_limit");
    }

    #[test]
    fn ws_errors_are_not_context_length() {
        for err in [
            LlmError::WsConnect("x".to_string()),
            LlmError::WsClosed {
                code: None,
                reason: "x".to_string(),
            },
            LlmError::WsLaneBusy("x".to_string()),
            LlmError::PreviousResponseNotFound("x".to_string()),
            LlmError::WsLaneLimitReached,
        ] {
            assert!(!err.is_context_length_exceeded(), "{err:?}");
        }
    }
}
