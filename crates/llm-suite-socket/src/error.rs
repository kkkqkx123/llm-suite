//! The error surface of one WebSocket socket.
//!
//! Deliberately independent of `llm-suite-types`/`llm-suite-codec`: a socket
//! knows about frames, tunnels and close codes, never about `LlmError` or
//! audio. Every consumer maps this onto its own error type (the LLM client
//! onto `LlmError`, the capability crates onto `ProviderError`), which is what
//! keeps this crate usable from a capability crate that does not carry the
//! chat stack.

/// A close notification, whether it arrived from the peer or was decided
/// locally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseInfo {
    /// RFC 6455 close code, when the peer sent one.
    pub code: Option<u16>,
    /// Human-readable reason. Never contains handshake headers.
    pub reason: String,
    /// True when this side initiated the close.
    pub local: bool,
}

impl CloseInfo {
    /// The socket was closed locally (`close()` or a failed write).
    pub fn local(reason: impl Into<String>) -> Self {
        Self {
            code: Some(1000),
            reason: reason.into(),
            local: true,
        }
    }

    /// The peer closed the socket.
    pub fn remote(code: Option<u16>, reason: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
            local: false,
        }
    }
}

impl std::fmt::Display for CloseInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(code) => write!(f, "{} ({code})", self.reason),
            None => write!(f, "{}", self.reason),
        }
    }
}

/// Everything a socket operation can fail with.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum SocketError {
    /// DNS, TCP, TLS or the HTTP 101 upgrade failed. Always safe to retry.
    #[error("websocket connect failed: {0}")]
    Connect(String),
    /// The proxy handshake failed. The message never carries the proxy URL
    /// (it commonly contains credentials).
    #[error("proxy error: {0}")]
    Proxy(String),
    /// The socket is closed; nothing more can be sent or received.
    #[error("websocket closed: {0}")]
    Closed(CloseInfo),
    /// An outbound or inbound queue is full.
    #[error("websocket {queue} queue is full")]
    Backpressure {
        /// `"outbound"` or `"inbound"`.
        queue: &'static str,
    },
    /// A frame exceeded the configured limit.
    #[error("websocket frame of {size} bytes exceeds the {max}-byte limit")]
    FrameTooLarge {
        /// Observed size in bytes.
        size: usize,
        /// Configured ceiling in bytes.
        max: usize,
    },
    /// The transport reported an I/O error.
    #[error("websocket io error: {0}")]
    Io(String),
    /// A connection phase did not finish in time.
    #[error("websocket {phase} timed out after {ms}ms")]
    Timeout {
        /// `"connect"`, `"upgrade"`, `"send"` or `"recv"`.
        phase: &'static str,
        /// Elapsed budget in milliseconds.
        ms: u64,
    },
}

impl SocketError {
    /// The close code this error implies, if any.
    pub fn close_code(&self) -> Option<u16> {
        match self {
            Self::Closed(info) => info.code,
            _ => None,
        }
    }

    /// True when the error means the socket is gone (as opposed to a frame
    /// that was refused while the socket stayed usable).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Closed(_) | Self::Io(_) | Self::Connect(_) | Self::Proxy(_)
        )
    }
}

/// Result alias for socket operations.
pub type SocketResult<T> = Result<T, SocketError>;
