//! Errors for realtime sessions.
//!
//! `RealtimeError` is an alias of the workspace `ProviderError` so a host that
//! already handles transcription/speech errors needs no new error arm. The
//! socket's own error type converts into it with the socket close detail kept
//! intact (so a server-initiated `1008`/`1011` stays distinguishishable from a
//! network fault).

use llm_suite_common::ProviderError;
use llm_suite_socket::{CloseInfo, SocketError};

pub type Result<T> = std::result::Result<T, RealtimeError>;
pub type RealtimeError = ProviderError;

/// Map a socket failure into the provider error envelope.
///
/// Normal-close is not an error in itself — callers inspect the `CloseInfo`
/// through [`close_code`] and decide whether the session ended cleanly.
pub fn from_socket(error: SocketError) -> RealtimeError {
    match error {
        SocketError::Connect(message) => {
            ProviderError::Transport(format!("realtime websocket connect failed: {message}"))
        }
        SocketError::Proxy(message) => {
            ProviderError::Transport(format!("realtime websocket proxy failed: {message}"))
        }
        SocketError::Closed(info) => ProviderError::Transport(match info.code {
            Some(code) => format!(
                "realtime websocket closed code={code} reason={}",
                info.reason
            ),
            None => format!("realtime websocket closed code=none reason={}", info.reason),
        }),
        SocketError::Backpressure { queue } => {
            ProviderError::Transport(format!("realtime websocket {queue} queue is full"))
        }
        SocketError::FrameTooLarge { size, max } => {
            ProviderError::Transport(format!("realtime frame too large ({size} > {max} bytes)"))
        }
        SocketError::Io(message) => ProviderError::Transport(message),
        SocketError::Timeout { phase, ms } => {
            tracing::debug!(phase, ms, "realtime socket phase timed out");
            ProviderError::Timeout
        }
    }
}

/// Extract the close code from an error produced by [`from_socket`], when the
/// failure was a server-initiated close. Hosts use this to decide whether to
/// open a fresh session (e.g. a provider's session-length limit) instead of
/// treating the drop as a transient network fault to retry.
pub fn close_code(error: &RealtimeError) -> Option<u16> {
    let text = error.to_string();
    let code = text.split("code=").nth(1)?.split_whitespace().next()?;
    code.parse().ok()
}

/// A clean close descriptor, re-exported for callers that inspect close
/// reasons directly from the session event stream.
pub type SessionClose = CloseInfo;
