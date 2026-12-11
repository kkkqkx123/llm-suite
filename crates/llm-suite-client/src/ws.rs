//! WebSocket transport for the OpenAI Responses API.
//!
//! Compiled only behind the `ws` feature. The module keeps four concerns
//! apart, mirroring the reference implementation's layering:
//!
//! | file | responsibility |
//! |---|---|
//! | `connection` | handshake, hub task, lane routing, connection ageing |
//! | `lane` | lane registry, in-flight guard, frame routing by `stream_id` |
//! | `stream` | `WsMessageStream`: frames in, `MessageStreamEvent`s out |
//! | `pool` | per-profile connection reuse and rotation |
//!
//! Socket-level work (proxy routing, TLS policy, the reader/writer pair,
//! ping/pong, queue overflow) lives in `llm-suite-socket`; this module is the
//! Responses protocol on top of it.
//!
//! The transport deliberately has no retry loop of its own: the caller's
//! `generate_stream` already wraps one call in the retry policy, and only a
//! failure *before* the first delta is safe to retry. Anything after that
//! cannot be replayed — the server does not restore connection-local state on
//! reconnect — so replaying would duplicate tokens, cost and tool calls.

pub mod connection;
pub mod lane;
pub mod pool;
pub mod stream;

pub use connection::{WsConnectConfig, WsConnection, WsOptions};
// Re-exported so the gateway can stage a TLS policy (e.g. a self-signed local
// endpoint) without taking a direct dependency on the socket crate.
pub use llm_suite_socket::TlsPolicy;
pub use lane::{LaneGuard, LaneLimit};
pub use pool::{WsPool, WsPoolEntry};
pub use stream::WsMessageStream;

use std::sync::Arc;

use llm_suite_codec::LlmCodec;

/// Everything needed to open (or reuse) a socket for one profile.
///
/// Held by `LlmClientImpl` through the gateway so connecting stays lazy: a
/// profile that never streams never opens a socket.
#[derive(Clone)]
pub struct WsConnector {
    pool: Arc<WsPool>,
    key: String,
    config: WsConnectConfig,
    options: WsOptions,
    /// Fall back to the HTTP path when the socket cannot be established at
    /// all. Never applied once a `response.create` has been written.
    fallback_to_http: bool,
}

impl WsConnector {
    pub fn new(
        pool: Arc<WsPool>,
        key: String,
        config: WsConnectConfig,
        fallback_to_http: bool,
    ) -> Self {
        Self {
            pool,
            key,
            config,
            options: WsOptions::default(),
            fallback_to_http,
        }
    }

    /// Attach socket-level options (currently only the TLS policy).
    ///
    /// Separate from `new` so the gateway can opt into an unverified local
    /// endpoint without every other caller having to name a TLS policy.
    pub fn with_options(mut self, options: WsOptions) -> Self {
        self.options = options;
        self
    }

    /// Reuse a live connection for this key or establish a new one.
    pub async fn connect(
        &self,
        codec: Arc<dyn LlmCodec>,
    ) -> llm_suite_codec::error::LlmResult<Arc<WsConnection>> {
        self.pool
            .get_or_connect_with(
                self.key.as_str(),
                self.config.clone(),
                codec,
                self.options,
            )
            .await
    }

    /// True when a connect failure may transparently degrade to HTTP.
    pub fn falls_back_to_http(&self) -> bool {
        self.fallback_to_http
    }

    /// Cache key this connector is pooled under (used by metrics and eviction).
    pub fn key(&self) -> &str {
        self.key.as_str()
    }
}

impl std::fmt::Debug for WsConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The config holds handshake headers (credentials), so only the
        // routing material is rendered.
        f.debug_struct("WsConnector")
            .field("key", &self.key)
            .field("endpoint", &self.config.endpoint)
            .field("tls", &self.options.tls)
            .field("fallback_to_http", &self.fallback_to_http)
            .finish()
    }
}
