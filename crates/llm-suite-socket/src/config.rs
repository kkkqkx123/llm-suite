//! Socket configuration: everything the wire needs and nothing about the
//! protocol that runs on top of it.
//!
//! The defaults are the behaviour the Responses transport had before this
//! crate existed (64-deep outbound queue, 512-deep inbound, fail the turn on
//! overflow), so adopting the crate is not a behaviour change by itself.

use std::time::Duration;

/// How to verify the server certificate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TlsPolicy {
    /// Normal WebSocket client verification (rustls + webpki roots).
    #[default]
    Verify,
    /// Accept any certificate. Needed for local endpoints — whisper.cpp,
    /// Kokoro-FastAPI, llama.cpp server and most self-hosted realtime
    /// gateways present self-signed certificates — and therefore an explicit
    /// opt-in, never a fallback.
    AcceptInvalid,
}

/// What to do when a queue is full.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OverflowPolicy {
    /// Fail the current turn. Correct when every frame matters: a dropped
    /// Responses frame corrupts the assembled snapshot.
    #[default]
    FailTurn,
    /// Drop the oldest *data* frame and keep the newest. Correct for media:
    /// a 20 ms audio frame that arrives too late is worthless, and stalling or
    /// failing the whole session over it is worse. Control frames (ping, pong,
    /// close) are never dropped.
    DropOldest,
}

/// When a socket should be considered too old to keep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AgingPolicy {
    /// Rotate proactively after the given age. The server drops a socket at
    /// 60 minutes regardless of traffic, so a caller that reuses connections
    /// wants to be well below that.
    RotateAfter(Duration),
    /// Never age out. A realtime voice session is one connection for its whole
    /// life; rotating it mid-sentence is worse than the server's own limit.
    #[default]
    Never,
}

impl AgingPolicy {
    /// True once `age` has passed the rotation point.
    pub fn expired(&self, age: Duration) -> bool {
        match self {
            Self::RotateAfter(limit) => age >= *limit,
            Self::Never => false,
        }
    }
}

/// Everything needed to open one socket.
#[derive(Debug, Clone)]
pub struct SocketConfig {
    /// `ws://` or `wss://` URL, query included.
    pub url: String,
    /// Handshake headers. The socket drops the RFC 6455 reserved ones
    /// (`Host`, `Connection`, `Upgrade`, `Sec-WebSocket-*`, `Content-*`)
    /// because the handshake generates them itself.
    pub headers: Vec<(String, String)>,
    /// Proxy URL for the tunnel (`http://`, `socks5://`, `socks5h://`).
    pub proxy: Option<String>,
    /// Hosts that must bypass `proxy`.
    pub no_proxy: Vec<String>,
    /// DNS + TCP + TLS + upgrade budget. `None` keeps the OS defaults.
    pub connect_timeout: Option<Duration>,
    /// Certificate policy.
    pub tls: TlsPolicy,
    /// Largest accepted or sent frame. `None` uses the tungstenite default
    /// (64 MiB), which is far too generous for an event stream: one hostile
    /// frame would be buffered whole.
    pub max_frame_bytes: Option<usize>,
    /// Depth of the outbound queue. Default 64.
    pub outbound_capacity: usize,
    /// Depth of the inbound queue. Default 512 (the Responses lane buffer);
    /// a realtime session uses far less because it drains continuously.
    pub inbound_capacity: usize,
    /// Queue-full behaviour.
    pub overflow: OverflowPolicy,
    /// Rotation policy.
    pub aging: AgingPolicy,
}

impl Default for SocketConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            headers: Vec::new(),
            proxy: None,
            no_proxy: Vec::new(),
            connect_timeout: None,
            tls: TlsPolicy::default(),
            max_frame_bytes: None,
            outbound_capacity: DEFAULT_OUTBOUND_CAPACITY,
            inbound_capacity: DEFAULT_INBOUND_CAPACITY,
            overflow: OverflowPolicy::default(),
            aging: AgingPolicy::default(),
        }
    }
}

impl SocketConfig {
    /// A config that only carries the URL; every other knob keeps its default.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            ..Default::default()
        }
    }

    /// Outbound queue depth used when `outbound_capacity` is left at zero.
    pub fn outbound_capacity(&self) -> usize {
        self.outbound_capacity.max(1)
    }

    /// Inbound queue depth used when `inbound_capacity` is left at zero.
    pub fn inbound_capacity(&self) -> usize {
        self.inbound_capacity.max(1)
    }
}

/// Default outbound queue depth: one control frame per turn never fills it,
/// and a full queue therefore means the writer task is wedged.
pub const DEFAULT_OUTBOUND_CAPACITY: usize = 64;

/// Default inbound queue depth, matching the Responses lane buffer.
pub const DEFAULT_INBOUND_CAPACITY: usize = 512;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_reproduce_the_previous_responses_behaviour() {
        let config = SocketConfig::new("wss://gw.test/v1/responses");
        assert_eq!(config.outbound_capacity(), 64);
        assert_eq!(config.inbound_capacity(), 512);
        assert_eq!(config.overflow, OverflowPolicy::FailTurn);
        assert_eq!(config.tls, TlsPolicy::Verify);
        assert!(!config.aging.expired(Duration::from_secs(24 * 3600)));
    }

    #[test]
    fn rotate_after_expires_but_never_does_not() {
        let rotate = AgingPolicy::RotateAfter(Duration::from_secs(60));
        assert!(!rotate.expired(Duration::from_secs(59)));
        assert!(rotate.expired(Duration::from_secs(60)));
        assert!(!AgingPolicy::Never.expired(Duration::from_secs(u32::MAX as u64)));
    }

    #[test]
    fn a_zero_capacity_is_clamped_instead_of_deadlocking() {
        let mut config = SocketConfig::new("ws://x");
        config.outbound_capacity = 0;
        config.inbound_capacity = 0;
        assert_eq!(config.outbound_capacity(), 1);
        assert_eq!(config.inbound_capacity(), 1);
    }
}
