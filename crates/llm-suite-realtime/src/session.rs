//! One realtime session: a socket plus a small state machine and a protocol.
//!
//! A session owns exactly one connection (no pooling, no reconnect). The socket
//! was configured by the caller with `DropOldest` overflow and `Never` ageing;
//! audio frames are pushed with `try_send` so a slow network drops a stale
//! audio frame rather than blocking the capture thread or tearing the session
//! down. Control frames go through `send().await` and must be delivered.

use std::collections::VecDeque;
use std::time::Duration;

use llm_suite_socket::{
    AgingPolicy, Inbound, Outbound, OverflowPolicy, Socket, SocketConfig, TlsPolicy,
};
use llm_suite_types::AudioStreamFormat;
use tokio::time::Instant;

use crate::config::RealtimeConfig;
use crate::error::{from_socket, Result};
use crate::events::RealtimeEvent;
use crate::protocol::RealtimeProtocol;

/// Where a session is in its lifecycle. There is no `Reconnecting` state: the
/// provider owns the conversation state, so a dropped session is simply over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    Connecting,
    Open,
    Closing,
    Closed,
}

/// A live session bound to one protocol and one connection.
pub struct Session<P: RealtimeProtocol> {
    socket: Socket,
    protocol: P,
    config: RealtimeConfig,
    state: SessionState,
    pending: VecDeque<RealtimeEvent>,
    audio_dropped: u64,
    last_sent: Instant,
}

impl<P: RealtimeProtocol> Session<P> {
    /// Open a session: build the socket config from the shared transport
    /// settings, connect, then send the protocol's initial frames.
    pub async fn open(
        protocol: P,
        config: RealtimeConfig,
        validate_format: Option<AudioStreamFormat>,
    ) -> Result<Self> {
        config.validate()?;
        if let Some(host_format) = validate_format {
            let required = protocol.required_format(&config);
            if !required.matches(&host_format) {
                return Err(llm_suite_common::ProviderError::InvalidRequest(format!(
                    "audio format mismatch: protocol requires {required:?}, host supplied {host_format:?}; \
                     this library does not resample"
                )));
            }
        }
        let endpoint = protocol.endpoint(&config)?;
        let socket_config = SocketConfig {
            url: endpoint,
            headers: protocol.headers(&config),
            proxy: config.proxy.clone(),
            no_proxy: config.no_proxy.clone(),
            connect_timeout: config.connect_timeout_secs.map(Duration::from_secs),
            tls: if config.danger_accept_invalid_certs {
                TlsPolicy::AcceptInvalid
            } else {
                TlsPolicy::Verify
            },
            overflow: OverflowPolicy::DropOldest,
            aging: AgingPolicy::Never,
            ..SocketConfig::default()
        };
        let socket = Socket::connect(&socket_config).await.map_err(from_socket)?;
        let session = Self {
            socket,
            protocol,
            config,
            state: SessionState::Open,
            pending: VecDeque::new(),
            audio_dropped: 0,
            last_sent: Instant::now(),
        };
        for frame in session.protocol.initial_frames(&session.config)? {
            session.socket.send(frame).await.map_err(from_socket)?;
        }
        Ok(session)
    }

    /// The protocol value, for callers that need protocol-specific helpers
    /// (e.g. ElevenLabs `encode_text`, Gemini `turn_complete`).
    pub fn protocol(&self) -> &P {
        &self.protocol
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    pub fn config(&self) -> &RealtimeConfig {
        &self.config
    }

    /// Send a control frame, awaiting queue space. A full queue here is a real
    /// fault: control frames are small and must not be dropped.
    pub async fn send(&mut self, frame: Outbound) -> Result<()> {
        if self.state != SessionState::Open {
            return Err(llm_suite_common::ProviderError::InvalidRequest(
                "session is not open".into(),
            ));
        }
        self.socket.send(frame).await.map_err(from_socket)?;
        self.last_sent = Instant::now();
        Ok(())
    }

    /// Push an audio chunk without blocking. Full queue → drop this frame and
    /// count it; the next chunk will still be accepted.
    pub fn push_audio(&mut self, chunk: &[u8]) -> Result<()> {
        if self.state != SessionState::Open {
            return Err(llm_suite_common::ProviderError::InvalidRequest(
                "session is not open".into(),
            ));
        }
        let frame = self.protocol.encode_audio(chunk)?;
        match self.socket.try_send(frame) {
            Ok(()) => {
                self.last_sent = Instant::now();
                Ok(())
            }
            Err(llm_suite_socket::SocketError::Backpressure { .. }) => {
                self.audio_dropped += 1;
                tracing::warn!(
                    dropped = self.audio_dropped,
                    "realtime audio frame dropped (queue full)"
                );
                Ok(())
            }
            Err(err) => Err(from_socket(err)),
        }
    }

    /// Number of audio frames dropped because the outbound queue was full.
    pub fn dropped_frames(&self) -> u64 {
        self.audio_dropped + self.socket.handle().dropped_frames()
    }

    /// Pull the next neutral event. Applies the protocol's keepalive: when the
    /// session has been idle for the configured interval, a text keepalive is
    /// queued before waiting for the next frame.
    pub async fn next_event(&mut self) -> Option<Result<RealtimeEvent>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(Ok(event));
            }
            if self.state == SessionState::Closed {
                return None;
            }
            self.maybe_keepalive();
            match self.socket.recv().await {
                Some(Ok(Inbound::Closed(info))) => {
                    self.state = SessionState::Closed;
                    let error = from_socket(llm_suite_socket::SocketError::Closed(info));
                    return Some(Err(error));
                }
                Some(Ok(frame)) => match self.protocol.decode(&frame) {
                    Ok(events) => self.pending.extend(events),
                    Err(err) => return Some(Err(err)),
                },
                Some(Err(err)) => {
                    self.state = SessionState::Closed;
                    return Some(Err(from_socket(err)));
                }
                None => {
                    self.state = SessionState::Closed;
                    return None;
                }
            }
        }
    }

    fn maybe_keepalive(&mut self) {
        let Some(interval) = self.config.keepalive_interval() else {
            return;
        };
        if self.last_sent.elapsed() < interval {
            return;
        }
        if let Some(frame) = self.protocol.idle_frame(self.last_sent.elapsed()) {
            // Keepalive is best-effort: try_send avoids blocking the consumer,
            // and a full queue means traffic is flowing anyway (no idle needed).
            if self.socket.try_send(frame).is_ok() {
                self.last_sent = Instant::now();
            }
        }
    }

    /// Close the session cleanly. Idempotent.
    pub async fn close(&mut self) -> Result<()> {
        if self.state == SessionState::Closed || self.state == SessionState::Closing {
            return Ok(());
        }
        self.state = SessionState::Closing;
        if let Err(err) = self
            .socket
            .send(Outbound::Close(Some((1000, "session closed".into()))))
            .await
        {
            tracing::debug!(error = %err, "realtime close frame failed");
        }
        self.socket.close();
        self.state = SessionState::Closed;
        Ok(())
    }
}
