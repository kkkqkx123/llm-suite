//! Frames, not semantics.
//!
//! A socket moves [`Outbound`] to the peer and [`Inbound`] to the consumer.
//! Neither carries a protocol vocabulary: `response.create`, `session.update`
//! and `KeepAlive` are all just `Text`, and a Deepgram audio upload is just
//! `Binary`. Deciding what a frame *means* is the caller's job.

use bytes::Bytes;

use crate::error::CloseInfo;

/// One frame to write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outbound {
    /// UTF-8 payload (JSON events, in every protocol except Deepgram's uplink).
    Text(String),
    /// Raw bytes (Deepgram live uplink, provider-specific binary).
    Binary(Bytes),
    /// Ping. Answered by the peer; the socket also sends pings on demand.
    Ping(Vec<u8>),
    /// Pong, normally queued by the reader in reply to a peer ping.
    Pong(Vec<u8>),
    /// Close handshake, optionally with an RFC 6455 code and reason.
    Close(Option<(u16, String)>),
}

impl Outbound {
    /// Convenience for a JSON event.
    pub fn text(value: impl Into<String>) -> Self {
        Self::Text(value.into())
    }

    /// Convenience for a binary payload.
    pub fn binary(value: impl Into<Bytes>) -> Self {
        Self::Binary(value.into())
    }

    /// Payload length, for the frame-size guard.
    pub fn len(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Binary(bytes) => bytes.len(),
            Self::Ping(payload) | Self::Pong(payload) => payload.len(),
            Self::Close(_) => 0,
        }
    }

    /// True when the frame carries no payload to measure.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True for the frames that end the socket.
    pub fn is_close(&self) -> bool {
        matches!(self, Self::Close(_))
    }
}

/// One frame as received.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inbound {
    /// UTF-8 payload.
    Text(String),
    /// Raw bytes. Never assumed to be UTF-8: some servers put JSON in a binary
    /// frame, others send audio.
    Binary(Bytes),
    /// Ping from the peer. The socket already answered it; the frame is
    /// reported so a caller can observe liveness.
    Ping(Vec<u8>),
    /// Pong from the peer.
    Pong(Vec<u8>),
    /// The socket is closed. Delivered exactly once, after every frame that
    /// preceded it.
    Closed(CloseInfo),
}

impl Inbound {
    /// A data frame (text or binary) as opposed to a control frame.
    pub fn is_data(&self) -> bool {
        matches!(self, Self::Text(_) | Self::Binary(_))
    }

    /// Payload length.
    pub fn len(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Binary(bytes) => bytes.len(),
            Self::Ping(payload) | Self::Pong(payload) => payload.len(),
            Self::Closed(_) => 0,
        }
    }

    /// True when the frame carries no payload.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True for the terminal notification.
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Closed(_))
    }

    /// The payload as UTF-8, for protocols that only ever send text.
    ///
    /// Returns `None` for binary payloads that are not valid UTF-8 — the
    /// caller decides whether that is a protocol error, a media frame or a
    /// reason to reset the session.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text.as_str()),
            Self::Binary(bytes) => std::str::from_utf8(bytes).ok(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_payloads_are_not_forced_through_utf8() {
        // 0xFF is never valid UTF-8; a protocol that carries audio must still
        // be able to see the bytes.
        let frame = Inbound::Binary(Bytes::from_static(&[0xff, 0xfe, 0x00]));
        assert!(frame.is_data());
        assert_eq!(frame.len(), 3);
        assert!(frame.as_str().is_none());
    }

    #[test]
    fn json_in_a_binary_frame_is_visible_as_text() {
        // Some gateways wrap JSON events in binary frames.
        let frame = Inbound::Binary(Bytes::from_static(br#"{"type":"x"}"#));
        assert_eq!(frame.as_str(), Some(r#"{"type":"x"}"#));
    }

    #[test]
    fn control_frames_are_never_data() {
        for frame in [
            Inbound::Ping(Vec::new()),
            Inbound::Pong(Vec::new()),
            Inbound::Closed(CloseInfo::local("bye")),
        ] {
            assert!(!frame.is_data(), "{frame:?}");
        }
        assert!(Inbound::Closed(CloseInfo::local("bye")).is_closed());
    }
}
