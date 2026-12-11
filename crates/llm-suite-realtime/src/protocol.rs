//! Protocol implementations and the trait they share.
//!
//! A [`RealtimeProtocol`] turns wire frames into [`RealtimeEvent`]s and back.
//! It holds no connection and no mutable session state — the socket and the
//! state machine live in [`crate::session::Session`] — so one protocol value
//! can be shared across sessions and unit-tested purely from fixtures.

use std::time::Duration;

use llm_suite_socket::{Inbound, Outbound};
use llm_suite_types::AudioStreamFormat;

use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::events::RealtimeEvent;

pub(crate) mod helpers;
pub mod deepgram_live;
pub mod elevenlabs_ws;
pub mod gemini_live;
pub mod openai_realtime;
pub mod openai_transcription;

/// The static description of one realtime wire protocol.
///
/// Not object-safe (associated `Config`) on purpose: protocols are chosen at
/// compile time and dispatched through the config's `protocol` kind, not
/// stored as `dyn`. That keeps every method monomorphised and the config a
/// single `RealtimeConfig` at the public boundary.
pub trait RealtimeProtocol: Send + Sync + 'static {
    /// Derive the `ws(s)` endpoint (query included) from the config.
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String>;

    /// Handshake headers (auth + identity), keyed by header name.
    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)>;

    /// Frames to send immediately after connect (`session.update`/`setup`, or
    /// none for query-configured protocols such as Deepgram).
    fn initial_frames(&self, cfg: &RealtimeConfig) -> Result<Vec<Outbound>> {
        let _ = cfg;
        Ok(Vec::new())
    }

    /// Encode one audio chunk as an uplink frame. Deepgram returns
    /// [`Outbound::Binary`]; base64 protocols return a JSON [`Outbound::Text`].
    fn encode_audio(&self, chunk: &[u8]) -> Result<Outbound>;

    /// Decode one downlink frame into zero or more neutral events. Unknown
    /// events are ignored (not errors) so providers can add bookkeeping frames
    /// without breaking a running session.
    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>>;

    /// Application-level keepalive frame, when the protocol needs one.
    fn idle_frame(&self, idle: Duration) -> Option<Outbound> {
        let _ = idle;
        None
    }

    /// Audio parameters the host must supply, checked at session start.
    fn required_format(&self, cfg: &RealtimeConfig) -> AudioStreamFormat {
        cfg.required_format()
    }

    /// Whether this protocol speaks text-framed JSON audio (all but Deepgram).
    fn audio_is_base64(&self) -> bool {
        true
    }
}
