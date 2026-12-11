//! Realtime speech sessions over WebSocket.
//!
//! This crate turns the protocol-agnostic [`llm_suite_socket::Socket`] into
//! three ready-to-use session shapes:
//!
//! * [`LiveTranscriber`] — push PCM audio, receive the same `TranscriptEvent`
//!   stream the HTTP ASR path uses.
//! * [`LiveSynthesizer`] — push text, receive audio fragments.
//! * [`VoiceAgent`] — full-duplex conversation with interruption primitives.
//!
//! It deliberately depends on neither `llm-suite-codec` nor `llm-suite-client`:
//! R1 pushed the socket down so a realtime session would not pull in the whole
//! chat stack. The provider-specific field mapping lives in [`protocol`], the
//! connection lifecycle in [`session`], and the host-facing shapes in the
//! three modules above.
//!
//! ```no_run
//! use llm_suite_realtime::{RealtimeConfig, RealtimeProtocolKind, open_transcriber};
//! use llm_suite_types::AudioStreamFormat;
//!
//! # async fn run() -> Result<(), llm_suite_common::ProviderError> {
//! let cfg = RealtimeConfig::new(
//!     "https://api.deepgram.com",
//!     "nova-2",
//!     RealtimeProtocolKind::DeepgramLive,
//! );
//! let format = cfg.required_format();
//! let mut transcriber = open_transcriber(cfg, Some(AudioStreamFormat::pcm16(16_000, 1))).await?;
//! transcriber.push_audio(b"pcm bytes").await?;
//! # let _ = format;
//! # Ok(())
//! # }
//! ```

pub mod config;
pub mod conversation;
pub mod error;
pub mod events;
pub mod protocol;
pub mod session;
pub mod synthesize;
pub mod transcribe;

pub use config::{RealtimeConfig, RealtimeProtocolKind, TurnDetection};
pub use conversation::VoiceAgent;
pub use error::{close_code, from_socket, RealtimeError, Result};
pub use events::RealtimeEvent;
pub use protocol::RealtimeProtocol;
pub use session::{Session, SessionState};
pub use synthesize::LiveSynthesizer;
pub use transcribe::LiveTranscriber;

use llm_suite_types::AudioStreamFormat;

/// Open a live transcription session for the protocol named in `cfg`.
///
/// `host_format`, when given, is checked against the protocol's required PCM
/// parameters at open time; a mismatch is an explicit error instead of the
/// "wrong pitch" failure that silent resampling expectations produce.
pub async fn open_transcriber(
    cfg: RealtimeConfig,
    host_format: Option<AudioStreamFormat>,
) -> Result<LiveTranscriber<protocol::deepgram_live::DeepgramLive>> {
    // The concrete type differs by protocol, so this convenience constructor
    // is typed for Deepgram (the most common live-ASR choice). Other protocols
    // are opened by constructing a `Session` with their protocol value, which
    // keeps the return type concrete and monomorphised.
    let session = Session::open(protocol::deepgram_live::DeepgramLive, cfg, host_format).await?;
    Ok(LiveTranscriber::new(session))
}
