//! Live text-to-speech over a stream-input session (ElevenLabs).
//!
//! Text fragments go up with `push_text`; an empty fragment flushes. Audio
//! bytes come back as `OutputAudio` events. The host owns playback timing.

use bytes::Bytes;
use llm_suite_types::AudioUsage;

use crate::error::Result;
use crate::events::RealtimeEvent;
use crate::protocol::elevenlabs_ws::ElevenLabsStreamInput;
use crate::session::Session;

/// A live synthesis session. Bound to ElevenLabs' stream-input protocol, whose
/// `encode_text` helper produces the uplink frames.
pub struct LiveSynthesizer {
    session: Session<ElevenLabsStreamInput>,
    last_usage: Option<AudioUsage>,
}

impl LiveSynthesizer {
    pub fn new(session: Session<ElevenLabsStreamInput>) -> Self {
        Self {
            session,
            last_usage: None,
        }
    }

    /// Send a text fragment to synthesize.
    pub async fn push_text(&mut self, text: &str) -> Result<()> {
        self.session
            .send(ElevenLabsStreamInput::encode_text(text))
            .await
    }

    /// Flush the stream: synthesis of everything sent so far is finalized.
    pub async fn flush(&mut self) -> Result<()> {
        self.session
            .send(ElevenLabsStreamInput::encode_text(""))
            .await
    }

    /// Pull the next audio fragment. Text/other events are skipped; an end of
    /// turn marks the reply complete but is not an audio fragment.
    pub async fn next_audio(&mut self) -> Option<Result<Bytes>> {
        while let Some(result) = self.session.next_event().await {
            match result {
                Ok(RealtimeEvent::OutputAudio { bytes, .. }) => return Some(Ok(bytes)),
                Ok(RealtimeEvent::TurnDone { usage, .. }) => {
                    if usage.is_some() {
                        self.last_usage = usage;
                    }
                    continue;
                }
                Ok(_) => continue,
                Err(err) => return Some(Err(err)),
            }
        }
        None
    }

    pub fn usage(&self) -> Option<&AudioUsage> {
        self.last_usage.as_ref()
    }

    pub async fn close(&mut self) -> Result<()> {
        self.session.close().await
    }
}
