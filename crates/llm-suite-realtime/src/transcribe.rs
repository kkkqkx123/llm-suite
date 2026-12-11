//! Live transcription over a realtime session.
//!
//! Maps neutral [`RealtimeEvent::InputTranscript`] events onto the existing
//! [`TranscriptEvent`] vocabulary so a host moving from HTTP SSE streaming to
//! a WebSocket session keeps the same consumption code. The only new signal is
//! speech start/stop, exposed as a synchronous boolean probe rather than a new
//! event variant.

use llm_suite_transcription::stream::TranscriptEvent;
use llm_suite_transcription::types::TranscriptionSegment;
use llm_suite_types::AudioUsage;

use crate::error::Result;
use crate::events::RealtimeEvent;
use crate::protocol::RealtimeProtocol;
use crate::session::Session;

/// A live speech-to-text session.
pub struct LiveTranscriber<P: RealtimeProtocol> {
    session: Session<P>,
    transcript: String,
    last_usage: Option<AudioUsage>,
    speech_active: bool,
}

impl<P: RealtimeProtocol> LiveTranscriber<P> {
    pub fn new(session: Session<P>) -> Self {
        Self {
            session,
            transcript: String::new(),
            last_usage: None,
            speech_active: false,
        }
    }

    pub fn session(&self) -> &Session<P> {
        &self.session
    }

    /// Push one PCM chunk to the provider.
    pub async fn push_audio(&mut self, pcm: &[u8]) -> Result<()> {
        self.session.push_audio(pcm)
    }

    /// Ask the provider to end the current turn (client-side turn detection).
    /// For protocols without an explicit commit frame this is a no-op.
    pub async fn commit(&mut self) -> Result<()> {
        if self.session.protocol().audio_is_base64() {
            // OpenAI-style protocols accept `input_audio_buffer.commit`;
            // Deepgram (binary uplink) has `Finalize`, handled by the session's
            // protocol helper through the generic control-frame path.
            let frame = llm_suite_socket::Outbound::text(
                r#"{"type":"input_audio_buffer.commit"}"#,
            );
            self.session.send(frame).await
        } else {
            let frame = llm_suite_socket::Outbound::text(r#"{"type":"Finalize"}"#);
            self.session.send(frame).await
        }
    }

    /// True once the provider reported speech starting and not yet stopping.
    pub fn is_speaking(&self) -> bool {
        self.speech_active
    }

    /// Last usage reported by a completed turn.
    pub fn usage(&self) -> Option<&AudioUsage> {
        self.last_usage.as_ref()
    }

    /// Pull the next transcription event, translating neutral events and
    /// skipping those with no transcript meaning.
    pub async fn next_event(&mut self) -> Option<Result<TranscriptEvent>> {
        while let Some(result) = self.session.next_event().await {
            match result {
                Ok(event) => match self.map_event(event) {
                    Some(transcript) => return Some(Ok(transcript)),
                    None => continue,
                },
                Err(err) => return Some(Err(err)),
            }
        }
        None
    }

    fn map_event(&mut self, event: RealtimeEvent) -> Option<TranscriptEvent> {
        match event {
            RealtimeEvent::SpeechStarted => {
                self.speech_active = true;
                None
            }
            RealtimeEvent::SpeechStopped => {
                self.speech_active = false;
                None
            }
            RealtimeEvent::InputTranscript {
                text,
                is_final,
                item_id,
            } => {
                if is_final {
                    self.transcript.push_str(&text);
                    // Realtime providers do not report numeric segment ids or
                    // timing; the string item id stays on the Delta variant.
                    let _ = item_id;
                    Some(TranscriptEvent::Segment(TranscriptionSegment {
                        id: None,
                        start: 0.0,
                        end: 0.0,
                        text,
                        avg_logprob: None,
                        no_speech_prob: None,
                        speaker: None,
                    }))
                } else {
                    Some(TranscriptEvent::Delta {
                        text,
                        segment_id: item_id,
                    })
                }
            }
            RealtimeEvent::TurnDone { usage, .. } => {
                self.last_usage = usage.clone();
                Some(TranscriptEvent::Done {
                    text: std::mem::take(&mut self.transcript),
                    usage,
                })
            }
            _ => None,
        }
    }

    /// Close the underlying session.
    pub async fn close(&mut self) -> Result<()> {
        self.session.close().await
    }
}
