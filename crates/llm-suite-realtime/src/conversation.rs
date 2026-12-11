//! Full-duplex voice conversation (voice agent) over a realtime session.
//!
//! This is a thin wrapper over [`Session`] that adds the two interruption
//! primitives a host needs — `cancel_response()` and `truncate_audio()` — and
//! forwards neutral events unchanged. VAD decisions, barge-in policy and
//! playback scheduling stay with the host.

use llm_suite_socket::Outbound;

use crate::error::Result;
use crate::events::RealtimeEvent;
use crate::protocol::RealtimeProtocol;
use crate::session::Session;

/// A full-duplex voice conversation bound to one session.
pub struct VoiceAgent<P: RealtimeProtocol> {
    session: Session<P>,
}

impl<P: RealtimeProtocol> VoiceAgent<P> {
    pub fn new(session: Session<P>) -> Self {
        Self { session }
    }

    pub fn session(&self) -> &Session<P> {
        &self.session
    }

    /// Push user audio.
    pub async fn push_audio(&mut self, pcm: &[u8]) -> Result<()> {
        self.session.push_audio(pcm)
    }

    /// Send a text message into the conversation (supported by OpenAI/Gemini).
    pub async fn send_text(&mut self, text: &str) -> Result<()> {
        let frame = Outbound::text(
            serde_json::json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }
            })
            .to_string(),
        );
        self.session.send(frame).await
    }

    /// Ask the model to start a response (after text/audio items are queued).
    pub async fn request_response(&mut self) -> Result<()> {
        self.session
            .send(Outbound::text(r#"{"type":"response.create"}"#))
            .await
    }

    /// Best-effort interruption: tell the provider to stop the current reply.
    /// The server may finish a few buffered tokens; hosts must tolerate a small
    /// residual `TurnDone.usage` after a cancel.
    pub async fn cancel_response(&mut self) -> Result<()> {
        self.session
            .send(Outbound::text(r#"{"type":"response.cancel"}"#))
            .await
    }

    /// Tell the provider how much of an audio item was actually played, so it
    /// can drop the unheard tail from the conversation context (barge-in).
    pub async fn truncate_audio(&mut self, item_id: &str, played_ms: u64) -> Result<()> {
        let frame = Outbound::text(
            serde_json::json!({
                "type": "conversation.item.truncate",
                "item_id": item_id,
                "audio_end_ms": played_ms,
            })
            .to_string(),
        );
        self.session.send(frame).await
    }

    /// Pull the next neutral event.
    pub async fn next_event(&mut self) -> Option<Result<RealtimeEvent>> {
        self.session.next_event().await
    }

    pub async fn close(&mut self) -> Result<()> {
        self.session.close().await
    }
}
