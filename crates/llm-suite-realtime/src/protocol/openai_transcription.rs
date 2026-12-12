//! OpenAI Realtime API — transcription-only session.
//!
//! Same socket and uplink as the full Realtime protocol, but the session is
//! declared `type: "transcription"`, no `response.create` is ever sent, and
//! the server emits `conversation.item.input_audio_transcription.*` events
//! (the `.completed` form carries detected `languages`). Audio output, tool
//! calls and turn-level usage therefore never appear here.

use llm_suite_types::AudioStreamFormat;

use super::helpers::encode_base64;
use super::openai_realtime::OpenAiRealtime;
use super::RealtimeProtocol;
use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::events::RealtimeEvent;
use llm_suite_socket::{Inbound, Outbound};

pub struct OpenAiTranscription;

impl RealtimeProtocol for OpenAiTranscription {
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String> {
        OpenAiRealtime.endpoint(cfg)
    }

    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)> {
        OpenAiRealtime.headers(cfg)
    }

    fn initial_frames(&self, cfg: &RealtimeConfig) -> Result<Vec<Outbound>> {
        let update = serde_json::json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "model": cfg.model,
                "input_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": match cfg.turn_detection {
                    crate::config::TurnDetection::Server => serde_json::json!({"type": "server_vad"}),
                    _ => serde_json::json!(null),
                },
            }
        });
        Ok(vec![Outbound::text(update.to_string())])
    }

    fn encode_audio(&self, chunk: &[u8]) -> Result<Outbound> {
        Ok(Outbound::text(
            serde_json::json!({
                "type": "input_audio_buffer.append",
                "audio": encode_base64(chunk),
            })
            .to_string(),
        ))
    }

    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>> {
        // Reuse the full protocol's decoder; it already maps the transcription
        // events, session identity, speech boundaries and errors. Events that
        // only make sense in conversation mode simply never arrive on a
        // transcription session, so no filtering is needed.
        OpenAiRealtime.decode(frame)
    }

    fn required_format(&self, _cfg: &RealtimeConfig) -> AudioStreamFormat {
        AudioStreamFormat::openai_realtime()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RealtimeProtocolKind;

    #[test]
    fn initial_update_declares_transcription_session() {
        let cfg = RealtimeConfig::new(
            "https://api.openai.com",
            "gpt-4o-transcribe",
            RealtimeProtocolKind::OpenAiTranscription,
        );
        let frames = OpenAiTranscription.initial_frames(&cfg).unwrap();
        let Outbound::Text(text) = &frames[0] else {
            panic!("text expected")
        };
        let json: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(json["session"]["type"], "transcription");
        assert!(json["session"].get("modalities").is_none());
    }
}
