//! ElevenLabs stream-input text-to-speech.
//!
//! Uplink is JSON text carrying text fragments; an empty `text` on the final
//! frame flushes synthesis. Downlink `audio` frames are base64 MP3 fragments,
//! with `alignment` carrying word timings and `isFinal` marking the last one.

use llm_suite_common::ProviderError;
use llm_suite_socket::{Inbound, Outbound};
use llm_suite_types::{AudioFormat, AudioStreamFormat};

use super::helpers::{append_query, decode_base64, json_from_frame, ws_endpoint};
use super::RealtimeProtocol;
use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::events::RealtimeEvent;

pub struct ElevenLabsStreamInput;

/// The audio format used for the output of a stream-input session. MP3 at the
/// common 44.1 kHz/128 kbps preset; the format name is kept in `encoding` so a
/// host can decode fragments with a standard MP3 decoder.
fn output_format() -> AudioStreamFormat {
    AudioStreamFormat {
        sample_rate: 44_100,
        bits_per_sample: 16,
        channels: 1,
        encoding: AudioFormat::Mp3.extension().to_string(),
    }
}

impl RealtimeProtocol for ElevenLabsStreamInput {
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String> {
        let base = ws_endpoint(&cfg.base_url)?;
        let base = format!("{base}/v1/text-to-speech/{}/stream-input", cfg.model);
        let mut params = cfg.query_params.clone();
        params
            .entry("output_format".into())
            .or_insert_with(|| "mp3_44100_128".into());
        Ok(append_query(&base, &params))
    }

    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        if let Some(key) = &cfg.api_key {
            // The stream-input protocol also accepts the key in the first
            // frame; the header form is preferred so credentials stay out of
            // payload logs.
            headers.push((
                cfg.api_key_header
                    .clone()
                    .unwrap_or_else(|| "xi-api-key".to_string()),
                key.clone(),
            ));
        }
        for (name, value) in &cfg.headers {
            headers.push((name.clone(), value.clone()));
        }
        headers
    }

    fn initial_frames(&self, cfg: &RealtimeConfig) -> Result<Vec<Outbound>> {
        // The first frame opens the stream with generation settings and, when
        // no header was supplied, the API key.
        let mut frame = serde_json::json!({
            "text": " ",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.8},
        });
        if cfg.api_key.is_some() && cfg.api_key_header.is_none() {
            // Header takes precedence; only inline the key when no header was
            // chosen (matches the provider's documented first-frame option).
            frame["xi_api_key"] = serde_json::json!(cfg.api_key.as_deref().unwrap_or(""));
        }
        Ok(vec![Outbound::text(frame.to_string())])
    }

    fn encode_audio(&self, _chunk: &[u8]) -> Result<Outbound> {
        // This is a TTS protocol: audio never travels up. Text fragments use
        // `send_text` on the session; this method exists only to satisfy the
        // trait and is never called for a synthesis session.
        Err(ProviderError::InvalidRequest(
            "ElevenLabs stream-input has no audio input; use send_text()".into(),
        ))
    }

    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>> {
        let Some(json) = json_from_frame(frame) else {
            return Ok(Vec::new());
        };
        let mut events = Vec::new();
        if let Some(data) = json.get("audio").and_then(|v| v.as_str()) {
            if let Some(bytes) = decode_base64(data) {
                events.push(RealtimeEvent::OutputAudio {
                    bytes,
                    format: output_format(),
                    response_id: None,
                });
            }
        }
        let is_final = json
            .get("isFinal")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if is_final {
            events.push(RealtimeEvent::OutputAudioDone);
            events.push(RealtimeEvent::TurnDone {
                response_id: None,
                usage: None,
            });
        }
        if let Some(message) = json.get("error").and_then(|v| v.as_str()) {
            events.push(RealtimeEvent::ProviderError(ProviderError::Provider {
                status: 400,
                message: message.to_string(),
                retry_after_ms: None,
            }));
        }
        Ok(events)
    }

    fn required_format(&self, _cfg: &RealtimeConfig) -> AudioStreamFormat {
        output_format()
    }
}

impl ElevenLabsStreamInput {
    /// Encode a text fragment for uplink. Empty text flushes the stream.
    pub fn encode_text(text: &str) -> Outbound {
        Outbound::text(serde_json::json!({"text": text}).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RealtimeProtocolKind;

    #[test]
    fn endpoint_and_text_framing() {
        let cfg = RealtimeConfig::new(
            "https://api.elevenlabs.io",
            "voice-1",
            RealtimeProtocolKind::ElevenLabs,
        );
        let url = ElevenLabsStreamInput.endpoint(&cfg).unwrap();
        assert!(url.contains("/v1/text-to-speech/voice-1/stream-input"));
        assert!(url.contains("output_format=mp3_44100_128"));
        let Outbound::Text(text) = ElevenLabsStreamInput::encode_text("") else {
            panic!("text")
        };
        assert_eq!(text, r#"{"text":""}"#);
    }

    #[test]
    fn audio_fragment_and_final() {
        let frame = Inbound::Text(r#"{"audio":"aGVsbG8=","isFinal":true}"#.into());
        let events = ElevenLabsStreamInput.decode(&frame).unwrap();
        assert!(events.iter().any(
            |e| matches!(e, RealtimeEvent::OutputAudio { bytes, .. } if bytes.as_ref() == b"hello")
        ));
        assert!(events
            .iter()
            .any(|e| matches!(e, RealtimeEvent::TurnDone { .. })));
    }
}
