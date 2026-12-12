//! Gemini Live (`BidiGenerateContent`) bidirectional protocol.
//!
//! Text-framed JSON in both directions. The first client frame is `setup`
//! (no server response until `setupComplete`), audio goes up as base64 in
//! `realtimeInput`, and model audio comes back as `inlineData` parts inside
//! `serverContent`. Input audio is 16 kHz PCM — **no resampling** is done.

use llm_suite_common::ProviderError;
use llm_suite_socket::{Inbound, Outbound};
use llm_suite_types::{AudioStreamFormat, AudioUsage};

use super::helpers::{append_query, decode_base64, encode_base64, json_from_frame, ws_endpoint};
use super::RealtimeProtocol;
use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::events::RealtimeEvent;

pub struct GeminiLive;

impl RealtimeProtocol for GeminiLive {
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String> {
        let base = ws_endpoint(&cfg.base_url)?;
        // The API key is conventionally a query parameter for Gemini Live;
        // callers can instead put it in `headers` and omit this.
        let mut params = cfg.query_params.clone();
        if let Some(key) = &cfg.api_key {
            if !params.contains_key("key") && cfg.api_key_header.is_none() {
                params.insert("key".into(), key.clone());
            }
        }
        Ok(append_query(
            &format!("{base}/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"),
            &params,
        ))
    }

    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        if let (Some(key), Some(header)) = (&cfg.api_key, &cfg.api_key_header) {
            headers.push((header.clone(), key.clone()));
        }
        for (name, value) in &cfg.headers {
            headers.push((name.clone(), value.clone()));
        }
        headers
    }

    fn initial_frames(&self, cfg: &RealtimeConfig) -> Result<Vec<Outbound>> {
        let setup = serde_json::json!({
            "setup": {
                "model": format!("models/{}", cfg.model),
                "generation_config": {"response_modalities": ["AUDIO"]},
            }
        });
        Ok(vec![Outbound::text(setup.to_string())])
    }

    fn encode_audio(&self, chunk: &[u8]) -> Result<Outbound> {
        Ok(Outbound::text(
            serde_json::json!({
                "realtime_input": {
                    "media_chunks": [{
                        "data": encode_base64(chunk),
                        "mime_type": "audio/pcm;rate=16000",
                    }]
                }
            })
            .to_string(),
        ))
    }

    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>> {
        let Some(json) = json_from_frame(frame) else {
            return Ok(Vec::new());
        };
        let mut events = Vec::new();
        if json.get("setupComplete").is_some() {
            events.push(RealtimeEvent::SessionReady {
                session_id: None,
                model: None,
            });
        }
        if let Some(server_content) = json.get("serverContent") {
            if server_content.get("turnComplete").and_then(|v| v.as_bool()) == Some(true) {
                events.push(RealtimeEvent::SpeechStopped);
                events.push(RealtimeEvent::TurnDone {
                    response_id: None,
                    usage: None,
                });
            }
            if server_content.get("interrupted").and_then(|v| v.as_bool()) == Some(true) {
                events.push(RealtimeEvent::SpeechStopped);
            }
            if let Some(parts) = server_content
                .pointer("/modelTurn/parts")
                .and_then(|v| v.as_array())
            {
                for part in parts {
                    if let Some(inline) = part.get("inlineData") {
                        let mime = inline
                            .get("mimeType")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if mime.starts_with("audio/") {
                            if let Some(data) = inline.get("data").and_then(|v| v.as_str()) {
                                if let Some(bytes) = decode_base64(data) {
                                    events.push(RealtimeEvent::OutputAudio {
                                        bytes,
                                        format: AudioStreamFormat::openai_realtime(),
                                        response_id: None,
                                    });
                                }
                            }
                        } else if mime == "text/plain" {
                            if let Some(text) = inline.get("data").and_then(|v| v.as_str()) {
                                events.push(RealtimeEvent::OutputTranscript {
                                    text: text.to_string(),
                                    done: false,
                                });
                            }
                        }
                    }
                    if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                        events.push(RealtimeEvent::OutputTranscript {
                            text: text.to_string(),
                            done: false,
                        });
                    }
                }
            }
        }
        if let Some(usage) = json.get("usageMetadata") {
            let total = usage
                .get("totalTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            events.push(RealtimeEvent::TurnDone {
                response_id: None,
                usage: Some(AudioUsage::Tokens {
                    input_tokens: usage
                        .get("promptTokenCount")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as u32,
                    output_tokens: usage
                        .get("candidatesTokenCount")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as u32,
                    total_tokens: total,
                    audio_tokens: None,
                    text_tokens: None,
                }),
            });
        }
        if let Some(error) = json.get("error") {
            let message = error
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("gemini live error");
            events.push(RealtimeEvent::ProviderError(ProviderError::Provider {
                status: 400,
                message: message.to_string(),
                retry_after_ms: None,
            }));
        }
        Ok(events)
    }

    fn required_format(&self, _cfg: &RealtimeConfig) -> AudioStreamFormat {
        AudioStreamFormat::gemini_input()
    }
}

impl GeminiLive {
    /// A `clientContent.turnComplete` frame, used in client-controlled turn
    /// detection to tell the model the user finished speaking.
    pub fn turn_complete() -> Outbound {
        Outbound::text(r#"{"clientContent":{"turnComplete":true}}"#)
    }

    /// A `realtimeInput.media_chunks` end-of-turn marker (empty audio), used
    /// by some deployments to prompt a response.
    pub fn end_of_turn() -> Outbound {
        Outbound::text(r#"{"realtime_input":{"media_chunks":[]}}"#)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RealtimeProtocolKind;

    #[test]
    fn endpoint_carries_the_key_and_setup_is_first() {
        let mut cfg = RealtimeConfig::new(
            "https://generativelanguage.googleapis.com",
            "gemini-2.0-flash-live",
            RealtimeProtocolKind::GeminiLive,
        );
        cfg.api_key = Some("k".into());
        let url = GeminiLive.endpoint(&cfg).unwrap();
        assert!(url.contains("BidiGenerateContent"));
        assert!(url.contains("key=k"));
        let frames = GeminiLive.initial_frames(&cfg).unwrap();
        let Outbound::Text(text) = &frames[0] else {
            panic!("text")
        };
        assert!(text.contains("\"setup\""));
        assert!(text.contains("models/gemini-2.0-flash-live"));
    }

    #[test]
    fn setup_complete_and_model_audio_are_decoded() {
        let setup = Inbound::Text(r#"{"setupComplete":{}}"#.into());
        assert!(matches!(
            GeminiLive.decode(&setup).unwrap().as_slice(),
            [RealtimeEvent::SessionReady { .. }]
        ));
        let audio = Inbound::Text(
            r#"{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"aGVsbG8="}}]}}}"#.into(),
        );
        let events = GeminiLive.decode(&audio).unwrap();
        assert!(events.iter().any(
            |e| matches!(e, RealtimeEvent::OutputAudio { bytes, .. } if bytes.as_ref() == b"hello")
        ));
    }
}
