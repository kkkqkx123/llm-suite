//! OpenAI Realtime API — full conversation mode.
//!
//! Text-framed JSON in both directions with base64 audio. This module owns
//! only wire mapping: session state (which item/response is active) lives in
//! the session layer, and the host decides when to interrupt.

use llm_suite_common::ProviderError;
use llm_suite_socket::{Inbound, Outbound};
use llm_suite_types::{AudioStreamFormat, AudioUsage};

use super::helpers::{append_query, decode_base64, encode_base64, json_from_frame, ws_endpoint};
use super::RealtimeProtocol;
use crate::config::{RealtimeConfig, TurnDetection};
use crate::error::Result;
use crate::events::RealtimeEvent;

pub struct OpenAiRealtime;

/// Build a `session.update` payload. Kept public so the session layer and
/// tests can stage an update after `session.created` if needed.
pub fn session_update(cfg: &RealtimeConfig) -> serde_json::Value {
    let turn_detection = match cfg.turn_detection {
        TurnDetection::Server => serde_json::json!({"type": "server_vad"}),
        TurnDetection::Client => serde_json::json!(null),
        TurnDetection::Disabled => serde_json::json!(null),
    };
    serde_json::json!({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": cfg.model,
            "modalities": ["text", "audio"],
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-1"},
            "turn_detection": turn_detection,
        }
    })
}

impl RealtimeProtocol for OpenAiRealtime {
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String> {
        let base = ws_endpoint(&cfg.base_url)?;
        let mut params = cfg.query_params.clone();
        params
            .entry("model".into())
            .or_insert_with(|| cfg.model.clone());
        Ok(append_query(&format!("{base}/v1/realtime"), &params))
    }

    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        if let Some(key) = &cfg.api_key {
            headers.push(("Authorization".to_string(), format!("Bearer {key}")));
            // OpenAI realtime needs the beta header on the handshake.
            headers.push(("OpenAI-Beta".to_string(), "realtime=v1".to_string()));
        }
        for (name, value) in &cfg.headers {
            headers.push((name.clone(), value.clone()));
        }
        headers
    }

    fn initial_frames(&self, cfg: &RealtimeConfig) -> Result<Vec<Outbound>> {
        Ok(vec![Outbound::text(session_update(cfg).to_string())])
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
        let Some(json) = json_from_frame(frame) else {
            return Ok(Vec::new());
        };
        let kind = json.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let mut events = Vec::new();
        match kind {
            "session.created" | "session.updated" => {
                let session = json.get("session");
                events.push(RealtimeEvent::SessionReady {
                    session_id: session
                        .and_then(|s| s.get("id"))
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    model: session
                        .and_then(|s| s.get("model"))
                        .and_then(|v| v.as_str())
                        .map(String::from),
                });
            }
            "input_audio_buffer.speech_started" => events.push(RealtimeEvent::SpeechStarted),
            "input_audio_buffer.speech_stopped" => events.push(RealtimeEvent::SpeechStopped),
            "conversation.item.input_audio_transcription.delta"
            | "conversation.item.input_audio_transcription.text" => {
                if let Some(delta) = json.get("delta").and_then(|v| v.as_str()) {
                    events.push(RealtimeEvent::InputTranscript {
                        text: delta.to_string(),
                        is_final: false,
                        item_id: json
                            .get("item_id")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                    });
                }
            }
            "conversation.item.input_audio_transcription.completed" => {
                if let Some(text) = json.get("transcript").and_then(|v| v.as_str()) {
                    events.push(RealtimeEvent::InputTranscript {
                        text: text.to_string(),
                        is_final: true,
                        item_id: json
                            .get("item_id")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                    });
                }
            }
            "response.output_audio.delta" | "response.audio.delta" => {
                if let Some(delta) = json.get("delta").and_then(|v| v.as_str()) {
                    if let Some(bytes) = decode_base64(delta) {
                        events.push(RealtimeEvent::OutputAudio {
                            bytes,
                            format: AudioStreamFormat::openai_realtime(),
                            response_id: json
                                .get("response_id")
                                .and_then(|v| v.as_str())
                                .map(String::from),
                        });
                    }
                }
            }
            "response.output_audio.done" | "response.audio.done" => {
                events.push(RealtimeEvent::OutputAudioDone);
            }
            "response.output_audio_transcript.delta" | "response.audio_transcript.delta" => {
                if let Some(delta) = json.get("delta").and_then(|v| v.as_str()) {
                    events.push(RealtimeEvent::OutputTranscript {
                        text: delta.to_string(),
                        done: false,
                    });
                }
            }
            "response.output_audio_transcript.done" | "response.audio_transcript.done" => {
                if let Some(text) = json.get("transcript").and_then(|v| v.as_str()) {
                    events.push(RealtimeEvent::OutputTranscript {
                        text: text.to_string(),
                        done: true,
                    });
                }
            }
            "response.function_call_arguments.done" => {
                let arguments = json
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}")
                    .to_string();
                events.push(RealtimeEvent::ToolCall {
                    id: json
                        .get("item_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    name: json
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    arguments,
                });
            }
            "response.done" => {
                let usage = json
                    .pointer("/response/usage/total_tokens")
                    .and_then(|v| v.as_u64())
                    .map(|total| AudioUsage::Tokens {
                        input_tokens: json
                            .pointer("/response/usage/input_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32,
                        output_tokens: json
                            .pointer("/response/usage/output_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32,
                        total_tokens: total as u32,
                        audio_tokens: json
                            .pointer("/response/usage/input_token_details/audio_tokens")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32),
                        text_tokens: json
                            .pointer("/response/usage/input_token_details/text_tokens")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32),
                    });
                events.push(RealtimeEvent::TurnDone {
                    response_id: json
                        .pointer("/response/id")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    usage,
                });
            }
            "rate_limits.updated" => {
                events.push(RealtimeEvent::RateLimits(json.clone()));
            }
            "error" => {
                let message = json
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("openai realtime error");
                events.push(RealtimeEvent::ProviderError(ProviderError::Provider {
                    status: 400,
                    message: message.to_string(),
                    retry_after_ms: None,
                }));
            }
            _ => {} // forward-compatible
        }
        Ok(events)
    }

    fn required_format(&self, _cfg: &RealtimeConfig) -> AudioStreamFormat {
        AudioStreamFormat::openai_realtime()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RealtimeProtocolKind;

    fn cfg() -> RealtimeConfig {
        let mut cfg = RealtimeConfig::new(
            "https://api.openai.com",
            "gpt-4o-realtime-preview",
            RealtimeProtocolKind::OpenAiRealtime,
        );
        cfg.api_key = Some("sk-test".into());
        cfg
    }

    #[test]
    fn endpoint_and_handshake() {
        let url = OpenAiRealtime.endpoint(&cfg()).unwrap();
        assert!(url.starts_with("wss://api.openai.com/v1/realtime?"));
        assert!(url.contains("model=gpt-4o-realtime-preview"));
        let headers = OpenAiRealtime.headers(&cfg());
        assert!(headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer sk-test"));
        assert!(headers.iter().any(|(k, _)| k == "OpenAI-Beta"));
    }

    #[test]
    fn initial_update_respects_turn_detection() {
        let frames = OpenAiRealtime.initial_frames(&cfg()).unwrap();
        let Outbound::Text(text) = &frames[0] else {
            panic!("expected text")
        };
        let json: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(json["type"], "session.update");
        assert_eq!(json["session"]["turn_detection"]["type"], "server_vad");
    }

    #[test]
    fn audio_delta_decodes_to_output_audio() {
        let frame = Inbound::Text(
            r#"{"type":"response.output_audio.delta","delta":"aGVsbG8=","response_id":"r1"}"#
                .into(),
        );
        let events = OpenAiRealtime.decode(&frame).unwrap();
        assert!(matches!(
            &events[0],
            RealtimeEvent::OutputAudio { bytes, response_id: Some(id), .. }
                if bytes.as_ref() == b"hello" && id == "r1"
        ));
    }
}
