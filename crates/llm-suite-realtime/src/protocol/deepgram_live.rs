//! Deepgram live streaming transcription.
//!
//! Distinctive traits: audio goes up as **binary** frames, configuration lives
//! entirely in the query string, and the server sends a `KeepAlive` reminder
//! after ~10 s of silence. The client-side keepalive is a JSON **text** frame
//! (not binary) — getting that wrong gets the socket closed with `NET-0001`.

use std::time::Duration;

use llm_suite_common::ProviderError;
use llm_suite_socket::{Inbound, Outbound};
use llm_suite_types::{AudioStreamFormat, AudioUsage};

use super::helpers::{append_query, json_from_frame, ws_endpoint};
use super::RealtimeProtocol;
use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::events::RealtimeEvent;

pub struct DeepgramLive;

impl RealtimeProtocol for DeepgramLive {
    fn endpoint(&self, cfg: &RealtimeConfig) -> Result<String> {
        let mut params = cfg.query_params.clone();
        // Sensible defaults that make the stream usable out of the box; an
        // explicit query parameter always wins.
        params
            .entry("encoding".into())
            .or_insert_with(|| "linear16".into());
        params
            .entry("interim_results".into())
            .or_insert_with(|| "true".into());
        let base = ws_endpoint(&cfg.base_url)?;
        let base = format!("{base}/v1/listen");
        Ok(append_query(&base, &params))
    }

    fn headers(&self, cfg: &RealtimeConfig) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        if let Some(key) = &cfg.api_key {
            headers.push((
                cfg.api_key_header
                    .clone()
                    .unwrap_or_else(|| "Authorization".to_string()),
                format!("Token {key}"),
            ));
        }
        for (name, value) in &cfg.headers {
            headers.push((name.clone(), value.clone()));
        }
        headers
    }

    fn encode_audio(&self, chunk: &[u8]) -> Result<Outbound> {
        Ok(Outbound::binary(bytes::Bytes::copy_from_slice(chunk)))
    }

    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>> {
        let Some(json) = json_from_frame(frame) else {
            // A pure binary downlink frame is not expected from Deepgram; skip
            // it rather than failing the session on a provider extension.
            return Ok(Vec::new());
        };
        let mut events = Vec::new();
        match json.get("type").and_then(|v| v.as_str()).unwrap_or("") {
            "Results" | "results" => {
                let channel = json.pointer("/channel/alternatives/0");
                let is_final = json
                    .get("is_final")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let speech_final = json
                    .get("speech_final")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if let Some(text) = channel
                    .and_then(|c| c.get("transcript"))
                    .and_then(|v| v.as_str())
                {
                    if !text.is_empty() {
                        events.push(RealtimeEvent::InputTranscript {
                            text: text.to_string(),
                            is_final,
                            item_id: None,
                        });
                    }
                }
                if speech_final {
                    events.push(RealtimeEvent::SpeechStopped);
                    events.push(RealtimeEvent::TurnDone {
                        response_id: None,
                        // Deepgram bills by audio duration; the metadata frame
                        // carries the seconds, read on `Metadata` below.
                        usage: None,
                    });
                }
            }
            "SpeechStarted" | "speech_started" => {
                events.push(RealtimeEvent::SpeechStarted);
            }
            "UtteranceEnd" | "utterance_end" => {
                events.push(RealtimeEvent::SpeechStopped);
            }
            "Metadata" | "metadata" => {
                if let Some(seconds) = json
                    .pointer("/metadata/duration")
                    .and_then(|v| v.as_f64())
                    .or_else(|| json.get("duration").and_then(|v| v.as_f64()))
                {
                    events.push(RealtimeEvent::TurnDone {
                        response_id: None,
                        usage: Some(AudioUsage::Duration {
                            seconds: seconds as f32,
                        }),
                    });
                }
            }
            "Error" | "error" => {
                let message = json
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("deepgram error");
                events.push(RealtimeEvent::ProviderError(
                    ProviderError::Provider {
                        status: 400,
                        message: message.to_string(),
                        retry_after_ms: None,
                    },
                ));
            }
            _ => {} // forward-compatible: ignore unknown events
        }
        Ok(events)
    }

    fn idle_frame(&self, _idle: Duration) -> Option<Outbound> {
        Some(Outbound::text(r#"{"type":"KeepAlive"}"#))
    }

    fn audio_is_base64(&self) -> bool {
        false
    }

    fn required_format(&self, cfg: &RealtimeConfig) -> AudioStreamFormat {
        // Deepgram's sample rate is negotiated through the query string. Read
        // it back so a host that configured 16 kHz is not rejected against a
        // hard-coded 24 kHz expectation.
        let rate = cfg
            .query_params
            .get("sample_rate")
            .and_then(|v| v.parse().ok())
            .unwrap_or(24_000);
        AudioStreamFormat::pcm16(rate, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RealtimeProtocolKind;

    fn cfg() -> RealtimeConfig {
        let mut cfg = RealtimeConfig::new(
            "https://api.deepgram.com",
            "nova-2",
            RealtimeProtocolKind::DeepgramLive,
        );
        cfg.api_key = Some("key".into());
        cfg
    }

    #[test]
    fn endpoint_has_defaults_and_binary_uplink() {
        let url = DeepgramLive.endpoint(&cfg()).unwrap();
        assert!(url.starts_with("wss://api.deepgram.com/v1/listen?"));
        assert!(url.contains("encoding=linear16"));
        assert!(matches!(
            DeepgramLive.encode_audio(b"pcm").unwrap(),
            Outbound::Binary(_)
        ));
        assert!(matches!(
            DeepgramLive.idle_frame(Duration::from_secs(5)),
            Some(Outbound::Text(t)) if t.contains("KeepAlive")
        ));
    }

    #[test]
    fn results_emit_transcript_then_turn_done_on_speech_final() {
        let frame = Inbound::Text(
            r#"{"type":"Results","is_final":true,"speech_final":true,"channel":{"alternatives":[{"transcript":"hello"}]}}"#.into(),
        );
        let events = DeepgramLive.decode(&frame).unwrap();
        assert!(matches!(
            &events[0],
            RealtimeEvent::InputTranscript { text, is_final: true, .. } if text == "hello"
        ));
        assert!(events.iter().any(|e| matches!(e, RealtimeEvent::TurnDone { .. })));
    }
}
