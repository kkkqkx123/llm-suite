//! Incremental audio delivery.
//!
//! Two wire shapes produce audio chunks and both reach the caller as one
//! type:
//!
//! * `stream_format = "audio"` (the default, and what every OpenAI-compatible
//!   server does): the body is the audio container itself, chunked by the
//!   transport.
//! * `stream_format = "sse"`: the body is a text event stream whose
//!   `speech.audio.delta` events carry base64 fragments, and whose
//!   `speech.audio.done` event reports usage.
//!
//! The provider picks the shape from its config; the caller only ever sees
//! [`AudioChunkStream`]. Usage cannot ride on a return value the way it does
//! for a non-streaming call (the stream *is* the result), so the SSE reader
//! parks it in [`AudioChunkStream::usage`], readable once the stream is
//! drained.

use std::pin::Pin;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use bytes::Bytes;
use eventsource_stream::EventStream;
use futures::{Stream, StreamExt};
use llm_suite_types::AudioUsage;
use serde_json::Value;

use crate::error::{Result, SpeechError};

type BoxedStream = Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>;
type UsageCell = Arc<Mutex<Option<AudioUsage>>>;

/// Audio arriving in pieces.
pub struct AudioChunkStream {
    inner: BoxedStream,
    usage: UsageCell,
}

impl std::fmt::Debug for AudioChunkStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioChunkStream").finish_non_exhaustive()
    }
}

impl AudioChunkStream {
    /// Stream over an already-open response body.
    pub(crate) fn raw(response: reqwest::Response) -> Self {
        let stream = response
            .bytes_stream()
            .map(|item| item.map_err(SpeechError::from));
        Self {
            inner: Box::pin(stream),
            usage: Arc::new(Mutex::new(None)),
        }
    }

    /// Stream over an SSE response, decoding base64 audio deltas.
    pub(crate) fn sse(response: reqwest::Response) -> Self {
        let usage: UsageCell = Arc::new(Mutex::new(None));
        let cell = usage.clone();
        let events = EventStream::new(response.bytes_stream());
        let stream = events.filter_map(move |event| {
            let cell = cell.clone();
            async move { decode_event(event, &cell) }
        });
        Self {
            inner: Box::pin(stream),
            usage,
        }
    }

    /// Stream from an explicit chunk source (tests, or a provider that shells
    /// out to a local engine).
    pub fn from_stream<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<Bytes>> + Send + 'static,
    {
        Self {
            inner: Box::pin(stream),
            usage: Arc::new(Mutex::new(None)),
        }
    }

    /// Next non-empty chunk; `None` at the end of the audio.
    pub async fn next_chunk(&mut self) -> Option<Result<Bytes>> {
        self.inner.next().await
    }

    /// Drains the whole stream into one buffer.
    ///
    /// Convenience for callers that want the file, not the latency: a caller
    /// that plays audio as it arrives uses [`Self::next_chunk`].
    pub async fn collect(mut self) -> Result<Vec<u8>> {
        let mut buffer = Vec::new();
        while let Some(chunk) = self.inner.next().await {
            buffer.extend_from_slice(&chunk?);
        }
        Ok(buffer)
    }

    /// Usage reported by a `speech.audio.done` event, if one arrived.
    ///
    /// `None` for the raw byte stream (no event carries usage there) and for
    /// an SSE stream that has not finished yet.
    pub fn usage(&self) -> Option<AudioUsage> {
        *self
            .usage
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

/// Turns one SSE frame into audio bytes, or absorbs it.
///
/// Unknown event types are skipped rather than rejected: the event stream is
/// append-only upstream, and failing on a new bookkeeping event would break
/// synthesis that is otherwise perfectly playable.
fn decode_event<E>(
    event: std::result::Result<eventsource_stream::Event, E>,
    usage: &UsageCell,
) -> Option<Result<Bytes>>
where
    E: std::fmt::Display,
{
    let event = match event {
        Ok(event) => event,
        Err(err) => return Some(Err(SpeechError::Transport(err.to_string()))),
    };
    if event.data.trim() == "[DONE]" {
        return None;
    }
    let payload: Value = match serde_json::from_str(&event.data) {
        Ok(payload) => payload,
        Err(err) => {
            return Some(Err(SpeechError::Decode(format!(
                "speech stream event is not JSON: {err}"
            ))))
        }
    };
    // The type travels in the payload (`{"type": "speech.audio.delta"}`); the
    // SSE `event:` line is only a fallback for proxies that reshape the frame.
    let kind = payload
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or(event.event.as_str());
    match kind {
        "speech.audio.delta" => match payload.get("audio").and_then(Value::as_str) {
            Some(audio) => match base64::engine::general_purpose::STANDARD.decode(audio) {
                Ok(bytes) => Some(Ok(Bytes::from(bytes))),
                Err(err) => Some(Err(SpeechError::Decode(format!(
                    "speech audio delta is not base64: {err}"
                )))),
            },
            None => Some(Err(SpeechError::Decode(
                "speech.audio.delta event carries no `audio` field".to_string(),
            ))),
        },
        "speech.audio.done" => {
            if let Some(usage_value) = payload.get("usage") {
                let reported = AudioUsage::Tokens {
                    input_tokens: token_field(usage_value, "input_tokens"),
                    output_tokens: token_field(usage_value, "output_tokens"),
                    total_tokens: token_field(usage_value, "total_tokens"),
                    audio_tokens: None,
                    text_tokens: None,
                };
                *usage.lock().unwrap_or_else(|poison| poison.into_inner()) = Some(reported);
            }
            None
        }
        "error" => {
            let message = payload
                .get("error")
                .and_then(|error| {
                    error
                        .get("message")
                        .and_then(Value::as_str)
                        .or_else(|| error.as_str())
                })
                .or_else(|| payload.get("message").and_then(Value::as_str))
                .unwrap_or("speech stream reported an error");
            Some(Err(SpeechError::Provider {
                status: 0,
                message: message.to_string(),
                retry_after_ms: None,
            }))
        }
        _ => None,
    }
}

fn token_field(value: &Value, field: &str) -> u32 {
    value
        .get(field)
        .and_then(Value::as_u64)
        .map(|tokens| tokens.min(u64::from(u32::MAX)) as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(data: &str) -> std::result::Result<eventsource_stream::Event, String> {
        Ok(eventsource_stream::Event {
            event: "message".to_string(),
            data: data.to_string(),
            id: String::new(),
            retry: None,
        })
    }

    fn cell() -> UsageCell {
        Arc::new(Mutex::new(None))
    }

    #[test]
    fn delta_events_decode_to_bytes() {
        let usage = cell();
        let decoded = decode_event(
            event(r#"{"type":"speech.audio.delta","audio":"SUQz"}"#),
            &usage,
        )
        .expect("event yields audio")
        .expect("decode");
        assert_eq!(&decoded[..], b"ID3");
        assert!(usage.lock().unwrap().is_none());
    }

    #[test]
    fn done_events_report_usage_without_audio() {
        let usage = cell();
        let decoded = decode_event(
            event(
                r#"{"type":"speech.audio.done","usage":{"input_tokens":3,"output_tokens":9,"total_tokens":12}}"#,
            ),
            &usage,
        );
        assert!(decoded.is_none());
        assert_eq!(
            usage.lock().unwrap().expect("usage"),
            AudioUsage::Tokens {
                input_tokens: 3,
                output_tokens: 9,
                total_tokens: 12,
                audio_tokens: None,
                text_tokens: None,
            }
        );
    }

    #[test]
    fn malformed_events_fail_without_panicking() {
        let usage = cell();
        assert!(matches!(
            decode_event(event("not json"), &usage),
            Some(Err(SpeechError::Decode(_)))
        ));
        assert!(matches!(
            decode_event(
                event(r#"{"type":"speech.audio.delta","audio":"!!"}"#),
                &usage
            ),
            Some(Err(SpeechError::Decode(_)))
        ));
        assert!(matches!(
            decode_event(event(r#"{"type":"speech.audio.delta"}"#), &usage),
            Some(Err(SpeechError::Decode(_)))
        ));
        assert!(matches!(
            decode_event(
                event(r#"{"type":"error","error":{"message":"boom"}}"#),
                &usage
            ),
            Some(Err(SpeechError::Provider { .. }))
        ));
        assert!(decode_event(event("[DONE]"), &usage).is_none());
        // Unknown events are skipped, not rejected.
        assert!(decode_event(event(r#"{"type":"speech.rate_limits"}"#), &usage).is_none());
    }

    #[tokio::test]
    async fn explicit_streams_drain_in_order() {
        let chunks = vec![
            Ok(Bytes::from_static(b"abc")),
            Ok(Bytes::from_static(b"def")),
        ];
        let stream = AudioChunkStream::from_stream(futures::stream::iter(chunks));
        assert_eq!(stream.collect().await.expect("collect"), b"abcdef");
    }
}
