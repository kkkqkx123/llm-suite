//! Incremental transcription delivery.
//!
//! OpenAI-compatible endpoints answer `stream=true` with an SSE event stream:
//!
//! ```text
//! data: {"type":"transcript.text.delta","delta":"Hel"}
//! data: {"type":"transcript.text.segment","id":"0","start":0.0,"end":1.2,"text":"Hello","speaker":"A"}
//! data: {"type":"transcript.text.done","text":"Hello","usage":{...}}
//! ```
//!
//! The stream surfaces those three shapes and ignores anything else: the
//! event list is append-only upstream, and a new bookkeeping event must not
//! break a transcription that is otherwise complete.

use std::pin::Pin;

use eventsource_stream::EventStream;
use futures::{Stream, StreamExt};
use llm_suite_types::AudioUsage;
use serde_json::Value;

use crate::error::{Result, TranscriptionError};
use crate::types::TranscriptionSegment;

type BoxedStream = Pin<Box<dyn Stream<Item = Result<TranscriptEvent>> + Send>>;

/// One event of a streaming transcription.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptEvent {
    /// More text; append it.
    Delta {
        text: String,
        /// Diarized segment this delta belongs to, when the endpoint says.
        segment_id: Option<String>,
    },
    /// A completed segment with timing (and a speaker when diarized).
    Segment(TranscriptionSegment),
    /// Final text and, when the endpoint reports it, usage.
    Done {
        text: String,
        usage: Option<AudioUsage>,
    },
}

impl TranscriptEvent {
    /// Text this event contributes to the running transcript.
    pub fn delta_text(&self) -> Option<&str> {
        match self {
            TranscriptEvent::Delta { text, .. } => Some(text),
            TranscriptEvent::Done { text, .. } => Some(text),
            TranscriptEvent::Segment(_) => None,
        }
    }
}

/// A transcription arriving as events.
pub struct TranscriptStream {
    inner: BoxedStream,
}

impl std::fmt::Debug for TranscriptStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranscriptStream").finish_non_exhaustive()
    }
}

impl TranscriptStream {
    /// Stream over an already-open SSE response.
    pub(crate) fn sse(response: reqwest::Response) -> Self {
        let events = EventStream::new(response.bytes_stream());
        let stream = events.filter_map(|event| async move { decode_event(event) });
        Self {
            inner: Box::pin(stream),
        }
    }

    /// Stream from an explicit event source (tests, or a provider that parses
    /// its own framing).
    pub fn from_stream<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<TranscriptEvent>> + Send + 'static,
    {
        Self {
            inner: Box::pin(stream),
        }
    }

    /// Next event; `None` after `Done` or at the end of the stream.
    pub async fn next_event(&mut self) -> Option<Result<TranscriptEvent>> {
        self.inner.next().await
    }

    /// Drains the stream, returning the concatenated text.
    ///
    /// Deltas are appended; a `Done` event's text wins, because it is the
    /// endpoint's own final transcript and may differ from the concatenation
    /// when the model rewrote earlier words.
    pub async fn text(mut self) -> Result<String> {
        let mut buffer = String::new();
        let mut final_text: Option<String> = None;
        while let Some(event) = self.inner.next().await {
            match event? {
                TranscriptEvent::Delta { text, .. } => buffer.push_str(&text),
                TranscriptEvent::Segment(segment) => {
                    if buffer.trim().is_empty() && !segment.text.is_empty() {
                        buffer.push_str(&segment.text);
                    }
                }
                TranscriptEvent::Done { text, .. } => final_text = Some(text),
            }
        }
        Ok(final_text.unwrap_or(buffer))
    }
}

fn decode_event<E>(
    event: std::result::Result<eventsource_stream::Event, E>,
) -> Option<Result<TranscriptEvent>>
where
    E: std::fmt::Display,
{
    let event = match event {
        Ok(event) => event,
        Err(err) => return Some(Err(TranscriptionError::Transport(err.to_string()))),
    };
    if event.data.trim() == "[DONE]" {
        return None;
    }
    let payload: Value = match serde_json::from_str(&event.data) {
        Ok(payload) => payload,
        Err(err) => {
            return Some(Err(TranscriptionError::Decode(format!(
                "transcription stream event is not JSON: {err}"
            ))))
        }
    };
    let kind = payload
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or(event.event.as_str());
    match kind {
        "transcript.text.delta" => Some(Ok(TranscriptEvent::Delta {
            text: payload
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            segment_id: payload
                .get("segment_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
        })),
        "transcript.text.segment" => Some(Ok(TranscriptEvent::Segment(TranscriptionSegment {
            id: payload
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| id.parse().ok()),
            start: number_field(&payload, "start"),
            end: number_field(&payload, "end"),
            text: payload
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            avg_logprob: None,
            no_speech_prob: None,
            speaker: payload
                .get("speaker")
                .and_then(Value::as_str)
                .filter(|speaker| !speaker.is_empty())
                .map(str::to_owned),
        }))),
        "transcript.text.done" => Some(Ok(TranscriptEvent::Done {
            text: payload
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            usage: payload.get("usage").and_then(crate::types::parse_usage),
        })),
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
                .unwrap_or("transcription stream reported an error");
            Some(Err(TranscriptionError::Provider {
                status: 0,
                message: message.to_string(),
                retry_after_ms: None,
            }))
        }
        _ => None,
    }
}

fn number_field(payload: &Value, field: &str) -> f32 {
    payload
        .get(field)
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .unwrap_or(0.0)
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

    #[test]
    fn delta_segment_and_done_events_decode() {
        let delta = decode_event(event(r#"{"type":"transcript.text.delta","delta":"Hel"}"#))
            .expect("event")
            .expect("decode");
        assert_eq!(delta.delta_text(), Some("Hel"));

        let segment = decode_event(event(
            r#"{"type":"transcript.text.segment","id":"2","start":0.5,"end":1.5,"text":"Hello","speaker":"A"}"#,
        ))
        .expect("event")
        .expect("decode");
        match segment {
            TranscriptEvent::Segment(segment) => {
                assert_eq!(segment.id, Some(2));
                assert_eq!(segment.start, 0.5);
                assert_eq!(segment.text, "Hello");
                assert_eq!(segment.speaker.as_deref(), Some("A"));
            }
            other => panic!("unexpected event: {other:?}"),
        }

        let done = decode_event(event(
            r#"{"type":"transcript.text.done","text":"Hello","usage":{"type":"tokens","input_tokens":5,"output_tokens":1,"total_tokens":6}}"#,
        ))
        .expect("event")
        .expect("decode");
        match done {
            TranscriptEvent::Done { text, usage } => {
                assert_eq!(text, "Hello");
                assert_eq!(usage.and_then(AudioUsage::total_tokens), Some(6));
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn malformed_events_fail_without_panicking() {
        assert!(matches!(
            decode_event(event("nope")),
            Some(Err(TranscriptionError::Decode(_)))
        ));
        assert!(matches!(
            decode_event(event(r#"{"type":"error","error":{"message":"boom"}}"#)),
            Some(Err(TranscriptionError::Provider { .. }))
        ));
        assert!(decode_event(event("[DONE]")).is_none());
        assert!(decode_event(event(r#"{"type":"transcript.rate_limits"}"#)).is_none());
    }

    #[tokio::test]
    async fn done_text_wins_over_the_concatenation() {
        let events = vec![
            Ok(TranscriptEvent::Delta {
                text: "Hel".to_string(),
                segment_id: None,
            }),
            Ok(TranscriptEvent::Delta {
                text: "lo".to_string(),
                segment_id: None,
            }),
            Ok(TranscriptEvent::Done {
                text: "Hello.".to_string(),
                usage: None,
            }),
        ];
        let stream = TranscriptStream::from_stream(futures::stream::iter(events));
        assert_eq!(stream.text().await.expect("text"), "Hello.");
    }

    #[tokio::test]
    async fn missing_done_falls_back_to_the_deltas() {
        let events = vec![
            Ok(TranscriptEvent::Delta {
                text: "Hel".to_string(),
                segment_id: None,
            }),
            Ok(TranscriptEvent::Delta {
                text: "lo".to_string(),
                segment_id: Some("0".to_string()),
            }),
        ];
        let stream = TranscriptStream::from_stream(futures::stream::iter(events));
        assert_eq!(stream.text().await.expect("text"), "Hello");
    }
}
