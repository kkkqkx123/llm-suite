//! Feature-gated mock transcription provider for tests.
//!
//! Deterministic: the transcript is derived from the audio length, and the
//! word timings are fixed 0.1 s steps, so a test can assert on the shape
//! without a real endpoint.

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use llm_suite_types::AudioUsage;

use crate::error::Result;
use crate::provider::TranscriptionProvider;
use crate::stream::{TranscriptEvent, TranscriptStream};
use crate::types::{
    TranscriptFormat, TranscriptionRequest, TranscriptionResult, TranscriptionSegment,
    TranscriptionWord,
};

/// One scripted step: a successful transcript or an injected error.
#[derive(Debug, Clone)]
pub enum MockTranscriptionStep {
    /// Return a transcript.
    Respond,
    /// Fail the call with an injected error.
    Fail(llm_suite_common::ProviderError),
}

/// Scripted, deterministic [`TranscriptionProvider`] for tests.
pub struct MockTranscriptionProvider {
    model: String,
    formats: &'static [TranscriptFormat],
    steps: Mutex<VecDeque<MockTranscriptionStep>>,
    calls: Mutex<Vec<TranscriptionRequest>>,
}

impl MockTranscriptionProvider {
    /// Provider serving `model` with default success behavior.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            formats: &[
                TranscriptFormat::Json,
                TranscriptFormat::Text,
                TranscriptFormat::Srt,
                TranscriptFormat::Vtt,
                TranscriptFormat::VerboseJson,
            ],
            steps: Mutex::new(VecDeque::new()),
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Provider restricted to `formats`.
    pub fn with_formats(model: impl Into<String>, formats: &'static [TranscriptFormat]) -> Self {
        let mut provider = Self::new(model);
        provider.formats = formats;
        provider
    }

    /// Queue scripted steps consumed in call order.
    pub fn with_steps(steps: Vec<MockTranscriptionStep>) -> Self {
        let mut provider = Self::new("mock-transcription");
        provider.steps = Mutex::new(steps.into());
        provider
    }

    /// Requests observed so far, in call order.
    pub fn recorded_requests(&self) -> Vec<TranscriptionRequest> {
        self.calls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    fn next_step(&self) -> MockTranscriptionStep {
        self.steps
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .pop_front()
            .unwrap_or(MockTranscriptionStep::Respond)
    }

    fn record(&self, request: &TranscriptionRequest) {
        self.calls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(request.clone());
    }
}

/// The transcript a scripted response reports.
pub fn mock_result(seconds: f32) -> TranscriptionResult {
    let words = ["mock", "transcript"]
        .iter()
        .enumerate()
        .map(|(index, word)| TranscriptionWord {
            word: (*word).to_string(),
            start: index as f32 * 0.1,
            end: (index + 1) as f32 * 0.1,
            speaker: Some("0".to_string()),
        })
        .collect::<Vec<_>>();
    TranscriptionResult {
        text: "mock transcript".to_string(),
        language: Some("en".to_string()),
        duration_secs: Some(seconds),
        segments: vec![TranscriptionSegment {
            id: Some(0),
            start: 0.0,
            end: seconds,
            text: "mock transcript".to_string(),
            avg_logprob: Some(-0.1),
            no_speech_prob: Some(0.0),
            speaker: Some("0".to_string()),
        }],
        words,
        speakers: Vec::new(),
        usage: Some(AudioUsage::Duration { seconds }),
        raw: None,
    }
}

#[async_trait]
impl TranscriptionProvider for MockTranscriptionProvider {
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult> {
        if !self.formats.contains(&request.format) {
            return Err(llm_suite_common::ProviderError::InvalidRequest(format!(
                "mock provider cannot emit {:?}",
                request.format
            )));
        }
        self.record(request);
        match self.next_step() {
            MockTranscriptionStep::Fail(error) => Err(error),
            MockTranscriptionStep::Respond => {
                let mut result = mock_result(1.0);
                if request.format == TranscriptFormat::Text
                    || request.format == TranscriptFormat::Srt
                    || request.format == TranscriptFormat::Vtt
                {
                    // Non-JSON shapes keep the body verbatim and carry no
                    // words, exactly like the real transports.
                    result.words.clear();
                    result.segments.clear();
                    result.raw = Some(result.text.clone());
                }
                Ok(result)
            }
        }
    }

    async fn transcribe_stream(&self, request: &TranscriptionRequest) -> Result<TranscriptStream> {
        if !self.formats.contains(&request.format) {
            return Err(llm_suite_common::ProviderError::InvalidRequest(format!(
                "mock provider cannot emit {:?}",
                request.format
            )));
        }
        self.record(request);
        match self.next_step() {
            MockTranscriptionStep::Fail(error) => Err(error),
            MockTranscriptionStep::Respond => {
                let events = vec![
                    Ok(TranscriptEvent::Delta {
                        text: "mock ".to_string(),
                        segment_id: None,
                    }),
                    Ok(TranscriptEvent::Delta {
                        text: "transcript".to_string(),
                        segment_id: None,
                    }),
                    Ok(TranscriptEvent::Done {
                        text: "mock transcript".to_string(),
                        usage: Some(AudioUsage::Tokens {
                            input_tokens: 4,
                            output_tokens: 2,
                            total_tokens: 6,
                            audio_tokens: Some(4),
                            text_tokens: Some(0),
                        }),
                    }),
                ];
                Ok(TranscriptStream::from_stream(futures::stream::iter(events)))
            }
        }
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn protocol_name(&self) -> &'static str {
        "mock"
    }

    fn supported_formats(&self) -> &'static [TranscriptFormat] {
        self.formats
    }

    fn supports_diarization(&self) -> bool {
        true
    }

    fn supports_timestamps(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::{AudioFormat, AudioInput};

    fn request() -> TranscriptionRequest {
        TranscriptionRequest::new(AudioInput::bytes(
            b"RIFF\0\0\0\0WAVE".to_vec(),
            AudioFormat::Wav,
        ))
    }

    #[tokio::test]
    async fn responds_with_a_deterministic_transcript() {
        let provider = MockTranscriptionProvider::new("mock");
        let result = provider.transcribe(&request()).await.expect("transcribe");
        assert_eq!(result.text, "mock transcript");
        assert_eq!(result.words.len(), 2);
        assert_eq!(provider.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn text_shapes_keep_the_raw_body() {
        let provider = MockTranscriptionProvider::new("mock");
        let result = provider
            .transcribe(&request().with_format(TranscriptFormat::Srt))
            .await
            .expect("transcribe");
        assert!(result.raw.is_some());
        assert!(result.words.is_empty());
    }

    #[tokio::test]
    async fn streaming_emits_deltas_then_done() {
        let provider = MockTranscriptionProvider::new("mock");
        let text = provider
            .transcribe_stream(&request())
            .await
            .expect("stream")
            .text()
            .await
            .expect("text");
        assert_eq!(text, "mock transcript");
    }

    #[tokio::test]
    async fn scripted_failure_propagates() {
        let provider = MockTranscriptionProvider::with_steps(vec![MockTranscriptionStep::Fail(
            llm_suite_common::ProviderError::InvalidRequest("boom".to_string()),
        )]);
        let error = provider
            .transcribe(&request())
            .await
            .expect_err("must fail");
        assert!(error.to_string().contains("boom"));
    }

    #[tokio::test]
    async fn unsupported_formats_fail_locally() {
        let provider = MockTranscriptionProvider::with_formats("m", &[TranscriptFormat::Json]);
        assert!(provider
            .transcribe(&request().with_format(TranscriptFormat::Vtt))
            .await
            .is_err());
        assert!(provider.recorded_requests().is_empty());
    }
}
