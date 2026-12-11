//! Feature-gated mock speech provider for tests.
//!
//! Deterministic: the audio body is the container magic followed by the input
//! text, so a test can assert both that the text reached the provider and
//! that the bytes came back verbatim.

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use llm_suite_types::{AudioFormat, AudioOutput};

use crate::error::Result;
use crate::provider::SpeechProvider;
use crate::stream::AudioChunkStream;
use crate::types::SpeechRequest;

/// One scripted step: a successful synthesis or an injected error.
#[derive(Debug, Clone)]
pub enum MockSpeechStep {
    /// Return synthesized audio.
    Respond,
    /// Fail the call with an injected error.
    Fail(llm_suite_common::ProviderError),
}

/// Scripted, deterministic [`SpeechProvider`] for tests.
pub struct MockSpeechProvider {
    model: String,
    formats: &'static [AudioFormat],
    steps: Mutex<VecDeque<MockSpeechStep>>,
    calls: Mutex<Vec<SpeechRequest>>,
}

impl MockSpeechProvider {
    /// Provider serving `model` with default success behavior.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            formats: &[
                AudioFormat::Mp3,
                AudioFormat::Wav,
                AudioFormat::Opus,
                AudioFormat::Aac,
                AudioFormat::Flac,
                AudioFormat::Pcm,
            ],
            steps: Mutex::new(VecDeque::new()),
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Provider restricted to `formats`, to exercise the "unsupported
    /// container" branch without a network call.
    pub fn with_formats(model: impl Into<String>, formats: &'static [AudioFormat]) -> Self {
        let mut provider = Self::new(model);
        provider.formats = formats;
        provider
    }

    /// Queue scripted steps consumed in call order.
    pub fn with_steps(steps: Vec<MockSpeechStep>) -> Self {
        let mut provider = Self::new("mock-speech");
        provider.steps = Mutex::new(steps.into());
        provider
    }

    /// Requests observed so far, in call order.
    pub fn recorded_requests(&self) -> Vec<SpeechRequest> {
        self.calls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    fn next_step(&self) -> MockSpeechStep {
        self.steps
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .pop_front()
            .unwrap_or(MockSpeechStep::Respond)
    }
}

/// Audio body for a scripted response: container magic plus the input text.
pub fn mock_audio(text: &str, format: AudioFormat) -> Vec<u8> {
    let mut bytes = match format {
        AudioFormat::Wav => b"RIFF\0\0\0\0WAVE".to_vec(),
        AudioFormat::Mp3 => b"ID3\x04\0\0".to_vec(),
        AudioFormat::Flac => b"fLaC\0\0\0\0".to_vec(),
        AudioFormat::Aac => vec![0xFF, 0xF1, 0x50, 0x80],
        AudioFormat::Ogg | AudioFormat::Opus => {
            b"OggS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0OpusHead".to_vec()
        }
        _ => Vec::new(),
    };
    bytes.extend_from_slice(text.as_bytes());
    bytes
}

#[async_trait]
impl SpeechProvider for MockSpeechProvider {
    async fn synthesize(&self, request: &SpeechRequest) -> Result<AudioOutput> {
        request.validate(usize::MAX / 4, self.formats)?;
        self.calls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(request.clone());
        match self.next_step() {
            MockSpeechStep::Fail(error) => Err(error),
            MockSpeechStep::Respond => Ok(AudioOutput::new(
                mock_audio(&request.text, request.format),
                request.format,
            )),
        }
    }

    async fn synthesize_stream(&self, request: &SpeechRequest) -> Result<AudioChunkStream> {
        request.validate(usize::MAX / 4, self.formats)?;
        self.calls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(request.clone());
        match self.next_step() {
            MockSpeechStep::Fail(error) => Err(error),
            MockSpeechStep::Respond => {
                let audio = mock_audio(&request.text, request.format);
                let midpoint = audio.len() / 2;
                let chunks = vec![
                    Ok(bytes::Bytes::from(audio[..midpoint].to_vec())),
                    Ok(bytes::Bytes::from(audio[midpoint..].to_vec())),
                ];
                Ok(AudioChunkStream::from_stream(futures::stream::iter(chunks)))
            }
        }
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn protocol_name(&self) -> &'static str {
        "mock"
    }

    fn supported_formats(&self) -> &'static [AudioFormat] {
        self.formats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_common::ProviderError;

    #[tokio::test]
    async fn responds_with_the_input_text_as_audio() {
        let provider = MockSpeechProvider::new("mock-speech");
        let output = provider
            .synthesize(&SpeechRequest::new("hello", "alloy"))
            .await
            .expect("synthesize");
        assert_eq!(output.format, AudioFormat::Mp3);
        assert!(output.bytes.ends_with(b"hello"));
        assert_eq!(provider.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn scripted_failure_propagates() {
        let provider = MockSpeechProvider::with_steps(vec![MockSpeechStep::Fail(
            ProviderError::InvalidRequest("boom".to_string()),
        )]);
        let error = provider
            .synthesize(&SpeechRequest::new("hello", "alloy"))
            .await
            .expect_err("must fail");
        assert!(error.to_string().contains("boom"));
    }

    #[tokio::test]
    async fn streaming_yields_the_same_total_bytes() {
        let provider = MockSpeechProvider::new("m");
        let request = SpeechRequest::new("hi", "alloy");
        let expected = mock_audio("hi", request.format);
        let collected = provider
            .synthesize_stream(&request)
            .await
            .expect("stream")
            .collect()
            .await
            .expect("collect");
        assert_eq!(collected, expected);
    }

    #[tokio::test]
    async fn unsupported_formats_fail_locally() {
        let provider = MockSpeechProvider::with_formats("m", &[AudioFormat::Mp3]);
        let request = SpeechRequest::new("hi", "alloy").with_format(AudioFormat::Wav);
        assert!(provider.synthesize(&request).await.is_err());
        assert!(provider.recorded_requests().is_empty());
    }

    #[test]
    fn mock_audio_carries_a_recognizable_container() {
        for format in [
            AudioFormat::Wav,
            AudioFormat::Mp3,
            AudioFormat::Flac,
            AudioFormat::Opus,
        ] {
            let bytes = mock_audio("x", format);
            assert_eq!(
                AudioFormat::sniff(&bytes),
                Some(format),
                "mock {format:?} must sniff back"
            );
        }
    }
}
