//! The speech-to-text port.

use async_trait::async_trait;

use crate::error::Result;
use crate::stream::TranscriptStream;
use crate::types::{TranscriptFormat, TranscriptionRequest, TranscriptionResult};

/// Port for speech-to-text.
#[async_trait]
pub trait TranscriptionProvider: Send + Sync {
    /// Transcribes one audio payload.
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult>;

    /// Transcribes with incremental delivery.
    ///
    /// The default rejects the call: a provider without an event stream must
    /// say so before the upload, not after the caller has waited for a
    /// "stream" that arrives in one piece.
    async fn transcribe_stream(&self, request: &TranscriptionRequest) -> Result<TranscriptStream> {
        let _ = request;
        Err(llm_suite_common::ProviderError::InvalidRequest(format!(
            "provider '{}' does not support streaming transcription",
            self.protocol_name()
        )))
    }

    /// Model name served by this provider.
    fn model_name(&self) -> &str;

    /// Wire contract, as a stable identifier for logs and gateway dispatch.
    fn protocol_name(&self) -> &'static str;

    /// Response shapes the endpoint can return.
    ///
    /// Checked before sending: a caller asking Deepgram for SRT has to learn
    /// it locally instead of paying for a 400.
    fn supported_formats(&self) -> &'static [TranscriptFormat];

    /// Whether the endpoint can separate speakers.
    fn supports_diarization(&self) -> bool {
        false
    }

    /// Whether the endpoint returns per-word timings.
    fn supports_timestamps(&self) -> bool {
        false
    }
}
