//! The speech-synthesis port.
//!
//! One trait per capability: a host that only announces text never has to
//! link the transcription side, and the two traits keep their own result
//! shapes instead of sharing a lowest-common-denominator envelope.

use async_trait::async_trait;
use llm_suite_types::{AudioFormat, AudioOutput};

use crate::error::Result;
use crate::stream::AudioChunkStream;
use crate::types::SpeechRequest;

/// Port for text-to-speech.
#[async_trait]
pub trait SpeechProvider: Send + Sync {
    /// Synthesizes the whole text and returns the finished container.
    async fn synthesize(&self, request: &SpeechRequest) -> Result<AudioOutput>;

    /// Synthesizes the text as an audio chunk stream.
    ///
    /// The default rejects the call: a provider that cannot stream must say
    /// so before the request reaches the wire, not return a one-chunk stream
    /// and let the caller believe streaming works.
    async fn synthesize_stream(&self, request: &SpeechRequest) -> Result<AudioChunkStream> {
        let _ = request;
        Err(llm_suite_common::ProviderError::InvalidRequest(format!(
            "provider '{}' does not support streaming synthesis",
            self.protocol_name()
        )))
    }

    /// Model name served by this provider.
    fn model_name(&self) -> &str;

    /// Wire contract, as a stable identifier for logs and gateway dispatch.
    fn protocol_name(&self) -> &'static str;

    /// Containers this provider can emit.
    ///
    /// Checked against [`SpeechRequest::format`] before sending: a provider
    /// rejects an unsupported container locally rather than letting the
    /// endpoint answer 400 after the upload.
    fn supported_formats(&self) -> &'static [AudioFormat];
}
