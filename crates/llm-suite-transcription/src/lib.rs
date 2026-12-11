//! Speech-to-text capability for the llm-suite group.
//!
//! The audio-side twin of `llm-suite-speech`: one capability crate, one
//! provider trait, and a transport per wire contract. What makes ASR harder
//! than TTS is that the *request* is multipart and the *response* has six
//! shapes (`json`, `text`, `srt`, `vtt`, `verbose_json`, `diarized_json`),
//! so the crate exposes one request type and one result type and does the
//! branching internally: a caller that wants subtitles sets a format, not a
//! different method.
//!
//! [`TranscriptionConfig::protocol`] selects the transport (OpenAI-compatible,
//! Deepgram, ElevenLabs), so a host only has to resolve an endpoint and a
//! credential — exactly like the speech side.

pub mod config;
pub mod deepgram;
pub mod elevenlabs;
pub mod error;
#[cfg(feature = "mock")]
pub mod mock;
pub mod openai_compatible;
pub mod provider;
pub mod stream;
pub mod types;

pub use config::{TranscriptionConfig, TranscriptionProtocol};
pub use deepgram::DeepgramTranscriptionProvider;
pub use elevenlabs::ElevenLabsTranscriptionProvider;
pub use error::{Result, TranscriptionError};
pub use openai_compatible::OpenAiCompatibleTranscriptionProvider;
pub use provider::TranscriptionProvider;
pub use stream::{TranscriptEvent, TranscriptStream};
pub use types::{
    SpeakerSegment, TimestampGranularity, TranscriptFormat, TranscriptionRequest,
    TranscriptionResult, TranscriptionSegment, TranscriptionWord,
};

/// Builds the provider a [`TranscriptionConfig`] describes.
pub fn provider_from_config(config: TranscriptionConfig) -> Result<Box<dyn TranscriptionProvider>> {
    match config.protocol {
        TranscriptionProtocol::OpenAiCompatible => Ok(Box::new(
            OpenAiCompatibleTranscriptionProvider::new(config)?,
        )),
        TranscriptionProtocol::Deepgram => {
            Ok(Box::new(DeepgramTranscriptionProvider::new(config)?))
        }
        TranscriptionProtocol::ElevenLabs => {
            Ok(Box::new(ElevenLabsTranscriptionProvider::new(config)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_follows_the_config_protocol() {
        let openai = provider_from_config(TranscriptionConfig::openai("sk-test", "whisper-1"))
            .expect("openai");
        assert_eq!(openai.protocol_name(), "openai-compatible");

        let deepgram = provider_from_config(TranscriptionConfig::deepgram("dg-test", "nova-2"))
            .expect("deepgram");
        assert_eq!(deepgram.protocol_name(), "deepgram");

        let eleven = provider_from_config(TranscriptionConfig::elevenlabs("xi-test", "scribe_v1"))
            .expect("elevenlabs");
        assert_eq!(eleven.protocol_name(), "elevenlabs");
        assert!(eleven.supports_timestamps());
    }

    #[test]
    fn every_provider_states_the_formats_it_can_emit() {
        let openai = provider_from_config(TranscriptionConfig::openai("sk-test", "whisper-1"))
            .expect("openai");
        assert!(openai.supported_formats().contains(&TranscriptFormat::Srt));
        assert!(openai.supports_diarization());

        let deepgram =
            provider_from_config(TranscriptionConfig::deepgram("dg-test", "nova-2")).expect("dg");
        assert_eq!(deepgram.supported_formats(), &[TranscriptFormat::Json]);
        assert!(deepgram.supports_diarization());
    }
}
