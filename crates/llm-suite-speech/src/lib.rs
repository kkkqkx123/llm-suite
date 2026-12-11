//! Text-to-speech capability for the llm-suite group.
//!
//! Follows the images/embedding shape — one capability crate, one provider
//! trait, one OpenAI-compatible transport — with two differences that come
//! from the media type itself:
//!
//! * the request is JSON but the **response is audio bytes**, so nothing here
//!   goes through `LlmCodec` (`parse_response(&str)` cannot carry a container);
//! * billing is per character or per token depending on the provider, so the
//!   usage unit travels in [`llm_suite_types::AudioUsage`] instead of being
//!   folded into `TokenUsageStats`.
//!
//! [`SpeechConfig::protocol`] selects the transport, so a host only has to
//! resolve an endpoint and a credential.

pub mod config;
pub mod elevenlabs;
pub mod error;
#[cfg(feature = "mock")]
pub mod mock;
pub mod openai_compatible;
pub mod provider;
pub mod stream;
pub mod types;

pub use config::{SpeechConfig, SpeechProtocol, SpeechStreamFormat};
pub use elevenlabs::ElevenLabsSpeechProvider;
pub use error::{Result, SpeechError};
pub use openai_compatible::OpenAiCompatibleSpeechProvider;
pub use provider::SpeechProvider;
pub use stream::AudioChunkStream;
pub use types::{SpeechRequest, Voice};

/// Builds the provider a [`SpeechConfig`] describes.
///
/// The config owns the choice (`openai()` presets speak the OpenAI contract,
/// `elevenlabs()` the vendor one), so callers never match on a protocol
/// themselves. Fails when the config is incomplete, before any request.
pub fn provider_from_config(config: SpeechConfig) -> Result<Box<dyn SpeechProvider>> {
    match config.protocol {
        SpeechProtocol::OpenAiCompatible => {
            Ok(Box::new(OpenAiCompatibleSpeechProvider::new(config)?))
        }
        SpeechProtocol::ElevenLabs => Ok(Box::new(ElevenLabsSpeechProvider::new(config)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_follows_the_config_protocol() {
        let openai = provider_from_config(SpeechConfig::openai("sk-test", "gpt-4o-mini-tts"))
            .expect("openai preset must build");
        assert_eq!(openai.protocol_name(), "openai-compatible");

        let eleven = provider_from_config(SpeechConfig::elevenlabs(
            "xi-test",
            "eleven_multilingual_v2",
        ))
        .expect("elevenlabs preset must build");
        assert_eq!(eleven.protocol_name(), "elevenlabs");
    }

    #[test]
    fn factory_rejects_incomplete_configs() {
        let mut config = SpeechConfig::openai("sk-test", "gpt-4o-mini-tts");
        config.base_url = String::new();
        assert!(provider_from_config(config).is_err());
    }
}
