//! Request types for text-to-speech.

use serde::{Deserialize, Serialize};

use llm_suite_types::AudioFormat;

use crate::error::{Result, SpeechError};

/// The voice a request speaks with.
///
/// OpenAI accepts both spellings: a built-in name (`alloy`) or a cloned voice
/// reference (`{"id": "voice_123"}`). The enum keeps them apart so a wire
/// encoder cannot accidentally send a clone id where a name belongs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Voice {
    /// Built-in voice name (`alloy`, `nova`, `shimmer`, …).
    Named(String),
    /// Provider-side voice reference (a cloned voice id).
    Id { id: String },
}

impl Voice {
    /// A built-in voice by name.
    pub fn named(name: impl Into<String>) -> Self {
        Voice::Named(name.into())
    }

    /// A cloned voice by provider id.
    pub fn id(id: impl Into<String>) -> Self {
        Voice::Id { id: id.into() }
    }

    /// The voice identifier, without the wrapper that decided how it travels.
    pub fn as_str(&self) -> &str {
        match self {
            Voice::Named(name) => name,
            Voice::Id { id } => id,
        }
    }
}

impl From<&str> for Voice {
    fn from(name: &str) -> Self {
        Voice::Named(name.to_string())
    }
}

impl From<String> for Voice {
    fn from(name: String) -> Self {
        Voice::Named(name)
    }
}

/// One synthesis request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechRequest {
    /// Text to speak. The provider's length limit is checked before sending.
    pub text: String,
    /// Voice to speak with.
    pub voice: Voice,
    /// Model override; `None` uses the configured model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Output container. Defaults to [`AudioFormat::Mp3`].
    pub format: AudioFormat,
    /// Playback rate hint (`0.25..=4.0` on the OpenAI contract).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    /// Tone / emotion / pacing instruction (`gpt-4o-mini-tts`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Ask for character/word alignment alongside the audio. Providers that
    /// cannot produce it fail instead of silently returning bare audio.
    #[serde(default)]
    pub timestamps: bool,
}

impl SpeechRequest {
    /// Request speaking `text` with `voice`, mp3 out.
    pub fn new(text: impl Into<String>, voice: impl Into<Voice>) -> Self {
        Self {
            text: text.into(),
            voice: voice.into(),
            model: None,
            format: AudioFormat::Mp3,
            speed: None,
            instructions: None,
            timestamps: false,
        }
    }

    /// Overrides the model.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the output container.
    pub fn with_format(mut self, format: AudioFormat) -> Self {
        self.format = format;
        self
    }

    /// Sets the playback rate.
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Sets the tone/emotion instruction.
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Asks for character/word alignment.
    pub fn with_timestamps(mut self) -> Self {
        self.timestamps = true;
        self
    }

    /// Checks the request against a provider's limits.
    ///
    /// Runs before the request is built so a too-long text or an unsupported
    /// container fails locally: the provider would otherwise answer 400 after
    /// the caller already paid for the upload.
    pub fn validate(&self, text_limit: usize, formats: &[AudioFormat]) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(SpeechError::InvalidRequest(
                "speech text is empty".to_string(),
            ));
        }
        let length = self.text.chars().count();
        if length > text_limit {
            return Err(SpeechError::InvalidRequest(format!(
                "speech text is {length} characters, over the provider limit of {text_limit}; \
                 split it into smaller requests"
            )));
        }
        if !formats.contains(&self.format) {
            return Err(SpeechError::InvalidRequest(format!(
                "output format {:?} is not supported by this provider (supported: {})",
                self.format,
                formats
                    .iter()
                    .map(|format| format.extension())
                    .collect::<Vec<_>>()
                    .join("|")
            )));
        }
        if let Some(speed) = self.speed {
            if !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
                return Err(SpeechError::InvalidRequest(format!(
                    "speed {speed} is outside the supported range {MIN_SPEED}..={MAX_SPEED}"
                )));
            }
        }
        if self.voice.as_str().trim().is_empty() {
            return Err(SpeechError::InvalidRequest(
                "speech voice is empty".to_string(),
            ));
        }
        Ok(())
    }
}

/// Lowest playback rate the OpenAI contract accepts.
pub const MIN_SPEED: f32 = 0.25;
/// Highest playback rate the OpenAI contract accepts.
pub const MAX_SPEED: f32 = 4.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_serializes_as_name_or_reference() {
        assert_eq!(
            serde_json::to_value(Voice::named("alloy")).expect("serialize"),
            serde_json::json!("alloy")
        );
        assert_eq!(
            serde_json::to_value(Voice::id("voice_123")).expect("serialize"),
            serde_json::json!({"id": "voice_123"})
        );

        let named: Voice = serde_json::from_value(serde_json::json!("nova")).expect("named");
        assert_eq!(named, Voice::Named("nova".to_string()));
        let cloned: Voice = serde_json::from_value(serde_json::json!({"id": "v1"})).expect("id");
        assert_eq!(
            cloned,
            Voice::Id {
                id: "v1".to_string()
            }
        );
    }

    #[test]
    fn request_defaults_to_mp3_and_the_configured_model() {
        let request = SpeechRequest::new("hello", "alloy");
        assert_eq!(request.format, AudioFormat::Mp3);
        assert!(request.model.is_none());
        assert!(!request.timestamps);
        assert_eq!(request.voice.as_str(), "alloy");
    }

    #[test]
    fn validation_rejects_empty_long_and_out_of_range_inputs() {
        let request = SpeechRequest::new("   ", "alloy");
        assert!(request.validate(4096, &[AudioFormat::Mp3]).is_err());

        let long = SpeechRequest::new("a".repeat(4097), "alloy");
        let error = long
            .validate(4096, &[AudioFormat::Mp3])
            .expect_err("over the limit");
        assert!(error.to_string().contains("4097"), "{error}");

        let speed = SpeechRequest::new("hi", "alloy").with_speed(8.0);
        assert!(speed.validate(4096, &[AudioFormat::Mp3]).is_err());

        let format = SpeechRequest::new("hi", "alloy").with_format(AudioFormat::Pcm);
        let error = format
            .validate(4096, &[AudioFormat::Mp3])
            .expect_err("unsupported container");
        assert!(error.to_string().contains("Pcm"), "{error}");

        let voice = SpeechRequest::new("hi", "  ");
        assert!(voice.validate(4096, &[AudioFormat::Mp3]).is_err());
    }

    #[test]
    fn validation_counts_characters_not_bytes() {
        // 4096 CJK characters are 12288 bytes; the limit is in characters.
        let request = SpeechRequest::new("说".repeat(4096), "alloy");
        assert_eq!(request.text.len(), 4096 * 3);
        assert!(request.validate(4096, &[AudioFormat::Mp3]).is_ok());
    }
}
