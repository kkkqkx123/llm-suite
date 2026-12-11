//! ElevenLabs speech synthesis transport.
//!
//! ElevenLabs does not speak the OpenAI contract: the voice is part of the
//! **path** (`/v1/text-to-speech/{voice_id}`), the key header is `xi-api-key`,
//! the model is `model_id`, the container is an `output_format` query
//! parameter (`mp3_44100_128`), and the playback rate lives inside
//! `voice_settings` rather than a top-level `speed`.
//!
//! It is also the one provider in the crate that can return **character
//! alignment** with the audio (`/with-timestamps`), which is why
//! [`SpeechRequest::timestamps`] exists at all.

use async_trait::async_trait;
use base64::Engine as _;
use llm_suite_types::{AlignedUnit, AudioAlignment, AudioFormat, AudioOutput};
use serde::{Deserialize, Serialize};

use crate::config::SpeechConfig;
use crate::error::{Result, SpeechError};
use crate::openai_compatible::check_audio_body;
use crate::provider::SpeechProvider;
use crate::stream::AudioChunkStream;
use crate::types::{SpeechRequest, Voice};

/// Longest input the default ElevenLabs models accept, in characters.
pub const TEXT_LIMIT: usize = 5000;

/// Containers mapped onto ElevenLabs `output_format` values.
pub const FORMATS: [AudioFormat; 4] = [
    AudioFormat::Mp3,
    AudioFormat::Opus,
    AudioFormat::Wav,
    AudioFormat::Pcm,
];

/// ElevenLabs accepts a narrower playback-rate window than the OpenAI
/// contract; failing locally beats paying for a 400.
const MIN_SPEED: f32 = 0.7;
const MAX_SPEED: f32 = 1.2;

/// Provider for the ElevenLabs text-to-speech API.
pub struct ElevenLabsSpeechProvider {
    config: SpeechConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for ElevenLabsSpeechProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElevenLabsSpeechProvider")
            .field("model", &self.config.model)
            .field("base_url", &self.config.base_url)
            .finish()
    }
}

/// Request body of `POST /v1/text-to-speech/{voice_id}`.
#[derive(Debug, Serialize)]
struct SpeechBody<'a> {
    text: &'a str,
    model_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice_settings: Option<VoiceSettings>,
}

/// Voice tuning knobs; every field is optional so an unset knob keeps the
/// voice's own default.
#[derive(Debug, Serialize)]
struct VoiceSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<f32>,
}

/// Response of `POST /v1/text-to-speech/{voice_id}/with-timestamps`.
#[derive(Debug, Deserialize)]
struct WithTimestamps {
    audio_base64: String,
    #[serde(default)]
    alignment: Option<CharacterAlignment>,
}

/// Character-level timing arrays, index-aligned.
#[derive(Debug, Deserialize)]
struct CharacterAlignment {
    #[serde(default)]
    characters: Vec<String>,
    #[serde(default)]
    character_start_times_seconds: Vec<f32>,
    #[serde(default)]
    character_end_times_seconds: Vec<f32>,
}

impl CharacterAlignment {
    /// Zips the three parallel arrays, keeping the shortest length.
    ///
    /// The API documents them as index-aligned; a truncated response must
    /// yield a shorter alignment rather than a panic or invented timings.
    fn into_alignment(self) -> AudioAlignment {
        let units = self
            .characters
            .into_iter()
            .zip(self.character_start_times_seconds)
            .zip(self.character_end_times_seconds)
            .map(|((text, start_secs), end_secs)| AlignedUnit {
                text,
                start_secs,
                end_secs,
            })
            .collect();
        AudioAlignment::new(units)
    }
}

impl ElevenLabsSpeechProvider {
    /// Creates a provider; fails fast when the config is incomplete.
    pub fn new(config: SpeechConfig) -> Result<Self> {
        config.validate()?;
        let client = llm_suite_proxy::build_http_client_with_options(
            config.timeout_secs,
            config.proxy.as_deref(),
            &config.no_proxy,
            &llm_suite_proxy::HttpTransportOptions {
                connect_timeout_secs: config.connect_timeout_secs,
                danger_accept_invalid_certs: config.danger_accept_invalid_certs.unwrap_or(false),
            },
        )
        .map_err(|err| SpeechError::Config(err.to_string()))?;
        Ok(Self { config, client })
    }

    /// Returns the provider config.
    pub fn config(&self) -> &SpeechConfig {
        &self.config
    }

    /// `{base}/{voice_id}[{suffix}]`, trimming stray slashes.
    fn endpoint(&self, voice: &Voice, suffix: &str) -> String {
        format!(
            "{}/{}{suffix}",
            self.config.base_url.trim_end_matches('/'),
            voice.as_str()
        )
    }

    /// The `output_format` value for a container.
    fn output_format(format: AudioFormat) -> Result<&'static str> {
        let value = match format {
            AudioFormat::Mp3 => "mp3_44100_128",
            AudioFormat::Opus => "opus_48000_64",
            AudioFormat::Wav => "wav_44100",
            AudioFormat::Pcm => "pcm_44100",
            other => {
                return Err(SpeechError::InvalidRequest(format!(
                    "ElevenLabs cannot emit {} audio",
                    other.extension()
                )))
            }
        };
        Ok(value)
    }

    fn build_body<'a>(&'a self, request: &'a SpeechRequest) -> SpeechBody<'a> {
        SpeechBody {
            text: &request.text,
            model_id: request.model.as_deref().unwrap_or(&self.config.model),
            voice_settings: request
                .speed
                .map(|speed| VoiceSettings { speed: Some(speed) }),
        }
    }

    /// Sends a request and returns the open response.
    async fn send(
        &self,
        url: &str,
        body: Option<&SpeechBody<'_>>,
        output_format: &str,
    ) -> Result<reqwest::Response> {
        let mut outgoing = self.client.post(url);
        if let Some(body) = body {
            outgoing = outgoing.json(body);
        }
        // Extra query parameters from the profile are applied first so the
        // structured ones (which the API requires) win on conflict.
        if !self.config.query_params.is_empty() {
            outgoing = outgoing.query(&self.config.query_params);
        }
        outgoing = outgoing.query(&[("output_format", output_format)]);
        let mut outgoing = outgoing.header(reqwest::header::ACCEPT, "audio/mpeg");
        if let Some(api_key) = self.config.api_key.as_deref() {
            outgoing = match self.config.api_key_header.as_deref() {
                Some(header) => outgoing.header(header, api_key),
                None => outgoing.bearer_auth(api_key),
            };
        }
        for (name, value) in &self.config.headers {
            outgoing = outgoing.header(name, value);
        }
        let response = outgoing.send().await.map_err(SpeechError::from)?;
        if !response.status().is_success() {
            return Err(llm_suite_common::provider_error_from_response(response).await);
        }
        Ok(response)
    }
}

#[async_trait]
impl SpeechProvider for ElevenLabsSpeechProvider {
    async fn synthesize(&self, request: &SpeechRequest) -> Result<AudioOutput> {
        request.validate(TEXT_LIMIT, &FORMATS)?;
        if let Some(speed) = request.speed {
            if !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
                return Err(SpeechError::InvalidRequest(format!(
                    "ElevenLabs speed {speed} is outside {MIN_SPEED}..={MAX_SPEED}"
                )));
            }
        }
        let output_format = Self::output_format(request.format)?;
        let body = self.build_body(request);

        if !request.timestamps {
            let url = self.endpoint(&request.voice, "");
            let response = self.send(&url, Some(&body), output_format).await?;
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let bytes = response.bytes().await.map_err(SpeechError::from)?.to_vec();
            check_audio_body(content_type.as_deref(), &bytes, request.format)?;
            return Ok(AudioOutput::new(bytes, request.format));
        }

        let url = self.endpoint(&request.voice, "/with-timestamps");
        let response = self.send(&url, Some(&body), output_format).await?;
        let payload: WithTimestamps = response
            .json()
            .await
            .map_err(|err| SpeechError::Decode(err.to_string()))?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(payload.audio_base64.trim())
            .map_err(|err| SpeechError::Decode(format!("audio_base64 is not base64: {err}")))?;
        check_audio_body(None, &bytes, request.format)?;
        let mut output = AudioOutput::new(bytes, request.format);
        output.alignment = payload
            .alignment
            .map(CharacterAlignment::into_alignment)
            .filter(|alignment| !alignment.is_empty());
        Ok(output)
    }

    async fn synthesize_stream(&self, request: &SpeechRequest) -> Result<AudioChunkStream> {
        request.validate(TEXT_LIMIT, &FORMATS)?;
        if request.timestamps {
            // `/stream/with-timestamps` frames JSON chunks rather than a
            // container; a caller piping audio cannot consume either shape
            // interchangeably, so the request is rejected instead.
            return Err(SpeechError::InvalidRequest(
                "ElevenLabs streaming synthesis cannot carry character alignment; call \
                 synthesize() with timestamps instead"
                    .to_string(),
            ));
        }
        let output_format = Self::output_format(request.format)?;
        let body = self.build_body(request);
        let url = self.endpoint(&request.voice, "/stream");
        let response = self.send(&url, Some(&body), output_format).await?;
        Ok(AudioChunkStream::raw(response))
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn protocol_name(&self) -> &'static str {
        "elevenlabs"
    }

    fn supported_formats(&self) -> &'static [AudioFormat] {
        &FORMATS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> ElevenLabsSpeechProvider {
        ElevenLabsSpeechProvider::new(SpeechConfig::elevenlabs(
            "xi-test",
            "eleven_multilingual_v2",
        ))
        .expect("valid config")
    }

    #[test]
    fn endpoint_puts_the_voice_in_the_path() {
        let provider = provider();
        assert_eq!(
            provider.endpoint(&Voice::named("21m00Tcm4TlvDq8ikWAM"), ""),
            "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM"
        );
        assert_eq!(
            provider.endpoint(&Voice::id("abc"), "/with-timestamps"),
            "https://api.elevenlabs.io/v1/text-to-speech/abc/with-timestamps"
        );
        // A trailing slash in the configured base must not double up.
        let mut config = SpeechConfig::elevenlabs("xi-test", "m");
        config.base_url = "https://api.elevenlabs.io/v1/text-to-speech/".to_string();
        let provider = ElevenLabsSpeechProvider::new(config).expect("valid");
        assert_eq!(
            provider.endpoint(&Voice::named("v"), "/stream"),
            "https://api.elevenlabs.io/v1/text-to-speech/v/stream"
        );
    }

    #[test]
    fn body_uses_the_vendor_field_names() {
        let provider = provider();
        let request = SpeechRequest::new("hello", Voice::named("v")).with_speed(1.1);
        let json = serde_json::to_value(provider.build_body(&request)).expect("serialize");
        assert_eq!(json["text"], "hello");
        assert_eq!(json["model_id"], "eleven_multilingual_v2");
        let speed = json["voice_settings"]["speed"]
            .as_f64()
            .expect("speed is a number");
        assert!((speed - 1.1).abs() < 1e-5, "{speed}");
        assert!(json.get("model").is_none());
        assert!(json.get("input").is_none());
    }

    #[test]
    fn output_formats_cover_the_supported_containers() {
        assert_eq!(
            ElevenLabsSpeechProvider::output_format(AudioFormat::Mp3).expect("mp3"),
            "mp3_44100_128"
        );
        assert_eq!(
            ElevenLabsSpeechProvider::output_format(AudioFormat::Wav).expect("wav"),
            "wav_44100"
        );
        assert!(ElevenLabsSpeechProvider::output_format(AudioFormat::Flac).is_err());
    }

    #[test]
    fn alignment_zips_the_parallel_arrays() {
        let alignment = CharacterAlignment {
            characters: vec!["h".to_string(), "i".to_string(), "!".to_string()],
            character_start_times_seconds: vec![0.0, 0.1],
            character_end_times_seconds: vec![0.1, 0.2, 0.3],
        }
        .into_alignment();
        assert_eq!(alignment.units.len(), 2, "shortest array wins");
        assert_eq!(alignment.units[1].text, "i");
        assert_eq!(alignment.units[1].start_secs, 0.1);
        assert_eq!(alignment.units[1].end_secs, 0.2);
    }

    #[tokio::test]
    async fn unsupported_requests_fail_before_the_wire() {
        let provider = provider();
        let too_fast = SpeechRequest::new("hi", Voice::named("v")).with_speed(2.0);
        assert!(provider.synthesize(&too_fast).await.is_err());

        let flac = SpeechRequest::new("hi", Voice::named("v")).with_format(AudioFormat::Flac);
        assert!(provider.synthesize(&flac).await.is_err());

        let timestamped = SpeechRequest::new("hi", Voice::named("v")).with_timestamps();
        assert!(provider.synthesize_stream(&timestamped).await.is_err());
    }
}
