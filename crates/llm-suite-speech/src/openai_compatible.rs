//! OpenAI-compatible speech synthesis transport.
//!
//! One transport covers every endpoint that speaks the OpenAI
//! `/audio/speech` contract — OpenAI itself, Azure OpenAI, Groq and any
//! self-hosted server (openedai-speech, Kokoro-FastAPI, LocalAI, vLLM with a
//! speech head). Differences are the endpoint URL, the header that carries
//! the key and the model id, all of which come from [`SpeechConfig`]; no
//! transport branch is needed.
//!
//! The request is JSON and the response is **audio bytes**, so the body never
//! goes through a codec: `reqwest::Response::bytes` hands back the container
//! and this module only checks that it is plausibly the container that was
//! asked for.

use async_trait::async_trait;
use llm_suite_types::{AudioFormat, AudioOutput};
use serde::Serialize;

use crate::config::{SpeechConfig, SpeechStreamFormat};
use crate::error::{Result, SpeechError};
use crate::provider::SpeechProvider;
use crate::stream::AudioChunkStream;
use crate::types::{SpeechRequest, Voice};

/// Longest input the OpenAI speech endpoint accepts, in characters.
pub const TEXT_LIMIT: usize = 4096;

/// Containers the OpenAI speech endpoint can emit.
pub const FORMATS: [AudioFormat; 6] = [
    AudioFormat::Mp3,
    AudioFormat::Opus,
    AudioFormat::Aac,
    AudioFormat::Flac,
    AudioFormat::Wav,
    AudioFormat::Pcm,
];

/// Provider that talks to any OpenAI-compatible `/audio/speech` endpoint.
pub struct OpenAiCompatibleSpeechProvider {
    config: SpeechConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for OpenAiCompatibleSpeechProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatibleSpeechProvider")
            .field("model", &self.config.model)
            .field("base_url", &self.config.base_url)
            .finish()
    }
}

/// Request body of `POST /audio/speech`.
#[derive(Debug, Serialize)]
struct SpeechBody<'a> {
    model: &'a str,
    input: &'a str,
    voice: &'a Voice,
    response_format: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_format: Option<&'a str>,
}

impl OpenAiCompatibleSpeechProvider {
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

    /// Encodes the request body. `stream_format` is only set on the streaming
    /// path: sending it on a plain call makes a few gateways answer SSE where
    /// a container was expected.
    fn build_body<'a>(&'a self, request: &'a SpeechRequest, stream: bool) -> SpeechBody<'a> {
        SpeechBody {
            model: request.model.as_deref().unwrap_or(&self.config.model),
            input: &request.text,
            voice: &request.voice,
            response_format: request.format.extension(),
            speed: request.speed,
            instructions: request.instructions.as_deref(),
            stream_format: stream.then_some(match self.config.stream_format {
                SpeechStreamFormat::Audio => "audio",
                SpeechStreamFormat::Sse => "sse",
            }),
        }
    }

    /// Sends the request and returns the open response.
    async fn send(&self, body: &SpeechBody<'_>) -> Result<reqwest::Response> {
        let mut outgoing = self.client.post(&self.config.base_url).json(body);
        if let Some(api_key) = self.config.api_key.as_deref() {
            outgoing = match self.config.api_key_header.as_deref() {
                Some(header) => outgoing.header(header, api_key),
                None => outgoing.bearer_auth(api_key),
            };
        }
        for (name, value) in &self.config.headers {
            outgoing = outgoing.header(name, value);
        }
        if !self.config.query_params.is_empty() {
            outgoing = outgoing.query(&self.config.query_params);
        }
        let response = outgoing.send().await.map_err(SpeechError::from)?;
        let status = response.status();
        if !status.is_success() {
            return Err(llm_suite_common::provider_error_from_response(response).await);
        }
        Ok(response)
    }
}

#[async_trait]
impl SpeechProvider for OpenAiCompatibleSpeechProvider {
    async fn synthesize(&self, request: &SpeechRequest) -> Result<AudioOutput> {
        request.validate(TEXT_LIMIT, &FORMATS)?;
        if request.timestamps {
            // The OpenAI contract has no alignment channel: it returns the
            // container and nothing else. Say so instead of handing back
            // audio the caller believes is time-aligned.
            return Err(SpeechError::InvalidRequest(
                "the OpenAI speech contract returns no character alignment; use a provider \
                 that supports timestamps (ElevenLabs) for time-aligned audio"
                    .to_string(),
            ));
        }
        let body = self.build_body(request, false);
        let response = self.send(&body).await?;
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = response.bytes().await.map_err(SpeechError::from)?.to_vec();
        check_audio_body(content_type.as_deref(), &bytes, request.format)?;
        Ok(AudioOutput::new(bytes, request.format))
    }

    async fn synthesize_stream(&self, request: &SpeechRequest) -> Result<AudioChunkStream> {
        request.validate(TEXT_LIMIT, &FORMATS)?;
        if request.timestamps {
            return Err(SpeechError::InvalidRequest(
                "streaming synthesis cannot carry character alignment".to_string(),
            ));
        }
        let body = self.build_body(request, true);
        let response = self.send(&body).await?;
        let is_sse = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|value| llm_suite_common::base_content_type(value) == "text/event-stream")
            .unwrap_or(false);
        // Follow the response, not the config: a gateway may ignore
        // `stream_format` and send the container anyway, and reading an SSE
        // parser over bare audio would drop every byte.
        Ok(if is_sse {
            AudioChunkStream::sse(response)
        } else {
            AudioChunkStream::raw(response)
        })
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn protocol_name(&self) -> &'static str {
        "openai-compatible"
    }

    fn supported_formats(&self) -> &'static [AudioFormat] {
        &FORMATS
    }
}

/// Validates a synthesized body against the request and the response header.
///
/// Two failures matter here and both are silent if unchecked: a JSON error
/// body returned with `200` (common on gateways behind a proxy) and a
/// container that is not the one requested.
pub(crate) fn check_audio_body(
    content_type: Option<&str>,
    bytes: &[u8],
    requested: AudioFormat,
) -> Result<()> {
    if bytes.is_empty() {
        return Err(SpeechError::Decode(
            "provider returned an empty audio body".to_string(),
        ));
    }
    if let Some(content_type) = content_type {
        let base = llm_suite_common::base_content_type(content_type);
        let audio_like = base.starts_with("audio/")
            || base == "application/octet-stream"
            || base == "binary/octet-stream";
        if !audio_like {
            let snippet = String::from_utf8_lossy(&bytes[..bytes.len().min(200)]).to_string();
            return Err(SpeechError::Decode(format!(
                "expected audio but the provider answered '{base}': {snippet}"
            )));
        }
    }
    llm_suite_common::media::verify_audio(requested, bytes)
        .map_err(|err| SpeechError::Decode(format!("provider returned unusable audio: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> OpenAiCompatibleSpeechProvider {
        OpenAiCompatibleSpeechProvider::new(SpeechConfig::openai("sk-test", "gpt-4o-mini-tts"))
            .expect("valid config")
    }

    #[test]
    fn requires_a_complete_config() {
        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.base_url = String::new();
        assert!(OpenAiCompatibleSpeechProvider::new(config).is_err());
    }

    #[test]
    fn does_not_echo_credentials_in_errors() {
        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.proxy = Some("ftp://user:secret@127.0.0.1:7890".to_string());
        let error = OpenAiCompatibleSpeechProvider::new(config)
            .expect_err("unsupported proxy scheme must fail")
            .to_string();
        assert!(!error.contains("secret"), "credentials leaked: {error}");
    }

    #[test]
    fn body_carries_the_openai_field_names() {
        let provider = provider();
        let request = SpeechRequest::new("hello", Voice::named("alloy"))
            .with_speed(1.25)
            .with_instructions("cheerful")
            .with_format(AudioFormat::Wav);
        let body = provider.build_body(&request, false);
        let json = serde_json::to_value(&body).expect("serialize");
        assert_eq!(json["model"], "gpt-4o-mini-tts");
        assert_eq!(json["input"], "hello");
        assert_eq!(json["voice"], "alloy");
        assert_eq!(json["response_format"], "wav");
        assert_eq!(json["speed"], 1.25);
        assert_eq!(json["instructions"], "cheerful");
        assert!(json.get("stream_format").is_none(), "{json}");
    }

    #[test]
    fn body_uses_the_request_model_override_and_sse_framing() {
        let provider = provider();
        let request = SpeechRequest::new("hi", Voice::id("voice_1")).with_model("tts-1-hd");
        let json = serde_json::to_value(provider.build_body(&request, true)).expect("serialize");
        assert_eq!(json["model"], "tts-1-hd");
        assert_eq!(json["voice"], serde_json::json!({"id": "voice_1"}));
        assert_eq!(json["stream_format"], "audio");

        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.stream_format = SpeechStreamFormat::Sse;
        let provider = OpenAiCompatibleSpeechProvider::new(config).expect("valid");
        let json = serde_json::to_value(provider.build_body(&request, true)).expect("serialize");
        assert_eq!(json["stream_format"], "sse");
    }

    #[test]
    fn audio_body_check_rejects_error_payloads_and_wrong_containers() {
        // A JSON error body delivered with 200.
        let error = check_audio_body(
            Some("application/json"),
            b"{\"error\":\"nope\"}",
            AudioFormat::Mp3,
        )
        .expect_err("json is not audio");
        assert!(error.to_string().contains("application/json"), "{error}");

        assert!(check_audio_body(None, b"", AudioFormat::Mp3).is_err());
        assert!(check_audio_body(Some("audio/mpeg"), b"ID3\x04\0\0", AudioFormat::Mp3).is_ok());
        assert!(check_audio_body(
            Some("application/octet-stream"),
            b"ID3\x04\0\0",
            AudioFormat::Mp3
        )
        .is_ok());

        // A container of another family is a mismatch, not a success.
        let error = check_audio_body(Some("audio/wav"), b"fLaC\0\0\0\0", AudioFormat::Wav)
            .expect_err("flac is not wav");
        assert!(error.to_string().contains("Flac"), "{error}");

        // Headerless PCM has no magic bytes and must pass.
        assert!(check_audio_body(Some("audio/pcm"), &[0u8, 1, 2, 3], AudioFormat::Pcm).is_ok());
    }
}
