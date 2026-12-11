//! Endpoint configuration for text-to-speech.
//!
//! `base_url` is the **complete** synthesis endpoint, not an API root: the
//! providers disagree on the path (`/v1/audio/speech` for OpenAI and every
//! OpenAI-compatible server, `/v1/text-to-speech/{voice_id}` for ElevenLabs),
//! and only the caller knows which vendor it is pointing at. Presets encode
//! the well-known ones; [`SpeechConfig::new`] takes anything else.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Which wire contract the endpoint speaks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechProtocol {
    /// `POST {base_url}` with the OpenAI `/audio/speech` body, audio bytes
    /// back. Covers OpenAI, Azure OpenAI, Groq, OpenRouter-style gateways and
    /// every local server that copied the contract.
    #[default]
    OpenAiCompatible,
    /// ElevenLabs `POST {base}/{voice_id}`: `model_id`, `voice_settings`,
    /// `output_format` instead of `model` / `voice` / `response_format`.
    ElevenLabs,
}

/// Default request timeout: synthesis of a long paragraph takes far longer
/// than a chat completion, and a timeout shorter than the audio would cut a
/// paid request that was about to succeed.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// How a streaming synthesis call frames the audio.
///
/// Only `stream_format = "audio"` (bare container bytes) and
/// `stream_format = "sse"` (base64 in text events) exist on the wire, and the
/// choice is a deployment property of the endpoint, not of a single call, so
/// it lives in the config.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechStreamFormat {
    /// Bare audio bytes, chunked by the transport. Every OpenAI-compatible
    /// server understands this.
    #[default]
    Audio,
    /// SSE events carrying base64 audio fragments plus a final usage event.
    Sse,
}

/// Resolved endpoint plus credential for one synthesis target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechConfig {
    /// Full synthesis endpoint URL.
    pub base_url: String,
    /// Credential; absent for keyless local servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Header carrying [`Self::api_key`]. `None` means
    /// `Authorization: Bearer`; Azure uses `api-key`, ElevenLabs `xi-api-key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_header: Option<String>,
    /// TTS model served at the endpoint (e.g. `gpt-4o-mini-tts`).
    pub model: String,
    /// Wire contract the endpoint speaks.
    #[serde(default)]
    pub protocol: SpeechProtocol,
    /// Framing of a streaming call.
    #[serde(default)]
    pub stream_format: SpeechStreamFormat,
    /// Request timeout in seconds.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Proxy URL (http/https/socks5); absent for direct connections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    /// Hosts that bypass `proxy`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub no_proxy: Vec<String>,
    /// Extra HTTP headers sent with every request.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub headers: HashMap<String, String>,
    /// Extra query parameters appended to every request URL.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub query_params: HashMap<String, String>,
    /// TCP/TLS connect timeout in seconds; `None` keeps the default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_secs: Option<u64>,
    /// Accept invalid TLS certificates (self-signed local gateways). Explicit
    /// opt-in only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub danger_accept_invalid_certs: Option<bool>,
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

impl SpeechConfig {
    /// Config for an explicit endpoint and model.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            api_key_header: None,
            model: model.into(),
            protocol: SpeechProtocol::OpenAiCompatible,
            stream_format: SpeechStreamFormat::Audio,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            proxy: None,
            no_proxy: Vec::new(),
            headers: HashMap::new(),
            query_params: HashMap::new(),
            connect_timeout_secs: None,
            danger_accept_invalid_certs: None,
        }
    }

    /// OpenAI preset (`https://api.openai.com/v1/audio/speech`).
    pub fn openai(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new("https://api.openai.com/v1/audio/speech", model).with_api_key(api_key)
    }

    /// Azure OpenAI preset.
    ///
    /// The caller passes the deployment URL
    /// (`https://{resource}.openai.azure.com/openai/deployments/{deployment}/audio/speech`)
    /// and the `api-version` query parameter: the deployment name is part of
    /// the path, so it cannot be derived from the model id.
    pub fn azure(
        deployment_url: impl Into<String>,
        api_version: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let mut config = Self::new(deployment_url, model)
            .with_api_key(api_key)
            .with_api_key_header("api-key");
        config
            .query_params
            .insert("api-version".to_string(), api_version.into());
        config
    }

    /// Groq preset (`https://api.groq.com/openai/v1/audio/speech`).
    pub fn groq(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new("https://api.groq.com/openai/v1/audio/speech", model).with_api_key(api_key)
    }

    /// ElevenLabs preset.
    ///
    /// `base_url` is the service root **without** the voice id; the transport
    /// appends `/{voice_id}` from the request, because the voice is a per-call
    /// choice while the endpoint stays fixed.
    pub fn elevenlabs(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        let mut config = Self::new("https://api.elevenlabs.io/v1/text-to-speech", model)
            .with_api_key(api_key)
            .with_api_key_header("xi-api-key");
        config.protocol = SpeechProtocol::ElevenLabs;
        config
    }

    /// Preset for a self-hosted OpenAI-compatible server (openedai-speech,
    /// Kokoro-FastAPI, LocalAI, vLLM with a speech head, …).
    pub fn local(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(base_url, model)
    }

    /// Sets the bearer API key.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Sets the header that carries the API key.
    pub fn with_api_key_header(mut self, header: impl Into<String>) -> Self {
        self.api_key_header = Some(header.into());
        self
    }

    /// Sets the request timeout in seconds.
    pub fn with_timeout(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Sets the proxy URL.
    pub fn with_proxy(mut self, proxy: impl Into<String>) -> Self {
        self.proxy = Some(proxy.into());
        self
    }

    /// Validates the wiring before any request is sent.
    pub fn validate(&self) -> Result<(), llm_suite_common::ProviderError> {
        if self.base_url.trim().is_empty() {
            return Err(llm_suite_common::ProviderError::Config(
                "speech base_url is required".to_string(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(llm_suite_common::ProviderError::Config(
                "speech model is required".to_string(),
            ));
        }
        if self.timeout_secs == 0 {
            return Err(llm_suite_common::ProviderError::Config(
                "speech timeout_secs must be greater than zero".to_string(),
            ));
        }
        url::Url::parse(&self.base_url).map_err(|err| {
            llm_suite_common::ProviderError::Config(format!("invalid speech base_url: {err}"))
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_point_at_the_documented_endpoints() {
        let openai = SpeechConfig::openai("sk-test", "gpt-4o-mini-tts");
        assert_eq!(openai.base_url, "https://api.openai.com/v1/audio/speech");
        assert_eq!(openai.protocol, SpeechProtocol::OpenAiCompatible);
        assert_eq!(openai.api_key_header, None);

        let groq = SpeechConfig::groq("gsk-test", "playai-tts");
        assert_eq!(groq.base_url, "https://api.groq.com/openai/v1/audio/speech");

        let eleven = SpeechConfig::elevenlabs("xi-test", "eleven_multilingual_v2");
        assert_eq!(
            eleven.base_url,
            "https://api.elevenlabs.io/v1/text-to-speech"
        );
        assert_eq!(eleven.protocol, SpeechProtocol::ElevenLabs);
        assert_eq!(eleven.api_key_header.as_deref(), Some("xi-api-key"));

        let azure = SpeechConfig::azure(
            "https://r.openai.azure.com/openai/deployments/tts/audio/speech",
            "2024-06-01",
            "az-key",
            "tts-1",
        );
        assert_eq!(azure.api_key_header.as_deref(), Some("api-key"));
        assert_eq!(
            azure.query_params.get("api-version").map(String::as_str),
            Some("2024-06-01")
        );
    }

    #[test]
    fn validation_rejects_incomplete_wiring() {
        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.base_url = String::new();
        assert!(config.validate().is_err());

        let config = SpeechConfig::openai("sk-test", "");
        assert!(config.validate().is_err());

        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.base_url = "not-a-url".to_string();
        assert!(config.validate().is_err());

        let mut config = SpeechConfig::openai("sk-test", "tts-1");
        config.timeout_secs = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn protocol_defaults_to_the_openai_contract() {
        // An older config file has no `protocol` key at all.
        let config: SpeechConfig = serde_json::from_value(serde_json::json!({
            "base_url": "https://example.test/v1/audio/speech",
            "model": "tts-1"
        }))
        .expect("deserialize");
        assert_eq!(config.protocol, SpeechProtocol::OpenAiCompatible);
        assert_eq!(config.timeout_secs, DEFAULT_TIMEOUT_SECS);
    }
}
