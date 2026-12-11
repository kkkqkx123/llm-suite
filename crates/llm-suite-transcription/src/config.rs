//! Endpoint configuration for speech-to-text.
//!
//! `base_url` is the **complete** transcription endpoint. The three supported
//! contracts do not share a path (`/v1/audio/transcriptions`,
//! `/v1/listen`, `/v1/speech-to-text`) and two of them disagree on the auth
//! header, so the endpoint and the credential placement are configuration,
//! not transport branches.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Which wire contract the endpoint speaks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionProtocol {
    /// `POST {base_url}` with a `multipart/form-data` body and the OpenAI
    /// transcript response shapes. Covers OpenAI, Azure OpenAI, Groq and every
    /// self-hosted whisper server that copied the contract (whisper.cpp
    /// server, faster-whisper-server, vLLM, LocalAI).
    #[default]
    OpenAiCompatible,
    /// Deepgram `POST {base_url}?<query>` with the raw audio as the body and
    /// `Authorization: Token <key>`.
    Deepgram,
    /// ElevenLabs `POST {base_url}` with multipart form fields and
    /// `xi-api-key`.
    ElevenLabs,
}

/// Default request timeout.
///
/// Transcribing an hour of audio takes far longer than a chat completion, and
/// the endpoint uploads the file before it starts working, so the default is
/// generous on purpose: a timeout shorter than the transcription wastes a
/// request that was about to succeed.
pub const DEFAULT_TIMEOUT_SECS: u64 = 600;

/// Resolved endpoint plus credential for one transcription target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionConfig {
    /// Full transcription endpoint URL.
    pub base_url: String,
    /// Credential; absent for keyless local servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Header carrying [`Self::api_key`]. `None` means
    /// `Authorization: Bearer`; Azure uses `api-key`, ElevenLabs `xi-api-key`,
    /// Deepgram a `Token` prefix that the transport adds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_header: Option<String>,
    /// Model served at the endpoint (`whisper-1`, `nova-2`, `scribe_v1`).
    pub model: String,
    /// Wire contract the endpoint speaks.
    #[serde(default)]
    pub protocol: TranscriptionProtocol,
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

impl TranscriptionConfig {
    /// Config for an explicit endpoint and model.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            api_key_header: None,
            model: model.into(),
            protocol: TranscriptionProtocol::OpenAiCompatible,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            proxy: None,
            no_proxy: Vec::new(),
            headers: HashMap::new(),
            query_params: HashMap::new(),
            connect_timeout_secs: None,
            danger_accept_invalid_certs: None,
        }
    }

    /// OpenAI preset (`https://api.openai.com/v1/audio/transcriptions`).
    pub fn openai(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new("https://api.openai.com/v1/audio/transcriptions", model).with_api_key(api_key)
    }

    /// Azure OpenAI preset.
    ///
    /// The caller passes the deployment URL
    /// (`https://{resource}.openai.azure.com/openai/deployments/{deployment}/audio/transcriptions`)
    /// plus the `api-version`, because the deployment name is part of the path
    /// and cannot be derived from the model id.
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

    /// Groq preset (`https://api.groq.com/openai/v1/audio/transcriptions`).
    pub fn groq(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new("https://api.groq.com/openai/v1/audio/transcriptions", model)
            .with_api_key(api_key)
    }

    /// Deepgram preset (`https://api.deepgram.com/v1/listen`).
    ///
    /// Deepgram authenticates with `Authorization: Token <key>`; the
    /// transport adds the scheme, so `api_key` holds the bare key.
    pub fn deepgram(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        let mut config = Self::new("https://api.deepgram.com/v1/listen", model)
            .with_api_key(api_key)
            .with_api_key_header("Authorization");
        config.protocol = TranscriptionProtocol::Deepgram;
        config
    }

    /// ElevenLabs preset (`https://api.elevenlabs.io/v1/speech-to-text`).
    pub fn elevenlabs(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        let mut config = Self::new("https://api.elevenlabs.io/v1/speech-to-text", model)
            .with_api_key(api_key)
            .with_api_key_header("xi-api-key");
        config.protocol = TranscriptionProtocol::ElevenLabs;
        config
    }

    /// Preset for a self-hosted OpenAI-compatible server (whisper.cpp server,
    /// faster-whisper-server, vLLM, LocalAI, FunASR's OpenAI bridge).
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
                "transcription base_url is required".to_string(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(llm_suite_common::ProviderError::Config(
                "transcription model is required".to_string(),
            ));
        }
        if self.timeout_secs == 0 {
            return Err(llm_suite_common::ProviderError::Config(
                "transcription timeout_secs must be greater than zero".to_string(),
            ));
        }
        url::Url::parse(&self.base_url).map_err(|err| {
            llm_suite_common::ProviderError::Config(format!(
                "invalid transcription base_url: {err}"
            ))
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_point_at_the_documented_endpoints() {
        let openai = TranscriptionConfig::openai("sk-test", "whisper-1");
        assert_eq!(
            openai.base_url,
            "https://api.openai.com/v1/audio/transcriptions"
        );
        assert_eq!(openai.api_key_header, None);
        assert_eq!(openai.protocol, TranscriptionProtocol::OpenAiCompatible);

        assert_eq!(
            TranscriptionConfig::groq("gsk-test", "whisper-large-v3").base_url,
            "https://api.groq.com/openai/v1/audio/transcriptions"
        );

        let deepgram = TranscriptionConfig::deepgram("dg-test", "nova-2");
        assert_eq!(deepgram.base_url, "https://api.deepgram.com/v1/listen");
        assert_eq!(deepgram.api_key_header.as_deref(), Some("Authorization"));
        assert_eq!(deepgram.protocol, TranscriptionProtocol::Deepgram);

        let eleven = TranscriptionConfig::elevenlabs("xi-test", "scribe_v1");
        assert_eq!(
            eleven.base_url,
            "https://api.elevenlabs.io/v1/speech-to-text"
        );
        assert_eq!(eleven.api_key_header.as_deref(), Some("xi-api-key"));
        assert_eq!(eleven.protocol, TranscriptionProtocol::ElevenLabs);

        let azure = TranscriptionConfig::azure(
            "https://r.openai.azure.com/openai/deployments/whisper/audio/transcriptions",
            "2024-06-01",
            "az-key",
            "whisper-1",
        );
        assert_eq!(azure.api_key_header.as_deref(), Some("api-key"));
        assert_eq!(
            azure.query_params.get("api-version").map(String::as_str),
            Some("2024-06-01")
        );
    }

    #[test]
    fn validation_rejects_incomplete_wiring() {
        let mut config = TranscriptionConfig::openai("sk-test", "whisper-1");
        config.base_url = String::new();
        assert!(config.validate().is_err());

        let config = TranscriptionConfig::openai("sk-test", " ");
        assert!(config.validate().is_err());

        let mut config = TranscriptionConfig::openai("sk-test", "whisper-1");
        config.base_url = "not-a-url".to_string();
        assert!(config.validate().is_err());

        let mut config = TranscriptionConfig::openai("sk-test", "whisper-1");
        config.timeout_secs = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn protocol_defaults_for_older_config_files() {
        let config: TranscriptionConfig = serde_json::from_value(serde_json::json!({
            "base_url": "http://127.0.0.1:8080/v1/audio/transcriptions",
            "model": "whisper-1"
        }))
        .expect("deserialize");
        assert_eq!(config.protocol, TranscriptionProtocol::OpenAiCompatible);
        assert_eq!(config.timeout_secs, DEFAULT_TIMEOUT_SECS);
    }
}
