//! Realtime session configuration and protocol selection.

use std::collections::HashMap;
use std::time::Duration;

use llm_suite_common::ProviderError;
use llm_suite_types::AudioStreamFormat;

use crate::error::Result;

/// Which wire protocol a session speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RealtimeProtocolKind {
    /// OpenAI Realtime, full conversation (audio in, audio + transcript out).
    OpenAiRealtime,
    /// OpenAI Realtime in transcription-only mode.
    OpenAiTranscription,
    /// Deepgram live streaming transcription (binary uplink).
    DeepgramLive,
    /// ElevenLabs stream-input text-to-speech.
    ElevenLabs,
    /// Gemini Live bidirectional generate-content.
    GeminiLive,
}

/// Who decides that a user turn is complete.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TurnDetection {
    /// The provider's server-side voice-activity detection ends the turn.
    #[default]
    Server,
    /// The host calls `commit()` explicitly.
    Client,
    /// No turn detection; the session streams continuously.
    Disabled,
}

/// Everything needed to open one realtime session.
#[derive(Debug, Clone)]
pub struct RealtimeConfig {
    /// HTTP(S) base URL; the protocol layer swaps the scheme to `ws(s)`.
    pub base_url: String,
    pub api_key: Option<String>,
    /// Header name for the key (`Authorization`, `Token`, `xi-api-key`, …).
    /// When it is `authorization` (or `None`) the key is sent as `Bearer`.
    pub api_key_header: Option<String>,
    pub model: String,
    pub protocol: RealtimeProtocolKind,
    pub proxy: Option<String>,
    pub no_proxy: Vec<String>,
    pub connect_timeout_secs: Option<u64>,
    /// Accept an invalid TLS certificate — for local, self-signed endpoints.
    pub danger_accept_invalid_certs: bool,
    pub headers: HashMap<String, String>,
    /// Query parameters appended to the socket URL (Deepgram's encoding, etc.).
    pub query_params: HashMap<String, String>,
    pub turn_detection: TurnDetection,
    pub idle_keepalive_secs: Option<u64>,
}

impl RealtimeConfig {
    /// Minimal config for a provider. Other knobs keep their defaults.
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        protocol: RealtimeProtocolKind,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            api_key_header: None,
            model: model.into(),
            protocol,
            proxy: None,
            no_proxy: Vec::new(),
            connect_timeout_secs: None,
            danger_accept_invalid_certs: false,
            headers: HashMap::new(),
            query_params: HashMap::new(),
            turn_detection: TurnDetection::default(),
            idle_keepalive_secs: None,
        }
    }

    /// Validate the shape without contacting the provider: non-empty URL/model
    /// and a parseable base URL. No model allow-list — providers add models
    /// faster than any static list can follow.
    pub fn validate(&self) -> Result<()> {
        if self.base_url.trim().is_empty() {
            return Err(ProviderError::Config("realtime base_url is empty".into()));
        }
        if self.model.trim().is_empty() {
            return Err(ProviderError::Config("realtime model is empty".into()));
        }
        let lower = self.base_url.to_ascii_lowercase();
        if !(lower.starts_with("http://") || lower.starts_with("https://")) {
            return Err(ProviderError::Config(format!(
                "realtime base_url must be http(s), got '{}'",
                self.base_url
            )));
        }
        Ok(())
    }

    /// The audio format this protocol expects, for host-side validation before
    /// the first frame is pushed.
    pub fn required_format(&self) -> AudioStreamFormat {
        match self.protocol {
            RealtimeProtocolKind::GeminiLive => AudioStreamFormat::gemini_input(),
            // OpenAI realtime/transcription, ElevenLabs (input is text) and
            // Deepgram (configurable, defaults to the common PCM16) all use
            // the OpenAI default unless a Deepgram query override is present.
            _ => AudioStreamFormat::openai_realtime(),
        }
    }

    /// Effective keepalive interval: explicit value, or the protocol default
    /// (Deepgram needs 5s to avoid its 10s idle disconnect; others send none).
    pub fn keepalive_interval(&self) -> Option<Duration> {
        if let Some(secs) = self.idle_keepalive_secs {
            return (secs > 0).then(|| Duration::from_secs(secs));
        }
        match self.protocol {
            RealtimeProtocolKind::DeepgramLive => Some(Duration::from_secs(5)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_empty_and_non_http_urls() {
        let mut cfg = RealtimeConfig::new("", "m", RealtimeProtocolKind::DeepgramLive);
        assert!(cfg.validate().is_err());
        cfg.base_url = "wss://already-a-socket.test".into();
        assert!(cfg.validate().is_err(), "base_url must be http(s)");
        cfg.base_url = "https://api.deepgram.com".into();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn deepgram_defaults_to_a_five_second_keepalive() {
        let cfg = RealtimeConfig::new("https://x.test", "nova", RealtimeProtocolKind::DeepgramLive);
        assert_eq!(cfg.idle_keepalive_secs, None);
        assert_eq!(cfg.keepalive_interval(), Some(Duration::from_secs(5)));
    }
}
