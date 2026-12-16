//! Speech synthesis through the gateway.
//!
//! Same shape as image generation: no codec, a short-lived provider built from
//! the resolved profile on every call, so a rotated credential reaches the next
//! synthesis without an explicit eviction. The profile translation is shared
//! with the other media capabilities (`media.rs`); the protocol (OpenAI
//! contract or ElevenLabs) comes from the profile's `custom` format name, so a
//! host configures a vendor endpoint without a new profile field.

use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_speech::SpeechProvider;
use llm_suite_types::llm::LlmProfile;
use llm_suite_types::AudioOutput;

use super::media::{media_endpoint_from_profile, provider_error_to_llm, MediaKind};
use super::LlmGateway;

impl LlmGateway {
    /// Synthesizes speech with the model bound to `profile_id`.
    ///
    /// The text is checked before the profile is looked up: an empty request
    /// must not depend on a registered profile to fail.
    pub async fn synthesize(
        &self,
        profile_id: &str,
        request: &llm_suite_speech::SpeechRequest,
    ) -> LlmResult<AudioOutput> {
        if request.text.trim().is_empty() {
            return Err(LlmError::ConfigError(
                "speech text must not be empty".to_string(),
            ));
        }
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Speech)
            .await?;
        tracing::debug!(
            profile_id = profile_id,
            model = endpoint.model.as_str(),
            endpoint = endpoint.base_url.as_str(),
            "llm speech request dispatched"
        );
        let provider = llm_suite_speech::provider_from_config(endpoint.into_speech_config())
            .map_err(provider_error_to_llm)?;
        provider
            .synthesize(request)
            .await
            .map_err(provider_error_to_llm)
    }

    /// Streaming variant of [`Self::synthesize`].
    ///
    /// The chunk framing (raw container or SSE) comes from the profile, so the
    /// caller always receives [`llm_suite_speech::AudioChunkStream`].
    pub async fn synthesize_stream(
        &self,
        profile_id: &str,
        request: &llm_suite_speech::SpeechRequest,
    ) -> LlmResult<llm_suite_speech::AudioChunkStream> {
        if request.text.trim().is_empty() {
            return Err(LlmError::ConfigError(
                "speech text must not be empty".to_string(),
            ));
        }
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Speech)
            .await?;
        let provider = llm_suite_speech::provider_from_config(endpoint.into_speech_config())
            .map_err(provider_error_to_llm)?;
        provider
            .synthesize_stream(request)
            .await
            .map_err(provider_error_to_llm)
    }
}

/// Build the speech config from an effective (auth-resolved) profile.
pub fn speech_config_for_profile(
    profile: &LlmProfile,
) -> LlmResult<llm_suite_speech::SpeechConfig> {
    Ok(media_endpoint_from_profile(profile, MediaKind::Speech)?.into_speech_config())
}

/// Build the provider an effective profile describes.
pub fn speech_provider_for_profile(profile: &LlmProfile) -> LlmResult<Box<dyn SpeechProvider>> {
    llm_suite_speech::provider_from_config(speech_config_for_profile(profile)?)
        .map_err(provider_error_to_llm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::LlmFormat;

    fn profile() -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "tts".to_string(),
            name: "tts".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: None,
            model: "gpt-4o-mini-tts".to_string(),
            supported_thinking_levels: Vec::new(),
            api_key: Some("sk-test".to_string()),
            base_url: Some("https://api.openai.com/v1".to_string()),
            parameters: None,
            generation: None,
            timeout: None,
            max_retries: None,
            retry_delay: None,
            headers: None,
            metadata: None,
            tool_call_protocol: None,
            auth_type: None,
            custom_headers: None,
            custom_body: None,
            custom_body_enabled: None,
            query_params: None,
            stream_options: None,
            prompt_caching: None,
            token_estimation: None,
            context_window_size: None,
            max_output_tokens: None,
            proxy: None,
            no_proxy: None,
            circuit_breaker: None,
            auth: None,
            compat: None,
            identity: None,
            transport: None,
            env: None,
        }
    }

    #[test]
    fn config_points_at_the_speech_endpoint() {
        let config = speech_config_for_profile(&profile()).expect("config");
        assert_eq!(config.base_url, "https://api.openai.com/v1/audio/speech");
        assert_eq!(config.model, "gpt-4o-mini-tts");
        assert_eq!(config.api_key.as_deref(), Some("sk-test"));
        assert_eq!(config.timeout_secs, 120);
    }

    #[test]
    fn a_custom_format_selects_elevenlabs() {
        let mut pending = profile();
        pending.format = LlmFormat::Custom("elevenlabs".to_string());
        pending.base_url = Some("https://api.elevenlabs.io".to_string());
        let provider = speech_provider_for_profile(&pending).expect("provider");
        assert_eq!(provider.protocol_name(), "elevenlabs");
    }

    #[test]
    fn a_profile_without_base_url_is_a_config_error() {
        let mut pending = profile();
        pending.base_url = None;
        assert!(speech_config_for_profile(&pending).is_err());
    }

    #[tokio::test]
    async fn empty_text_fails_before_the_profile_lookup() {
        let gateway = LlmGateway::new();
        let error = gateway
            .synthesize(
                "missing",
                &llm_suite_speech::SpeechRequest::new("", "alloy"),
            )
            .await
            .expect_err("empty text");
        assert!(matches!(error, LlmError::ConfigError(_)));
    }

    #[tokio::test]
    async fn unknown_profile_fails_before_http() {
        let gateway = LlmGateway::new();
        let error = gateway
            .synthesize(
                "missing",
                &llm_suite_speech::SpeechRequest::new("hi", "alloy"),
            )
            .await
            .expect_err("unknown profile");
        assert!(matches!(error, LlmError::ProfileNotFound(_)));
    }
}
