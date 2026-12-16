//! Speech-to-text through the gateway.
//!
//! Same shape as the other media capabilities: no codec, a short-lived provider
//! per call, one shared profile translation. The protocol (OpenAI-compatible,
//! Deepgram, ElevenLabs) comes from the profile's `custom` format name.

use llm_suite_codec::error::LlmResult;
use llm_suite_transcription::TranscriptionProvider;
use llm_suite_types::llm::LlmProfile;

use super::media::{media_endpoint_from_profile, provider_error_to_llm, MediaKind};
use super::LlmGateway;

impl LlmGateway {
    /// Transcribes audio with the model bound to `profile_id`.
    ///
    /// The request shape is checked before the profile is looked up, so a
    /// malformed request fails fast; whether the endpoint can *serve* it
    /// (subtitles from Deepgram, say) is reported by the provider before the
    /// upload.
    pub async fn transcribe(
        &self,
        profile_id: &str,
        request: &llm_suite_transcription::TranscriptionRequest,
    ) -> LlmResult<llm_suite_transcription::TranscriptionResult> {
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Transcription)
            .await?;
        tracing::debug!(
            profile_id = profile_id,
            model = endpoint.model.as_str(),
            endpoint = endpoint.base_url.as_str(),
            "llm transcription request dispatched"
        );
        let provider =
            llm_suite_transcription::provider_from_config(endpoint.into_transcription_config())
                .map_err(provider_error_to_llm)?;
        provider
            .transcribe(request)
            .await
            .map_err(provider_error_to_llm)
    }

    /// Streaming variant of [`Self::transcribe`].
    pub async fn transcribe_stream(
        &self,
        profile_id: &str,
        request: &llm_suite_transcription::TranscriptionRequest,
    ) -> LlmResult<llm_suite_transcription::TranscriptStream> {
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Transcription)
            .await?;
        let provider =
            llm_suite_transcription::provider_from_config(endpoint.into_transcription_config())
                .map_err(provider_error_to_llm)?;
        provider
            .transcribe_stream(request)
            .await
            .map_err(provider_error_to_llm)
    }
}

/// Build the transcription config from an effective (auth-resolved) profile.
pub fn transcription_config_for_profile(
    profile: &LlmProfile,
) -> LlmResult<llm_suite_transcription::TranscriptionConfig> {
    Ok(media_endpoint_from_profile(profile, MediaKind::Transcription)?.into_transcription_config())
}

/// Build the provider an effective profile describes.
pub fn transcription_provider_for_profile(
    profile: &LlmProfile,
) -> LlmResult<Box<dyn TranscriptionProvider>> {
    llm_suite_transcription::provider_from_config(transcription_config_for_profile(profile)?)
        .map_err(provider_error_to_llm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_codec::error::LlmError;
    use llm_suite_types::llm::LlmFormat;

    fn profile() -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "asr".to_string(),
            name: "asr".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: None,
            model: "whisper-1".to_string(),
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
    fn config_points_at_the_transcription_endpoint() {
        let config = transcription_config_for_profile(&profile()).expect("config");
        assert_eq!(
            config.base_url,
            "https://api.openai.com/v1/audio/transcriptions"
        );
        assert_eq!(config.model, "whisper-1");
        assert_eq!(config.timeout_secs, 120);
    }

    #[test]
    fn custom_formats_select_the_vendor_transport() {
        let mut deepgram = profile();
        deepgram.format = LlmFormat::Custom("deepgram".to_string());
        deepgram.base_url = Some("https://api.deepgram.com".to_string());
        let provider = transcription_provider_for_profile(&deepgram).expect("provider");
        assert_eq!(provider.protocol_name(), "deepgram");

        let mut eleven = profile();
        eleven.format = LlmFormat::Custom("elevenlabs".to_string());
        eleven.base_url = Some("https://api.elevenlabs.io".to_string());
        let provider = transcription_provider_for_profile(&eleven).expect("provider");
        assert_eq!(provider.protocol_name(), "elevenlabs");
    }

    #[tokio::test]
    async fn unknown_profile_fails_before_http() {
        let gateway = LlmGateway::new();
        let request =
            llm_suite_transcription::TranscriptionRequest::new(llm_suite_types::AudioInput::bytes(
                b"RIFF\0\0\0\0WAVE".to_vec(),
                llm_suite_types::AudioFormat::Wav,
            ));
        let error = gateway
            .transcribe("missing", &request)
            .await
            .expect_err("unknown profile");
        assert!(matches!(error, LlmError::ProfileNotFound(_)));
    }
}
