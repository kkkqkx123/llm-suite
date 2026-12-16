//! Image generation through the gateway.
//!
//! The chat paths (`generate` / `generate_stream`) resolve a codec and a
//! cached transport client. Image generation has no codec: every
//! OpenAI-compatible images endpoint speaks the same
//! `POST {base}/images/generations` contract, so the gateway builds a
//! short-lived [`OpenAiCompatibleImagesProvider`] from the resolved profile
//! on each call instead of caching a client. Profiles resolve exactly as
//! chat does (provider defaults merged at registration, auth applied per
//! call), so a rotated credential reaches the next images call without an
//! explicit eviction.
//!
//! The profile-to-endpoint translation itself lives in `media.rs`, shared with
//! the speech and transcription entries.

use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_images::ImageGenerationProvider;
use llm_suite_types::llm::LlmProfile;

use super::media::{join_media_url, media_endpoint_from_profile, MediaKind};
use super::LlmGateway;

impl LlmGateway {
    /// Generate images with the model bound to `profile_id`.
    ///
    /// Resolution mirrors [`LlmGateway::prepare`]: the stored profile is
    /// loaded, the attached auth registry (when any) injects the effective
    /// key, and the endpoint plus transport knobs come from the effective
    /// profile. The provider transport is constructed per call; there is
    /// no cached images client to evict.
    pub async fn generate_images(
        &self,
        profile_id: &str,
        prompt: &str,
        options: &llm_suite_images::ImagesOptions,
    ) -> LlmResult<llm_suite_images::ImagesResult> {
        if prompt.is_empty() {
            return Err(LlmError::ConfigError(
                "image prompt must not be empty".to_string(),
            ));
        }
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Images)
            .await?;
        tracing::debug!(
            profile_id = profile_id,
            model = endpoint.model.as_str(),
            endpoint = endpoint.base_url.as_str(),
            "llm images request dispatched"
        );
        let provider =
            llm_suite_images::OpenAiCompatibleImagesProvider::new(endpoint.into_images_context())
                .map_err(super::media::provider_error_to_llm)?;
        provider
            .generate_images(prompt, options)
            .await
            .map_err(super::media::provider_error_to_llm)
    }
}

/// Build the images endpoint context from an effective (auth-resolved) profile.
///
/// Kept as the pure, single-profile entry point: `generate_images` goes
/// through the shared `media` resolver instead, so the three media
/// capabilities share one profile translation.
pub fn images_context_for_profile(
    profile: &LlmProfile,
) -> LlmResult<llm_suite_images::ImagesContext> {
    Ok(media_endpoint_from_profile(profile, MediaKind::Images)?.into_images_context())
}

/// Join `{base_url}/images/generations` unless the URL already carries the
/// images path. Trailing slashes are tolerated.
pub fn join_images_url(base_url: &str) -> String {
    join_media_url(base_url, MediaKind::Images)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::LlmFormat;

    fn profile() -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "p1".to_string(),
            name: "p1".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: None,
            model: "dall-e-3".to_string(),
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
    fn joins_images_endpoint_without_duplication() {
        assert_eq!(
            join_images_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/images/generations"
        );
        assert_eq!(
            join_images_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/images/generations"
        );
        assert_eq!(
            join_images_url("https://api.openai.com/v1/images/generations"),
            "https://api.openai.com/v1/images/generations"
        );
    }

    #[test]
    fn context_carries_profile_transport_policy() {
        let mut pending = profile();
        pending.proxy = Some("http://127.0.0.1:8080".to_string());
        pending.no_proxy = Some(vec!["localhost".to_string()]);
        let context = images_context_for_profile(&pending).expect("context");
        assert_eq!(
            context.base_url,
            "https://api.openai.com/v1/images/generations"
        );
        assert_eq!(context.model, "dall-e-3");
        assert_eq!(context.api_key.as_deref(), Some("sk-test"));
        assert_eq!(context.proxy.as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(context.no_proxy, vec!["localhost".to_string()]);
    }

    #[test]
    fn context_carries_identity_and_transport() {
        let mut pending = profile();
        pending.identity = Some(llm_suite_types::llm::LlmIdentity {
            user_agent: Some("my-app/1.0".to_string()),
            app_name: Some("my app".to_string()),
            app_url: Some("https://example.com".to_string()),
        });
        pending.transport = Some(llm_suite_types::llm::LlmHttpTransport {
            connect_timeout_secs: Some(2),
            danger_accept_invalid_certs: Some(true),
        });
        let context = images_context_for_profile(&pending).expect("context");
        assert_eq!(
            context.headers.get("User-Agent").map(String::as_str),
            Some("my-app/1.0")
        );
        assert_eq!(
            context.headers.get("X-Title").map(String::as_str),
            Some("my app")
        );
        assert_eq!(
            context.headers.get("HTTP-Referer").map(String::as_str),
            Some("https://example.com")
        );
        assert_eq!(context.connect_timeout_secs, Some(2));
        assert_eq!(context.danger_accept_invalid_certs, Some(true));
    }

    #[test]
    fn explicit_headers_win_over_identity_in_images_context() {
        let mut pending = profile();
        pending.identity = Some(llm_suite_types::llm::LlmIdentity {
            user_agent: Some("identity/1.0".to_string()),
            app_name: None,
            app_url: None,
        });
        pending.custom_headers = Some(
            [("User-Agent".to_string(), serde_json::json!("explicit/2.0"))]
                .into_iter()
                .collect(),
        );
        let context = images_context_for_profile(&pending).expect("context");
        assert_eq!(
            context.headers.get("User-Agent").map(String::as_str),
            Some("explicit/2.0"),
            "explicit headers must win over identity defaults"
        );
    }

    #[test]
    fn missing_base_url_fails_before_http() {
        let mut pending = profile();
        pending.base_url = None;
        assert!(images_context_for_profile(&pending).is_err());
    }

    #[tokio::test]
    async fn empty_prompt_fails_without_profile_lookup() {
        let gateway = LlmGateway::new();
        let err = gateway
            .generate_images("missing", "", &llm_suite_images::ImagesOptions::new())
            .await
            .expect_err("empty prompt must fail");
        assert!(matches!(err, LlmError::ConfigError(_)));
    }

    #[tokio::test]
    async fn unknown_profile_fails_before_http() {
        let gateway = LlmGateway::new();
        let err = gateway
            .generate_images("missing", "a cat", &llm_suite_images::ImagesOptions::new())
            .await
            .expect_err("unknown profile must fail");
        assert!(matches!(err, LlmError::ProfileNotFound(_)));
    }
}
