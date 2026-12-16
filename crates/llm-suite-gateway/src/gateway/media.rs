//! Profile resolution shared by the media capabilities.
//!
//! Image generation, speech synthesis and transcription all bypass the chat
//! codec path: they build a short-lived provider from a resolved profile on
//! every call. The profile-to-endpoint translation (auth overlay, proxy
//! takeover, timeout, transport knobs, identity headers, custom headers,
//! query parameters, URL joining) is identical for all three, so it lives
//! here once instead of three times.
//!
//! Nothing here caches: a rotated credential reaches the next call without an
//! explicit eviction, which is the same contract the chat path has.

use std::collections::HashMap;

use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_types::llm::{LlmFormat, LlmProfile};

use super::LlmGateway;

/// Which media capability an endpoint is being resolved for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// Image generation (`POST {base}/images/generations`).
    Images,
    /// Speech-to-text (`POST {base}/audio/transcriptions`).
    Transcription,
    /// Text-to-speech (`POST {base}/audio/speech`).
    Speech,
    /// Realtime voice session (`wss://…`). The suffix is unused here: the
    /// protocol module derives its own socket endpoint from `base_url`.
    Realtime,
}

impl MediaKind {
    /// Path appended to an API root that does not name the endpoint already.
    pub const fn suffix(self) -> &'static str {
        match self {
            MediaKind::Images => "images/generations",
            MediaKind::Transcription => "audio/transcriptions",
            MediaKind::Speech => "audio/speech",
            // Realtime protocols build their own path; no suffix is appended.
            MediaKind::Realtime => "",
        }
    }

    /// Human-readable name for error messages.
    pub const fn label(self) -> &'static str {
        match self {
            MediaKind::Images => "image generation",
            MediaKind::Transcription => "speech-to-text",
            MediaKind::Speech => "text-to-speech",
            MediaKind::Realtime => "realtime voice",
        }
    }
}

/// An effective profile flattened into what a media provider needs.
#[derive(Debug, Clone)]
pub struct MediaEndpoint {
    /// Full endpoint URL.
    pub base_url: String,
    /// Resolved credential, when the profile has one.
    pub api_key: Option<String>,
    /// Model served at the endpoint.
    pub model: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Proxy URL, when configured.
    pub proxy: Option<String>,
    /// Hosts that bypass the proxy.
    pub no_proxy: Vec<String>,
    /// Extra headers, identity defaults already merged under the explicit ones.
    pub headers: HashMap<String, String>,
    /// Extra query parameters.
    pub query_params: HashMap<String, String>,
    /// TCP/TLS connect timeout in seconds.
    pub connect_timeout_secs: Option<u64>,
    /// Accept invalid TLS certificates.
    pub danger_accept_invalid_certs: Option<bool>,
    /// Protocol hint taken from a `Custom` profile format, lowercased.
    ///
    /// This is how a host says "this profile is Deepgram, not OpenAI" without
    /// the gateway needing a new profile field: `format: custom("deepgram")`.
    /// Absent means the OpenAI-compatible contract.
    pub protocol_hint: Option<String>,
}

impl MediaEndpoint {
    /// Model id with the `-dall-e` style provider prefix left untouched.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Whether the profile names Deepgram.
    pub fn is_deepgram(&self) -> bool {
        matches!(self.protocol_hint.as_deref(), Some("deepgram"))
    }

    /// Whether the profile names ElevenLabs.
    pub fn is_elevenlabs(&self) -> bool {
        matches!(self.protocol_hint.as_deref(), Some("elevenlabs"))
    }

    /// Whether the profile names Azure OpenAI.
    pub fn is_azure(&self) -> bool {
        matches!(
            self.protocol_hint.as_deref(),
            Some("azure") | Some("azure-openai")
        )
    }

    /// Builds the images context.
    pub fn into_images_context(self) -> llm_suite_images::ImagesContext {
        let mut context = llm_suite_images::ImagesContext::new(self.base_url, self.model);
        context.api_key = self.api_key;
        context.timeout_secs = self.timeout_secs;
        context.proxy = self.proxy;
        context.no_proxy = self.no_proxy;
        context.headers = self.headers;
        context.query_params = self.query_params;
        context.connect_timeout_secs = self.connect_timeout_secs;
        context.danger_accept_invalid_certs = self.danger_accept_invalid_certs;
        context
    }

    /// Builds a realtime-session config from the resolved profile.
    ///
    /// The protocol is chosen by the `Custom` format hint (`deepgram`,
    /// `elevenlabs`, `openai-realtime`, `gemini`), matching how the speech and
    /// transcription gateways pick a provider without new profile fields.
    #[cfg(feature = "realtime")]
    pub fn into_realtime_config(
        self,
        protocol: llm_suite_realtime::RealtimeProtocolKind,
        turn_detection: llm_suite_realtime::TurnDetection,
    ) -> llm_suite_realtime::RealtimeConfig {
        let mut cfg = llm_suite_realtime::RealtimeConfig::new(self.base_url, self.model, protocol);
        cfg.api_key = self.api_key;
        cfg.api_key_header = match protocol {
            llm_suite_realtime::RealtimeProtocolKind::ElevenLabs => Some("xi-api-key".to_string()),
            llm_suite_realtime::RealtimeProtocolKind::DeepgramLive => {
                Some("Authorization".to_string())
            }
            _ => None,
        };
        cfg.proxy = self.proxy;
        cfg.no_proxy = self.no_proxy;
        cfg.connect_timeout_secs = self.connect_timeout_secs;
        cfg.danger_accept_invalid_certs = self.danger_accept_invalid_certs.unwrap_or(false);
        cfg.headers = self.headers;
        cfg.query_params = self.query_params;
        cfg.turn_detection = turn_detection;
        cfg
    }

    /// Builds the speech-synthesis config.
    pub fn into_speech_config(self) -> llm_suite_speech::SpeechConfig {
        let elevenlabs = self.is_elevenlabs();
        let azure = self.is_azure();
        let mut config = llm_suite_speech::SpeechConfig::new(self.base_url, self.model);
        config.api_key = self.api_key;
        config.timeout_secs = self.timeout_secs;
        config.proxy = self.proxy;
        config.no_proxy = self.no_proxy;
        config.headers = self.headers;
        config.query_params = self.query_params;
        config.connect_timeout_secs = self.connect_timeout_secs;
        config.danger_accept_invalid_certs = self.danger_accept_invalid_certs;
        if elevenlabs {
            config.protocol = llm_suite_speech::SpeechProtocol::ElevenLabs;
            config.api_key_header = Some("xi-api-key".to_string());
        } else if azure {
            config.api_key_header = Some("api-key".to_string());
        }
        config
    }

    /// Builds the transcription config.
    pub fn into_transcription_config(self) -> llm_suite_transcription::TranscriptionConfig {
        let deepgram = self.is_deepgram();
        let elevenlabs = self.is_elevenlabs();
        let azure = self.is_azure();
        let mut config =
            llm_suite_transcription::TranscriptionConfig::new(self.base_url, self.model);
        config.api_key = self.api_key;
        config.timeout_secs = self.timeout_secs;
        config.proxy = self.proxy;
        config.no_proxy = self.no_proxy;
        config.headers = self.headers;
        config.query_params = self.query_params;
        config.connect_timeout_secs = self.connect_timeout_secs;
        config.danger_accept_invalid_certs = self.danger_accept_invalid_certs;
        if deepgram {
            config.protocol = llm_suite_transcription::TranscriptionProtocol::Deepgram;
            // Deepgram's scheme is `Token`, which its transport adds itself.
            config.api_key_header = Some("Authorization".to_string());
        } else if elevenlabs {
            config.protocol = llm_suite_transcription::TranscriptionProtocol::ElevenLabs;
            config.api_key_header = Some("xi-api-key".to_string());
        } else if azure {
            config.api_key_header = Some("api-key".to_string());
        }
        config
    }
}

impl LlmGateway {
    /// Resolves `profile_id` into the endpoint a media capability needs.
    ///
    /// Mirrors [`LlmGateway::prepare`] up to the point where a codec would be
    /// selected: the stored profile is loaded, the auth registry (when
    /// attached) injects the effective key, and the env proxy override is
    /// applied. No client is cached.
    pub async fn resolve_media_endpoint(
        &self,
        profile_id: &str,
        kind: MediaKind,
    ) -> LlmResult<MediaEndpoint> {
        let profile = self.resolved_media_profile(profile_id).await?;
        media_endpoint_from_profile(&profile, kind)
    }

    /// The auth-resolved profile a media call would use.
    ///
    /// Split out so a caller can inspect the effective profile (model, proxy)
    /// without building an endpoint.
    pub async fn resolved_media_profile(&self, profile_id: &str) -> LlmResult<LlmProfile> {
        let stored = self.resolve_profile(profile_id)?;
        let mut profile = match self.auth.as_ref() {
            Some(registry) => {
                // A per-profile env overlay shadows the registry context for
                // this resolution only, exactly like `prepare`.
                let overlay: Option<std::sync::Arc<dyn llm_suite_auth::AuthContext>> = stored
                    .env
                    .as_ref()
                    .filter(|map| !map.is_empty())
                    .map(|map| {
                        std::sync::Arc::new(llm_suite_auth::OverlayAuthContext::new(
                            registry.context().clone(),
                            map.clone(),
                        ))
                            as std::sync::Arc<dyn llm_suite_auth::AuthContext>
                    });
                match overlay.as_ref() {
                    Some(context) => registry
                        .apply_with_context(&stored, context)
                        .await
                        .map_err(|e| LlmError::ConfigError(e.to_string()))?
                        .map(|resolved| resolved.profile)
                        .unwrap_or(stored),
                    None => registry
                        .apply(&stored)
                        .await
                        .map_err(|e| LlmError::ConfigError(e.to_string()))?
                        .map(|resolved| resolved.profile)
                        .unwrap_or(stored),
                }
            }
            None => stored,
        };
        profile.proxy =
            super::proxy_auth::effective_proxy_url(self.auth.as_deref(), &profile).await?;
        Ok(profile)
    }
}

/// Flattens an effective profile into a [`MediaEndpoint`].
///
/// The profile `base_url` names the API root (`https://api.openai.com/v1`) or
/// the endpoint itself; [`join_media_url`] appends the capability path only
/// when it is missing. Timeout, proxy, bypass list, extra headers, query
/// parameters, client identity and connection-level transport knobs travel
/// verbatim, so a media call observes the same transport policy as chat.
pub fn media_endpoint_from_profile(
    profile: &LlmProfile,
    kind: MediaKind,
) -> LlmResult<MediaEndpoint> {
    let base_url = profile.base_url.clone().ok_or_else(|| {
        LlmError::ConfigError(format!(
            "profile '{}' has no base_url for {}",
            profile.id,
            kind.label()
        ))
    })?;
    let protocol_hint = match &profile.format {
        LlmFormat::Custom(name) => Some(name.to_ascii_lowercase()),
        _ => None,
    };
    let endpoint = MediaEndpoint {
        base_url: join_media_url_for(&base_url, kind, protocol_hint.as_deref()),
        api_key: profile.api_key.clone(),
        model: profile.model.clone(),
        timeout_secs: profile.timeout.unwrap_or(default_timeout_secs(kind)),
        proxy: profile.proxy.clone(),
        no_proxy: profile.no_proxy.clone().unwrap_or_default(),
        headers: HashMap::new(),
        query_params: HashMap::new(),
        connect_timeout_secs: profile
            .transport
            .as_ref()
            .and_then(|transport| transport.connect_timeout_secs),
        danger_accept_invalid_certs: profile
            .transport
            .as_ref()
            .and_then(|transport| transport.danger_accept_invalid_certs),
        protocol_hint,
    };
    let mut endpoint = endpoint;
    // Identity defaults first so explicit headers win per name below.
    if let Some(identity) = profile.identity.as_ref() {
        if let Some(user_agent) = identity.user_agent.as_deref() {
            endpoint
                .headers
                .entry("User-Agent".to_string())
                .or_insert_with(|| user_agent.to_string());
        }
        if let Some(app_url) = identity.app_url.as_deref() {
            endpoint
                .headers
                .entry("HTTP-Referer".to_string())
                .or_insert_with(|| app_url.to_string());
        }
        if let Some(app_name) = identity.app_name.as_deref() {
            endpoint
                .headers
                .entry("X-Title".to_string())
                .or_insert_with(|| app_name.to_string());
        }
    }
    for (name, value) in metadata_headers(profile.headers.as_ref()) {
        endpoint.headers.insert(name, value);
    }
    for (name, value) in metadata_headers(profile.custom_headers.as_ref()) {
        endpoint.headers.insert(name, value);
    }
    for (name, value) in metadata_headers(profile.query_params.as_ref()) {
        endpoint.query_params.insert(name, value);
    }
    Ok(endpoint)
}

/// Default timeout per capability.
///
/// Audio work is ordered of magnitude slower than chat: a transcription
/// uploads a file and then waits for the model, so a 60-second default would
/// cut requests that were about to succeed.
pub const fn default_timeout_secs(kind: MediaKind) -> u64 {
    match kind {
        MediaKind::Images => 60,
        MediaKind::Transcription | MediaKind::Speech => 120,
        // A voice session is long-lived; the connect timeout (not this
        // request timeout) bounds the handshake. No per-call deadline here.
        MediaKind::Realtime => 0,
    }
}

/// Joins `{base}/{suffix}` unless the URL already names the endpoint.
///
/// Trailing slashes are tolerated, and a profile that already carries the full
/// path (Deepgram `/v1/listen`, ElevenLabs `/v1/text-to-speech`) is left
/// alone: those vendors do not share OpenAI's shape, so appending an OpenAI
/// path to their URL would produce a 404 that looks like a bad key.
pub fn join_media_url(base_url: &str, kind: MediaKind) -> String {
    join_media_url_for(base_url, kind, None)
}

/// [`join_media_url`] with the profile's protocol hint taken into account.
///
/// A vendor profile may name only its service root
/// (`https://api.elevenlabs.io`); the hint decides which path that root needs,
/// because the OpenAI suffix would be wrong for it.
pub fn join_media_url_for(base_url: &str, kind: MediaKind, hint: Option<&str>) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if url_names_endpoint(trimmed, kind) {
        return trimmed.to_string();
    }
    format!("{trimmed}/{}", suffix_for(kind, hint))
}

/// Path a service root needs for `kind` under the given protocol.
fn suffix_for(kind: MediaKind, hint: Option<&str>) -> &'static str {
    match (kind, hint) {
        (MediaKind::Speech, Some("elevenlabs")) => "v1/text-to-speech",
        (MediaKind::Transcription, Some("elevenlabs")) => "v1/speech-to-text",
        (MediaKind::Transcription, Some("deepgram")) => "v1/listen",
        _ => kind.suffix(),
    }
}

/// Whether a URL already points at the capability endpoint.
fn url_names_endpoint(url: &str, kind: MediaKind) -> bool {
    let url = url.to_ascii_lowercase();
    match kind {
        MediaKind::Images => url.ends_with("images/generations"),
        MediaKind::Transcription => {
            url.ends_with("audio/transcriptions")
                || url.ends_with("/v1/listen")
                || url.ends_with("speech-to-text")
        }
        MediaKind::Speech => url.ends_with("audio/speech") || url.ends_with("text-to-speech"),
        // Realtime paths are derived by the protocol module from base_url;
        // never treat the base URL as already naming an endpoint.
        MediaKind::Realtime => false,
    }
}

fn metadata_headers(
    metadata: Option<&HashMap<String, serde_json::Value>>,
) -> Vec<(String, String)> {
    let Some(metadata) = metadata else {
        return Vec::new();
    };
    metadata
        .iter()
        .map(|(name, value)| {
            let rendered = match value {
                serde_json::Value::String(text) => text.clone(),
                _ => value.to_string(),
            };
            (name.clone(), rendered)
        })
        .collect()
}

/// Maps a capability-layer error onto the gateway error surface.
pub fn provider_error_to_llm(error: llm_suite_common::ProviderError) -> LlmError {
    match error {
        llm_suite_common::ProviderError::Config(message)
        | llm_suite_common::ProviderError::InvalidRequest(message) => {
            LlmError::ConfigError(message)
        }
        llm_suite_common::ProviderError::Provider {
            status,
            message,
            retry_after_ms,
        } => LlmError::ProviderError {
            status: Some(status),
            message,
            retry_after_ms,
        },
        llm_suite_common::ProviderError::Decode(message) => LlmError::InvalidResponse(message),
        llm_suite_common::ProviderError::Transport(message) => LlmError::StreamError(message),
        llm_suite_common::ProviderError::Timeout => LlmError::Timeout(0),
        llm_suite_common::ProviderError::CircuitOpen => LlmError::CircuitOpen,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::{LlmFormat, LlmProfile};

    fn profile(base_url: Option<&str>, model: &str) -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "p1".to_string(),
            name: "p1".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: None,
            model: model.to_string(),
            supported_thinking_levels: Vec::new(),
            api_key: Some("sk-test".to_string()),
            base_url: base_url.map(str::to_string),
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
    fn joins_each_capability_path_without_duplication() {
        assert_eq!(
            join_media_url("https://api.openai.com/v1", MediaKind::Images),
            "https://api.openai.com/v1/images/generations"
        );
        assert_eq!(
            join_media_url("https://api.openai.com/v1/", MediaKind::Transcription),
            "https://api.openai.com/v1/audio/transcriptions"
        );
        assert_eq!(
            join_media_url("https://api.openai.com/v1/audio/speech", MediaKind::Speech),
            "https://api.openai.com/v1/audio/speech"
        );
        // Vendor paths are not rewritten into OpenAI ones.
        assert_eq!(
            join_media_url(
                "https://api.deepgram.com/v1/listen",
                MediaKind::Transcription
            ),
            "https://api.deepgram.com/v1/listen"
        );
        assert_eq!(
            join_media_url(
                "https://api.elevenlabs.io/v1/text-to-speech",
                MediaKind::Speech
            ),
            "https://api.elevenlabs.io/v1/text-to-speech"
        );
        assert_eq!(
            join_media_url(
                "https://api.elevenlabs.io/v1/speech-to-text",
                MediaKind::Transcription
            ),
            "https://api.elevenlabs.io/v1/speech-to-text"
        );
    }

    #[test]
    fn endpoint_carries_transport_policy_and_identity() {
        let mut pending = profile(Some("https://api.openai.com/v1"), "whisper-1");
        pending.proxy = Some("http://127.0.0.1:8080".to_string());
        pending.no_proxy = Some(vec!["localhost".to_string()]);
        pending.identity = Some(llm_suite_types::llm::LlmIdentity {
            user_agent: Some("my-app/1.0".to_string()),
            app_name: Some("my app".to_string()),
            app_url: Some("https://example.com".to_string()),
        });
        pending.transport = Some(llm_suite_types::llm::LlmHttpTransport {
            connect_timeout_secs: Some(3),
            danger_accept_invalid_certs: Some(true),
        });
        let endpoint =
            media_endpoint_from_profile(&pending, MediaKind::Transcription).expect("endpoint");
        assert_eq!(
            endpoint.base_url,
            "https://api.openai.com/v1/audio/transcriptions"
        );
        assert_eq!(endpoint.timeout_secs, 120);
        assert_eq!(endpoint.proxy.as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(endpoint.no_proxy, vec!["localhost".to_string()]);
        assert_eq!(
            endpoint.headers.get("User-Agent").map(String::as_str),
            Some("my-app/1.0")
        );
        assert_eq!(endpoint.connect_timeout_secs, Some(3));
        assert_eq!(endpoint.danger_accept_invalid_certs, Some(true));
    }

    #[test]
    fn explicit_headers_win_over_identity_defaults() {
        let mut pending = profile(Some("https://api.openai.com/v1"), "tts-1");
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
        let endpoint = media_endpoint_from_profile(&pending, MediaKind::Speech).expect("endpoint");
        assert_eq!(
            endpoint.headers.get("User-Agent").map(String::as_str),
            Some("explicit/2.0")
        );
    }

    #[test]
    fn a_missing_base_url_fails_before_http() {
        let error = media_endpoint_from_profile(&profile(None, "tts-1"), MediaKind::Speech)
            .expect_err("must fail");
        assert!(error.to_string().contains("text-to-speech"), "{error}");
    }

    #[test]
    fn custom_formats_select_the_vendor_protocol() {
        let mut deepgram = profile(Some("https://api.deepgram.com"), "nova-2");
        deepgram.format = LlmFormat::Custom("deepgram".to_string());
        let endpoint =
            media_endpoint_from_profile(&deepgram, MediaKind::Transcription).expect("endpoint");
        assert!(endpoint.is_deepgram());
        let config = endpoint.into_transcription_config();
        assert_eq!(
            config.protocol,
            llm_suite_transcription::TranscriptionProtocol::Deepgram
        );
        assert_eq!(config.base_url, "https://api.deepgram.com/v1/listen");

        let mut eleven = profile(Some("https://api.elevenlabs.io"), "eleven_multilingual_v2");
        eleven.format = LlmFormat::Custom("ElevenLabs".to_string());
        let endpoint = media_endpoint_from_profile(&eleven, MediaKind::Speech).expect("endpoint");
        assert!(endpoint.is_elevenlabs(), "hints are case-insensitive");
        let config = endpoint.into_speech_config();
        assert_eq!(
            config.protocol,
            llm_suite_speech::SpeechProtocol::ElevenLabs
        );
        assert_eq!(config.api_key_header.as_deref(), Some("xi-api-key"));
        assert_eq!(
            config.base_url,
            "https://api.elevenlabs.io/v1/text-to-speech"
        );
    }

    #[test]
    fn azure_profiles_use_the_api_key_header() {
        let mut pending = profile(
            Some("https://r.openai.azure.com/openai/deployments/tts"),
            "tts-1",
        );
        pending.format = LlmFormat::Custom("azure".to_string());
        let endpoint = media_endpoint_from_profile(&pending, MediaKind::Speech).expect("endpoint");
        let config = endpoint.into_speech_config();
        assert_eq!(config.api_key_header.as_deref(), Some("api-key"));
    }

    #[test]
    fn provider_errors_keep_their_classification() {
        assert!(matches!(
            provider_error_to_llm(llm_suite_common::ProviderError::InvalidRequest(
                "x".to_string()
            )),
            LlmError::ConfigError(_)
        ));
        assert!(matches!(
            provider_error_to_llm(llm_suite_common::ProviderError::Decode("x".to_string())),
            LlmError::InvalidResponse(_)
        ));
        assert!(matches!(
            provider_error_to_llm(llm_suite_common::ProviderError::Timeout),
            LlmError::Timeout(_)
        ));
        assert!(matches!(
            provider_error_to_llm(llm_suite_common::ProviderError::CircuitOpen),
            LlmError::CircuitOpen
        ));
    }
}
