// Gateway orchestration: mandatory profile resolution, request merging,
// client caching, mock routing and metrics hooks.
pub mod gateway;

pub use gateway::LlmGateway;
pub use gateway::RequestProbe;

// Media capabilities build a provider per call instead of a cached codec
// client. The endpoints below are the pieces a host needs when it wants to
// hold the provider itself (for example to reuse one HTTP client across many
// short calls), which is the same construction path embedding and rerank use.
pub use gateway::images::{images_context_for_profile, join_images_url};
pub use gateway::media::{
    join_media_url, media_endpoint_from_profile, provider_error_to_llm, MediaEndpoint, MediaKind,
};
pub use gateway::speech::{speech_config_for_profile, speech_provider_for_profile};
pub use gateway::transcription::{
    transcription_config_for_profile, transcription_provider_for_profile,
};
