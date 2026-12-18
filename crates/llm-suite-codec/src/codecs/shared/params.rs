//! Typed generation resolution shared by the codecs.

use llm_suite_types::llm::{LlmProfile, LlmRequest};

/// Resolve the typed generation params for a request, merging the profile
/// defaults with request overrides.
pub fn resolve_generation(
    request: &LlmRequest,
    profile: &LlmProfile,
) -> crate::error::LlmResult<llm_suite_types::llm::generation::LlmGenerationParams> {
    crate::generation::resolve_generation(profile, request)
}

