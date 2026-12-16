//! Profile-side catalog helpers (no network).
//!
//! The network half of discovery (`ModelCatalog`, endpoint joining,
//! extraction, credential filtering) lives in `llm-suite-discovery`.
//! What stays here is pure and dependency-free: bridging a caller-supplied
//! model catalog slice into profile defaults. The caller builds the slice
//! from its own pricing table or discovery results, so this crate never
//! carries concrete provider or model data.

use llm_suite_types::llm::generation::{resolve_supported_thinking_levels, ThinkingLevel};
use llm_suite_types::llm::{LlmProfile, ModelMetadata};

/// Fill profile gaps from a model catalog slice.
///
/// Fills `context_window_size` and `max_output_tokens` only when the profile
/// leaves them empty and an entry matches `profile.model` exactly (optionally
/// scoped by `profile.provider_id`). Never overwrites explicit config.
/// `format` is never auto-filled here: silently switching the wire format
/// would change codec, auth headers and endpoint semantics, so a mismatch
/// is reported by the caller instead.
///
/// Thinking support is the exception to fill-only-if-missing: the effective
/// list is always recomputed from the matched entry. A profile carrying a
/// deployer declaration (`generation.thinking.levels`) keeps that
/// declaration as the constraint; the stored result is the intersection
/// with what the codec can emit, so stored JSON can never masquerade as
/// computed support.
///
/// The provider scoping assumes both sides share one namespace. Entries
/// derived from the LiteLLM table carry upstream namespaces (`openai`,
/// `azure`, ...) while profiles carry local ids (`builtin-openai`, ...),
/// so LiteLLM callers must first select the provider-specific entry (such
/// as through the catalog metadata lookup) and then fill from it directly
/// instead of routing a single pre-selected entry through this matcher.
pub fn apply_catalog_metadata(mut profile: LlmProfile, catalog: &[ModelMetadata]) -> LlmProfile {
    let entry = catalog_entry_for_profile(&profile, catalog);
    if let Some(entry) = entry {
        if profile.context_window_size.is_none() {
            if let Some(window) = entry.context_window {
                profile.context_window_size = Some(window);
            }
        }
        if profile.max_output_tokens.is_none() {
            if let Some(max_output) = entry.max_output_tokens {
                profile.max_output_tokens = Some(max_output);
            }
        }
    }
    // Effective thinking support: a matched entry that declares no
    // reasoning restricts support to thinking-off; an unmatched entry or
    // a reasoning entry without a level list leaves the constraint open
    // (the deployer declaration, when present, still applies).
    let catalog_levels: Option<Vec<ThinkingLevel>> = entry.and_then(|entry| {
        if entry.thinking_levels.is_empty() && !entry.reasoning {
            Some(vec![ThinkingLevel::None])
        } else if entry.thinking_levels.is_empty() {
            None
        } else {
            Some(entry.thinking_levels.clone())
        }
    });
    let thinking = profile
        .generation
        .as_ref()
        .and_then(|gen| gen.thinking.as_ref());
    profile.supported_thinking_levels =
        resolve_supported_thinking_levels(&profile.format, thinking, catalog_levels.as_deref());
    profile
}

/// Look up the catalog entry a profile resolves to, if any.
pub fn catalog_entry_for_profile<'a>(
    profile: &LlmProfile,
    catalog: &'a [ModelMetadata],
) -> Option<&'a ModelMetadata> {
    catalog.iter().find(|m| {
        m.id == profile.model
            && profile
                .provider_id
                .as_ref()
                .map(|id| id == &m.provider_id)
                .unwrap_or(true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::{InputModality, LlmFormat, ModelType};

    fn test_profile(model: &str, provider_id: Option<&str>) -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "p".to_string(),
            name: "p".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: provider_id.map(str::to_string),
            model: model.to_string(),
            supported_thinking_levels: Vec::new(),
            api_key: None,
            base_url: None,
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

    fn test_entry(id: &str, provider_id: &str, window: Option<u32>) -> ModelMetadata {
        ModelMetadata {
            id: id.to_string(),
            provider_id: provider_id.to_string(),
            model_type: ModelType::Chat,
            format: None,
            context_window: window,
            max_output_tokens: None,
            input_modalities: vec![InputModality::Text],
            reasoning: false,
            thinking_levels: Vec::new(),
            cost: None,
        }
    }

    #[test]
    fn fill_only_fills_missing_window() {
        let catalog = vec![test_entry("m1", "p1", Some(128_000))];
        let filled = apply_catalog_metadata(test_profile("m1", Some("p1")), &catalog);
        assert_eq!(filled.context_window_size, Some(128_000));

        let mut explicit = filled.clone();
        explicit.context_window_size = Some(8_000);
        let kept = apply_catalog_metadata(explicit, &catalog);
        assert_eq!(kept.context_window_size, Some(8_000));

        let untouched = apply_catalog_metadata(test_profile("missing", Some("p1")), &catalog);
        assert_eq!(untouched.context_window_size, None);
    }

    #[test]
    fn fill_computes_effective_thinking_support() {
        use llm_suite_types::llm::generation::ThinkingLevel;
        // Catalog restriction flows into the profile effective list.
        let mut entry = test_entry("m1", "p1", Some(128_000));
        entry.reasoning = true;
        entry.thinking_levels = vec![ThinkingLevel::Low, ThinkingLevel::High];
        let filled = apply_catalog_metadata(test_profile("m1", Some("p1")), &[entry]);
        assert_eq!(
            filled.supported_thinking_levels,
            vec![ThinkingLevel::Low, ThinkingLevel::High]
        );
        // A matched non-reasoning entry restricts support to thinking-off.
        let plain = test_entry("m1", "p1", Some(128_000));
        let filled = apply_catalog_metadata(test_profile("m1", Some("p1")), &[plain]);
        assert_eq!(filled.supported_thinking_levels, vec![ThinkingLevel::None]);
        // No matched entry: the stored list reflects the wire capability
        // only (here the full canonical set for the default test format).
        let unmatched = apply_catalog_metadata(test_profile("missing", Some("p1")), &[]);
        assert!(!unmatched.supported_thinking_levels.is_empty());
    }

    #[test]
    fn fill_fills_max_output_tokens_without_overwriting_explicit() {
        let mut entry = test_entry("m1", "p1", Some(128_000));
        entry.max_output_tokens = Some(8_192);
        let catalog = vec![entry];
        let filled = apply_catalog_metadata(test_profile("m1", Some("p1")), &catalog);
        assert_eq!(filled.context_window_size, Some(128_000));
        assert_eq!(filled.max_output_tokens, Some(8_192));

        let mut explicit = filled.clone();
        explicit.max_output_tokens = Some(4_096);
        let kept = apply_catalog_metadata(explicit, &catalog);
        assert_eq!(kept.max_output_tokens, Some(4_096));
        assert_eq!(kept.context_window_size, Some(128_000));
    }

    #[test]
    fn provider_scoping_disambiguates_shared_model_names() {
        let catalog = vec![
            test_entry("shared", "a", Some(10)),
            test_entry("shared", "b", Some(20)),
        ];
        let filled = apply_catalog_metadata(test_profile("shared", Some("b")), &catalog);
        assert_eq!(filled.context_window_size, Some(20));
        // Without a provider scope the first matching entry wins.
        let unscoped = apply_catalog_metadata(test_profile("shared", None), &catalog);
        assert_eq!(unscoped.context_window_size, Some(10));
    }
}
