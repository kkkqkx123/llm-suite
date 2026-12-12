//! Provider-agnostic building blocks shared by every codec: text-mode tool
//! negotiation, parameter merging and HTTP plumbing.

pub(crate) mod http;
pub(crate) mod params;
pub(crate) mod text_mode;

#[cfg(test)]
pub(crate) mod test_support;

pub use http::{apply_auth_and_headers, endpoint_url};
pub(crate) use http::{apply_custom_body, build_post_json_request};
pub(crate) use params::{merge_and_apply_params, resolve_generation};
pub(crate) use text_mode::{
    convert_history_for_text_mode, history_with_system_text, is_text_mode, parse_text_tool_calls,
    system_content, text_mode_system_content,
};

use llm_suite_types::llm::LlmRequest;

/// Apply the typed OpenAI prompt-cache hints to a request body.
///
/// `prompt_cache_key` stabilizes the cache routing bucket for a conversation
/// or session; `prompt_cache_retention` opts into the extended retention.
/// Both are skipped when the request-level shorthand disables caching.
/// `parameters` remains a passthrough escape hatch and is applied first, so
/// the typed fields win over a profile/request parameter of the same name.
pub(crate) fn apply_openai_prompt_cache(body: &mut serde_json::Value, request: &LlmRequest) {
    let Some(caching) = request.prompt_caching.as_ref() else {
        return;
    };
    if !caching.enabled {
        return;
    }
    if let Some(key) = caching.key.as_deref().filter(|key| !key.trim().is_empty()) {
        body["prompt_cache_key"] = serde_json::json!(key);
    }
    if let Some(retention) = caching.retention {
        body["prompt_cache_retention"] = serde_json::json!(retention.as_str());
    }
}
