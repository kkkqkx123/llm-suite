//! Prompt-caching breakpoints on the Anthropic request body.

use llm_suite_types::llm::{LlmPromptCaching, ProviderCompat};

/// Apply prompt-caching breakpoints (official `CacheControlEphemeralParam`
/// shape: `{"type": "ephemeral", "ttl": "5m" | "1h"}`) on the last tool
/// declaration, the system block and the last message. The API allows four
/// breakpoints; the last-message breakpoint already covers the whole prefix,
/// so a separate first-message breakpoint would only duplicate it.
///
/// Endpoints that reject the long retention (`supports_long_cache_retention
/// == Some(false)`) get the provider-default retention instead of `1h`:
/// the `ttl` marker is omitted, which the API reads as its default. When
/// `supports_cache_control_on_tools == Some(false)`, tool declarations stay
/// uncached and the system/message breakpoints remain. Any other ttl value,
/// and any other compat, passes through untouched.
pub fn apply_prompt_caching_with_compat(
    body: &mut serde_json::Value,
    caching: &LlmPromptCaching,
    compat: Option<&ProviderCompat>,
) {
    let long_retention_rejected =
        compat.and_then(|c| c.supports_long_cache_retention) == Some(false);
    let effective_ttl = match (&caching.ttl, long_retention_rejected) {
        (Some(ttl), true) if ttl == "1h" => {
            tracing::debug!("endpoint rejects long cache retention; using default retention");
            None
        }
        (ttl, _) => ttl.clone(),
    };
    let effective = LlmPromptCaching { ttl: effective_ttl };
    apply_with_ttl(body, &effective, compat);
}

fn apply_with_ttl(
    body: &mut serde_json::Value,
    caching: &LlmPromptCaching,
    compat: Option<&ProviderCompat>,
) {
    let mut control = serde_json::json!({"type": "ephemeral"});
    if let Some(ttl) = &caching.ttl {
        control["ttl"] = serde_json::json!(ttl);
    }

    // Last tool declaration. Endpoints that reject breakpoints on tools
    // still get the system and last-message breakpoints.
    let tools_cacheable = compat.and_then(|c| c.supports_cache_control_on_tools) != Some(false);
    if tools_cacheable {
        if let Some(tools) = body.get_mut("tools").and_then(|v| v.as_array_mut()) {
            if let Some(last) = tools.last_mut() {
                last["cache_control"] = control.clone();
            }
        }
    }

    // System block: sent as a plain string elsewhere; the block-array form
    // is required to carry `cache_control`. A custom body may already have
    // converted it to blocks, in which case the last non-thinking block is
    // marked instead of replacing the array.
    if let Some(system) = body.get_mut("system") {
        if let Some(text) = system.as_str() {
            *system = serde_json::json!([{
                "type": "text",
                "text": text,
                "cache_control": control.clone(),
            }]);
        } else if let Some(blocks) = system.as_array_mut() {
            if let Some(block) = blocks
                .iter_mut()
                .rev()
                .find(|block| !is_thinking_block(block))
            {
                block["cache_control"] = control.clone();
            }
        }
    }

    // Last message: the current turn, whose prefix already covers every
    // earlier message. The thinking blocks carry no `cache_control`; the
    // breakpoint goes on the last block that accepts one.
    let Some(blocks) = body
        .get_mut("messages")
        .and_then(|v| v.as_array_mut())
        .and_then(|messages| messages.last_mut())
        .and_then(|message| message.get_mut("content"))
        .and_then(|v| v.as_array_mut())
    else {
        return;
    };
    if let Some(block) = blocks
        .iter_mut()
        .rev()
        .find(|block| !is_thinking_block(block))
    {
        block["cache_control"] = control.clone();
    }
}

/// Whether a block is a thinking block; those carry no cache control.
fn is_thinking_block(block: &serde_json::Value) -> bool {
    matches!(
        block.get("type").and_then(|v| v.as_str()),
        Some("thinking") | Some("redacted_thinking")
    )
}
