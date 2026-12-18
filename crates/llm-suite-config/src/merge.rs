use llm_suite_types::llm::{LlmProfile, LlmRequest};

use llm_suite_codec::error::{LlmError, LlmResult};

/// Single-point merge of profile defaults with request overrides:
/// - `tool_call_protocol`: request wins, otherwise the profile default
/// - `locked_tool_call_protocol`: always wins when present; a conflicting
///   attempted protocol is a hard error, never converted or ignored
/// - `request_limits`: request wins wholesale, otherwise the profile value
///
/// Typed generation merges downstream in `generation::resolve_generation`
/// (invoked by codecs); this layer carries no sampling parameters.
pub fn merge_request(request: &LlmRequest, profile: &LlmProfile) -> LlmResult<LlmRequest> {
    let mut effective = request.clone();

    if effective.tool_call_protocol.is_none() {
        effective.tool_call_protocol = profile
            .tool_call_protocol
            .as_ref()
            .map(|config| config.format.clone());
    }

    if let Some(locked) = effective.locked_tool_call_protocol.clone() {
        if let Some(attempted) = effective.tool_call_protocol {
            if attempted != locked.format {
                return Err(LlmError::ConfigError(format!(
                    "Tool call protocol conflict: locked \"{}\" but profile \"{}\" attempted \"{}\"",
                    locked.format, profile.id, attempted
                )));
            }
        }
        effective.tool_call_protocol = Some(locked.format);
    }

    if effective.request_limits.is_none() {
        effective.request_limits.clone_from(&profile.request_limits);
    }

    // WebSocket lane default: a request that pins no `conversation.stream_id`
    // inherits the profile's default lane. Everything else in `conversation`
    // (`previous_response_id`, `store`, `generate`) is strictly per-turn
    // state and is never inherited — inheriting a parent response id across
    // turns would silently chain unrelated conversations together.
    if let Some(default_lane) = profile.ws.as_ref().and_then(|ws| ws.stream_id.clone()) {
        let conversation = effective.conversation.get_or_insert_with(Default::default);
        if conversation.stream_id.is_none() {
            conversation.stream_id = Some(default_lane);
        }
    }

    Ok(effective)
}
