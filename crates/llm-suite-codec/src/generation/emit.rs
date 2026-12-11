use super::validate::ANTHROPIC_DEFAULT_MAX_TOKENS;
use crate::error::{LlmError, LlmResult};
use llm_suite_types::llm::generation::{
    LlmGenerationParams, LlmServiceTier, LlmThinkingConfig, LlmToolChoice, ResponseFormatKind,
    ThinkingLevel, ToolChoiceMode,
};
use llm_suite_types::llm::ProviderCompat;

/// Resolve the wire value for a thinking level.
///
/// An explicit `value_map` entry wins: a mapped JSON value replaces the
/// codec builtin for that level, an explicit null marks the level
/// unsupported and yields no field so the endpoint falls back to its model
/// default. Without a map entry the codec builtin applies.
pub fn mapped_thinking_value(
    thinking: &LlmThinkingConfig,
    level: ThinkingLevel,
    builtin: &str,
) -> Option<serde_json::Value> {
    match thinking
        .value_map
        .as_ref()
        .and_then(|map| map.get(level.as_str()))
    {
        Some(Some(value)) => Some(value.clone()),
        Some(None) => None,
        None => Some(serde_json::json!(builtin)),
    }
}

/// Deep-merge the sampling override for the effective thinking level.
///
/// Runs inside the generation mapping so profile and request parameters
/// applied afterwards still win. A non-object override is ignored with a
/// warning because the offending value travels the request path, where
/// registration-time validation never runs.
pub fn apply_sampling_by_level(body: &mut serde_json::Value, thinking: &LlmThinkingConfig) {
    let Some(level) = thinking.level else {
        return;
    };
    let Some(overrides) = thinking
        .sampling_by_level
        .as_ref()
        .and_then(|map| map.get(level.as_str()))
    else {
        return;
    };
    let Some(fields) = overrides.as_object() else {
        tracing::warn!(
            level = level.as_str(),
            "sampling override for thinking level is not an object and was ignored"
        );
        return;
    };
    if fields.is_empty() {
        return;
    }
    *body = crate::codecs::helpers::deep_merge(body, overrides);
}

/// Downgrade `strict: true` structured-output markers when the endpoint
/// cannot honor them.
///
/// Some OpenAI-compatible gateways reject `strict: true`; with
/// `supports_strict_mode == Some(false)` the request still carries the
/// schema, only the strict marker is relaxed to `false`. Any other compat
/// (including absent) leaves the body untouched.
pub fn apply_compat_strict(body: &mut serde_json::Value, compat: Option<&ProviderCompat>) {
    if compat.and_then(|c| c.supports_strict_mode) != Some(false) {
        return;
    }
    // Chat Completions nests the marker under `response_format.json_schema`.
    if let Some(marker) = body
        .get_mut("response_format")
        .and_then(|v| v.get_mut("json_schema"))
        .and_then(|v| v.get_mut("strict"))
    {
        if marker == &serde_json::json!(true) {
            *marker = serde_json::json!(false);
        }
    }
    // The Responses API keeps it flat under `text.format`.
    if let Some(marker) = body
        .get_mut("text")
        .and_then(|v| v.get_mut("format"))
        .and_then(|v| v.get_mut("strict"))
    {
        if marker == &serde_json::json!(true) {
            *marker = serde_json::json!(false);
        }
    }
}

/// Chat Completions names a function through a nested `function` object.
fn emit_tool_choice_openai_chat(choice: &LlmToolChoice) -> serde_json::Value {
    if let Some(ref name) = choice.tool_name {
        return serde_json::json!({
            "type": "function",
            "function": {"name": name}
        });
    }
    match choice.mode {
        Some(ToolChoiceMode::Auto) => serde_json::json!("auto"),
        Some(ToolChoiceMode::Any) | Some(ToolChoiceMode::Required) => serde_json::json!("required"),
        Some(ToolChoiceMode::None) => serde_json::json!("none"),
        None => serde_json::json!("auto"),
    }
}

/// Responses names a function through a flat `name` field next to `type`.
fn emit_tool_choice_openai_responses(choice: &LlmToolChoice) -> serde_json::Value {
    if let Some(ref name) = choice.tool_name {
        return serde_json::json!({
            "type": "function",
            "name": name
        });
    }
    match choice.mode {
        Some(ToolChoiceMode::Auto) => serde_json::json!("auto"),
        Some(ToolChoiceMode::Any) | Some(ToolChoiceMode::Required) => serde_json::json!("required"),
        Some(ToolChoiceMode::None) => serde_json::json!("none"),
        None => serde_json::json!("auto"),
    }
}

/// Anthropic accepts `auto`, `any`, `tool` (named) and `none`. The `none`
/// variant carries no parallel-tool flag.
fn emit_tool_choice_anthropic(
    choice: &LlmToolChoice,
    parallel_tool_calls: Option<bool>,
) -> serde_json::Value {
    let disable_parallel = parallel_tool_calls.is_some_and(|v| !v);
    if let Some(ref name) = choice.tool_name {
        let mut obj = serde_json::json!({"type": "tool", "name": name});
        if disable_parallel {
            obj["disable_parallel_tool_use"] = serde_json::json!(true);
        }
        return obj;
    }
    let kind = match choice.mode {
        Some(ToolChoiceMode::Any) | Some(ToolChoiceMode::Required) => "any",
        Some(ToolChoiceMode::None) => "none",
        _ => "auto",
    };
    let mut obj = serde_json::json!({"type": kind});
    if kind != "none" && disable_parallel {
        obj["disable_parallel_tool_use"] = serde_json::json!(true);
    }
    obj
}

/// Service tiers the OpenAI Chat Completions API accepts. A tier outside the
/// set is a configuration mistake and fails fast instead of being sent to the
/// API.
fn openai_chat_service_tier(tier: LlmServiceTier) -> LlmResult<&'static str> {
    match tier {
        LlmServiceTier::Auto => Ok("auto"),
        LlmServiceTier::Default => Ok("default"),
        LlmServiceTier::Flex => Ok("flex"),
        LlmServiceTier::Scale => Ok("scale"),
        LlmServiceTier::Priority => Ok("priority"),
        LlmServiceTier::Fast => Ok("fast"),
        LlmServiceTier::Ultrafast => Err(LlmError::ConfigError(
            "service tier `ultrafast` is a Responses API tier; Chat Completions accepts auto, default, flex, scale, priority and fast"
                .to_string(),
        )),
        LlmServiceTier::StandardOnly => Err(LlmError::ConfigError(
            "service tier `standard_only` is an Anthropic tier; Chat Completions accepts auto, default, flex, scale, priority and fast"
                .to_string(),
        )),
    }
}

/// Service tiers the OpenAI Responses API accepts. It extends the Chat
/// Completions set with `ultrafast`.
fn openai_responses_service_tier(tier: LlmServiceTier) -> LlmResult<&'static str> {
    match tier {
        LlmServiceTier::Auto => Ok("auto"),
        LlmServiceTier::Default => Ok("default"),
        LlmServiceTier::Flex => Ok("flex"),
        LlmServiceTier::Scale => Ok("scale"),
        LlmServiceTier::Priority => Ok("priority"),
        LlmServiceTier::Fast => Ok("fast"),
        LlmServiceTier::Ultrafast => Ok("ultrafast"),
        LlmServiceTier::StandardOnly => Err(LlmError::ConfigError(
            "service tier `standard_only` is an Anthropic tier; the Responses API accepts auto, default, flex, scale, priority, fast and ultrafast"
                .to_string(),
        )),
    }
}

/// Service tiers the Anthropic Messages API accepts.
fn anthropic_service_tier(tier: LlmServiceTier) -> LlmResult<&'static str> {
    match tier {
        LlmServiceTier::Auto => Ok("auto"),
        LlmServiceTier::StandardOnly => Ok("standard_only"),
        other => Err(LlmError::ConfigError(format!(
            "service tier `{}` is not supported by Anthropic; use auto or standard_only",
            other.as_str()
        ))),
    }
}

/// Emit the OpenAI Chat generation parameters.
///
/// The `max_tokens` value is emitted as `max_tokens` or
/// `max_completion_tokens` according to the explicit `max_token_field`
/// configuration (defaulting to `max_completion_tokens`, the field the
/// official API recommends). The model name is never inspected: which field
/// a backend accepts is a deployment decision that belongs to profile
/// configuration.
pub fn apply_openai_chat(body: &mut serde_json::Value, gen: &LlmGenerationParams) -> LlmResult<()> {
    if let Some(max_tokens) = gen.max_tokens {
        let key = gen.max_token_field.unwrap_or_default().as_str();
        body[key] = serde_json::json!(max_tokens);
    }
    if let Some(temperature) = gen.temperature {
        body["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = gen.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(ref stop) = gen.stop {
        body["stop"] = serde_json::json!(stop);
    }
    if let Some(seed) = gen.seed {
        body["seed"] = serde_json::json!(seed);
    }
    if let Some(penalty) = gen.frequency_penalty {
        body["frequency_penalty"] = serde_json::json!(penalty);
    }
    if let Some(penalty) = gen.presence_penalty {
        body["presence_penalty"] = serde_json::json!(penalty);
    }
    if let Some(ref tier) = gen.service_tier {
        body["service_tier"] = serde_json::json!(openai_chat_service_tier(*tier)?);
    }
    if let Some(store) = gen.store {
        body["store"] = serde_json::json!(store);
    }
    if let Some(ref user_id) = gen.user_id {
        // `user` is superseded by `safety_identifier`.
        body["safety_identifier"] = serde_json::json!(user_id);
    }
    if let Some(ref thinking) = gen.thinking {
        if let Some(level) = thinking.level {
            if let Some(value) = mapped_thinking_value(thinking, level, level.as_str()) {
                body["reasoning_effort"] = value;
            }
        }
        apply_sampling_by_level(body, thinking);
    }
    if let Some(verbosity) = gen.verbosity {
        body["verbosity"] = serde_json::json!(verbosity.as_str());
    }
    if let Some(ref choice) = gen.tool_choice {
        body["tool_choice"] = emit_tool_choice_openai_chat(choice);
    }
    if let Some(parallel) = gen.parallel_tool_calls {
        body["parallel_tool_calls"] = serde_json::json!(parallel);
    }
    if let Some(ref format) = gen.response_format {
        match format.kind {
            Some(ResponseFormatKind::Text) => {
                body["response_format"] = serde_json::json!({"type": "text"});
            }
            Some(ResponseFormatKind::JsonObject) => {
                body["response_format"] = serde_json::json!({"type": "json_object"});
            }
            Some(ResponseFormatKind::JsonSchema) | None => {
                // The official shape nests the definition under
                // `json_schema`; `name` and `schema` are both required
                // there, a bare `name` next to the type is not read.
                body["response_format"] = serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": format.name.clone().unwrap_or_else(|| "response".to_string()),
                        "schema": format.schema.clone().unwrap_or_else(|| serde_json::json!({"type": "object"})),
                        "strict": format.strict.unwrap_or(false),
                    }
                });
            }
        }
    }
    if gen.top_k.is_some() {
        tracing::warn!("top_k is not supported by the OpenAI Chat API and was ignored");
    }
    apply_openai_audio(body, gen, "the OpenAI Chat API");
    Ok(())
}

/// Emit the audio-output parameters the OpenAI contracts share.
///
/// `modalities` says what the answer should contain, `audio.voice` picks the
/// voice. An audio answer always carries text too (the API rejects
/// `["audio"]` on its own), so a request that names audio without text is
/// widened here instead of being sent in a shape the provider refuses.
fn apply_openai_audio(body: &mut serde_json::Value, gen: &LlmGenerationParams, contract: &str) {
    if let Some(ref modalities) = gen.response_modalities {
        let mut names: Vec<&'static str> = modalities
            .iter()
            .map(|modality| modality.openai_name())
            .collect();
        if gen.wants_audio() && !names.contains(&"text") {
            tracing::warn!(
                "{contract}: an audio answer always carries text; `text` was added to the modalities"
            );
            names.insert(0, "text");
        }
        body["modalities"] = serde_json::json!(names);
    }
    if !gen.wants_audio() {
        if gen.speech_config.is_some() {
            tracing::warn!(
                "{contract}: speech settings are ignored unless the audio modality is requested"
            );
        }
        return;
    }
    if let Some(ref speech) = gen.speech_config {
        let mut audio = serde_json::Map::new();
        if let Some(ref voice) = speech.voice {
            audio.insert("voice".to_string(), serde_json::json!(voice));
        }
        if speech.language.is_some() {
            // Only Gemini has a `languageCode` for generated speech; the
            // OpenAI contracts infer it from the prompt.
            tracing::warn!(
                "{contract}: there is no language field for generated speech; it was ignored"
            );
        }
        if !audio.is_empty() {
            body["audio"] = serde_json::Value::Object(audio);
        }
    }
}

pub fn apply_openai_responses(
    body: &mut serde_json::Value,
    gen: &LlmGenerationParams,
) -> LlmResult<()> {
    if let Some(max_tokens) = gen.max_tokens {
        body["max_output_tokens"] = serde_json::json!(max_tokens);
    }
    if let Some(temperature) = gen.temperature {
        body["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = gen.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(ref tier) = gen.service_tier {
        body["service_tier"] = serde_json::json!(openai_responses_service_tier(*tier)?);
    }
    if gen.seed.is_some() {
        // The Responses API has no `seed` parameter (only Chat Completions
        // does); an unknown request field is rejected by the API.
        tracing::warn!("seed is not supported by the OpenAI Responses API and was ignored");
    }
    if let Some(store) = gen.store {
        body["store"] = serde_json::json!(store);
    }
    if let Some(ref user_id) = gen.user_id {
        body["safety_identifier"] = serde_json::json!(user_id);
    }
    if let Some(ref thinking) = gen.thinking {
        if thinking.level.is_some() || thinking.summary.is_some() {
            let mut reasoning = serde_json::Map::new();
            if let Some(level) = thinking.level {
                if let Some(value) = mapped_thinking_value(thinking, level, level.as_str()) {
                    reasoning.insert("effort".to_string(), value);
                }
            }
            if let Some(summary) = thinking.summary {
                reasoning.insert("summary".to_string(), serde_json::json!(summary.as_str()));
            }
            // A level mapped to null carries no effort: an empty reasoning
            // object would be rejected, so only a non-empty one is sent.
            if !reasoning.is_empty() {
                body["reasoning"] = serde_json::Value::Object(reasoning);
            }
        }
        apply_sampling_by_level(body, thinking);
    }
    let mut text = body
        .get("text")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut has_text = false;
    if let Some(verbosity) = gen.verbosity {
        text.insert(
            "verbosity".to_string(),
            serde_json::json!(verbosity.as_str()),
        );
        has_text = true;
    }
    if let Some(ref format) = gen.response_format {
        match format.kind {
            Some(ResponseFormatKind::Text) => {
                text.insert("format".to_string(), serde_json::json!({"type": "text"}));
                has_text = true;
            }
            Some(ResponseFormatKind::JsonObject) => {
                text.insert(
                    "format".to_string(),
                    serde_json::json!({"type": "json_object"}),
                );
                has_text = true;
            }
            Some(ResponseFormatKind::JsonSchema) | None => {
                if let Some(ref schema) = format.schema {
                    text.insert(
                        "format".to_string(),
                        serde_json::json!({
                            "type": "json_schema",
                            "name": format.name.clone().unwrap_or_else(|| "response".to_string()),
                            "schema": schema,
                            "strict": format.strict.unwrap_or(false),
                        }),
                    );
                    has_text = true;
                }
            }
        }
    }
    if has_text {
        body["text"] = serde_json::Value::Object(text);
    }
    if let Some(ref choice) = gen.tool_choice {
        body["tool_choice"] = emit_tool_choice_openai_responses(choice);
    }
    if let Some(parallel) = gen.parallel_tool_calls {
        body["parallel_tool_calls"] = serde_json::json!(parallel);
    }
    if gen.stop.is_some() {
        tracing::warn!(
            "stop sequences are not supported by the OpenAI Responses API mapping and were ignored"
        );
    }
    if gen.top_k.is_some() {
        tracing::warn!("top_k is not supported by the OpenAI Responses API and was ignored");
    }
    if gen.frequency_penalty.is_some() || gen.presence_penalty.is_some() {
        tracing::warn!("frequency/presence penalties are not supported by the OpenAI Responses API mapping and were ignored");
    }
    apply_openai_audio(body, gen, "the OpenAI Responses API");
    Ok(())
}

pub fn apply_anthropic(body: &mut serde_json::Value, gen: &LlmGenerationParams) -> LlmResult<()> {
    let max_tokens = gen.max_tokens.unwrap_or(ANTHROPIC_DEFAULT_MAX_TOKENS);
    body["max_tokens"] = serde_json::json!(max_tokens);
    if let Some(ref stop) = gen.stop {
        body["stop_sequences"] = serde_json::json!(stop);
    }
    // The official SDK no longer types the sampling parameters, but the API
    // still accepts them for the models that use them; the SDK sends them
    // through the request body. They are therefore sent here as well
    // instead of being dropped.
    if let Some(temperature) = gen.temperature {
        body["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = gen.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(top_k) = gen.top_k {
        body["top_k"] = serde_json::json!(top_k);
    }
    if let Some(ref tier) = gen.service_tier {
        body["service_tier"] = serde_json::json!(anthropic_service_tier(*tier)?);
    }
    if let Some(ref user_id) = gen.user_id {
        body["metadata"] = serde_json::json!({"user_id": user_id});
    }
    if let Some(ref thinking) = gen.thinking {
        apply_anthropic_thinking(body, thinking, max_tokens)?;
        apply_sampling_by_level(body, thinking);
    }
    let mut output_config = body
        .get("output_config")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut has_output_config = !output_config.is_empty();
    if let Some(ref thinking) = gen.thinking {
        if thinking.adaptive.unwrap_or(false)
            || (thinking.level.is_some() && thinking.budget_tokens.is_none())
        {
            if let Some(level) = thinking.level {
                let builtin = match level {
                    ThinkingLevel::None => None,
                    ThinkingLevel::Minimal => {
                        tracing::warn!("Anthropic effort has no minimal level; mapped to low");
                        Some("low")
                    }
                    ThinkingLevel::Low => Some("low"),
                    ThinkingLevel::Medium => Some("medium"),
                    ThinkingLevel::High => Some("high"),
                    ThinkingLevel::Xhigh => Some("xhigh"),
                    ThinkingLevel::Max => Some("max"),
                };
                if let Some(effort) =
                    builtin.and_then(|name| mapped_thinking_value(thinking, level, name))
                {
                    output_config.insert("effort".to_string(), effort);
                    has_output_config = true;
                }
            }
        }
    }
    if let Some(ref format) = gen.response_format {
        if let Some(ref schema) = format.schema {
            output_config.insert(
                "format".to_string(),
                serde_json::json!({"type": "json_schema", "schema": schema}),
            );
            has_output_config = true;
        } else if format.kind == Some(ResponseFormatKind::JsonObject) {
            output_config.insert(
                "format".to_string(),
                serde_json::json!({"type": "json_schema", "schema": {"type": "object"}}),
            );
            has_output_config = true;
        }
    }
    if has_output_config {
        body["output_config"] = serde_json::Value::Object(output_config);
    }
    if let Some(ref choice) = gen.tool_choice {
        body["tool_choice"] = emit_tool_choice_anthropic(choice, gen.parallel_tool_calls);
    } else if gen.parallel_tool_calls.is_some_and(|v| !v) {
        body["tool_choice"] =
            serde_json::json!({"type": "auto", "disable_parallel_tool_use": true});
    }
    if gen.verbosity.is_some() {
        tracing::warn!("verbosity is not supported by Anthropic and was ignored");
    }
    if gen.seed.is_some() {
        tracing::warn!("seed is not supported by Anthropic and was ignored");
    }
    if gen.frequency_penalty.is_some() || gen.presence_penalty.is_some() {
        tracing::warn!(
            "frequency/presence penalties are not supported by Anthropic and were ignored"
        );
    }
    if gen.store.is_some() {
        tracing::warn!("store is not supported by Anthropic and was ignored");
    }
    if gen.wants_audio() || gen.speech_config.is_some() {
        // Anthropic Messages produces text, thinking and tool calls only:
        // there is no voice field anywhere in the request shape.
        tracing::warn!(
            "Anthropic cannot generate audio; the audio modality and speech settings were ignored"
        );
    }
    Ok(())
}

fn apply_anthropic_thinking(
    body: &mut serde_json::Value,
    thinking: &LlmThinkingConfig,
    max_tokens: u32,
) -> LlmResult<()> {
    // Thinking is switched off explicitly: the official API has a `disabled`
    // variant, and omitting the field leaves the model default in place.
    if thinking.level == Some(ThinkingLevel::None)
        && thinking.budget_tokens.is_none()
        && !thinking.adaptive.unwrap_or(false)
    {
        body["thinking"] = serde_json::json!({"type": "disabled"});
        return Ok(());
    }
    if let Some(budget) = thinking.budget_tokens {
        if budget < 1024 {
            return Err(LlmError::ConfigError(
                "Anthropic thinking budget_tokens must be at least 1024".to_string(),
            ));
        }
        if budget >= max_tokens {
            return Err(LlmError::ConfigError(format!(
                "Anthropic thinking budget_tokens ({budget}) must be less than max_tokens ({max_tokens})"
            )));
        }
        let mut obj = serde_json::json!({"type": "enabled", "budget_tokens": budget});
        if let Some(display) = thinking.display {
            obj["display"] = serde_json::json!(display.as_str());
        }
        body["thinking"] = obj;
        return Ok(());
    }
    if thinking.adaptive.unwrap_or(false) || thinking.level.is_some() {
        let mut obj = serde_json::json!({"type": "adaptive"});
        if let Some(display) = thinking.display {
            obj["display"] = serde_json::json!(display.as_str());
        }
        body["thinking"] = obj;
        return Ok(());
    }
    if thinking.display.is_some() || thinking.include_thoughts.is_some() {
        tracing::warn!(
            "Anthropic thinking display/include options need a level or budget to take effect"
        );
    }
    Ok(())
}

/// Gemini's `Schema.type` is an uppercase enum; the internal JSON-Schema
/// model carries lowercase type names. Map the known type names and leave
/// every other value untouched.
fn gemini_schema_type(value: &str) -> Option<&'static str> {
    match value.to_ascii_lowercase().as_str() {
        "string" => Some("STRING"),
        "number" => Some("NUMBER"),
        "integer" => Some("INTEGER"),
        "boolean" => Some("BOOLEAN"),
        "array" => Some("ARRAY"),
        "object" => Some("OBJECT"),
        "null" => Some("NULL"),
        _ => None,
    }
}

/// Rewrite a JSON Schema value into Gemini's dialect: every `type` field
/// holding a known type name becomes the uppercase enum member. Nested
/// schemas (`items`, `properties`, `anyOf`, …) are rewritten recursively.
pub fn gemini_schema_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (key, item) in map {
                let rewritten = if key == "type" {
                    match item.as_str().and_then(gemini_schema_type) {
                        Some(mapped) => serde_json::json!(mapped),
                        None => gemini_schema_value(item),
                    }
                } else {
                    gemini_schema_value(item)
                };
                out.insert(key.clone(), rewritten);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(gemini_schema_value).collect())
        }
        other => other.clone(),
    }
}

/// Gemini's `thinkingLevel` enum. `None` has no member: thinking is switched
/// off through the thinking budget instead.
fn gemini_thinking_level(level: ThinkingLevel) -> LlmResult<&'static str> {
    match level {
        ThinkingLevel::Minimal => Ok("MINIMAL"),
        ThinkingLevel::Low => Ok("LOW"),
        ThinkingLevel::Medium => Ok("MEDIUM"),
        ThinkingLevel::High => Ok("HIGH"),
        ThinkingLevel::Xhigh | ThinkingLevel::Max => Err(LlmError::ConfigError(format!(
            "Gemini thinkingLevel has no `{}` member; supported levels are minimal, low, medium and high",
            level.as_str()
        ))),
        ThinkingLevel::None => Err(LlmError::ConfigError(
            "Gemini thinkingLevel has no `none` member; switch thinking off through the thinking budget"
                .to_string(),
        )),
    }
}

/// Gemini declares the tool-calling mode in `toolConfig`, a top-level
/// sibling of `generationConfig` — not a member of it. The official request
/// envelope keeps `systemInstruction`, `tools`, `toolConfig`,
/// `safetySettings`, `labels` and `cachedContent` next to `generationConfig`.
pub fn gemini_tool_config(gen: &LlmGenerationParams) -> Option<serde_json::Value> {
    let choice = gen.tool_choice.as_ref()?;
    let mut function_calling_config = serde_json::Map::new();
    if let Some(ref name) = choice.tool_name {
        // A named function restricts the model to that function; the mode
        // alone would still allow any tool.
        function_calling_config.insert("mode".to_string(), serde_json::json!("ANY"));
        function_calling_config.insert(
            "allowedFunctionNames".to_string(),
            serde_json::json!([name]),
        );
    } else {
        let mode = match choice.mode {
            Some(ToolChoiceMode::Auto) => "AUTO",
            Some(ToolChoiceMode::Any) | Some(ToolChoiceMode::Required) => "ANY",
            Some(ToolChoiceMode::None) => "NONE",
            None => "AUTO",
        };
        function_calling_config.insert("mode".to_string(), serde_json::json!(mode));
    }
    Some(serde_json::json!({
        "functionCallingConfig": serde_json::Value::Object(function_calling_config),
    }))
}

pub fn apply_gemini_generation_config(
    generation_config: &mut serde_json::Value,
    gen: &LlmGenerationParams,
) -> LlmResult<()> {
    if let Some(temperature) = gen.temperature {
        generation_config["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = gen.top_p {
        generation_config["topP"] = serde_json::json!(top_p);
    }
    if let Some(top_k) = gen.top_k {
        generation_config["topK"] = serde_json::json!(top_k);
    }
    if let Some(max_tokens) = gen.max_tokens {
        generation_config["maxOutputTokens"] = serde_json::json!(max_tokens);
    }
    if let Some(ref stop) = gen.stop {
        generation_config["stopSequences"] = serde_json::json!(stop);
    }
    if let Some(ref thinking) = gen.thinking {
        if thinking.level.is_some() && thinking.budget_tokens.is_some() {
            return Err(LlmError::ConfigError(
                "Gemini thinkingLevel and thinkingBudget are mutually exclusive; set only one"
                    .to_string(),
            ));
        }
        let mut thinking_config = serde_json::Map::new();
        if let Some(level) = thinking.level {
            if level == ThinkingLevel::None {
                // Gemini switches thinking off through the budget.
                thinking_config.insert("thinkingBudget".to_string(), serde_json::json!(0));
            } else if let Some(mapped) = thinking
                .value_map
                .as_ref()
                .and_then(|map| map.get(level.as_str()))
            {
                // An explicit map entry bypasses the builtin level member
                // check so new provider levels need no code change; null
                // omits the field.
                if let Some(value) = mapped {
                    thinking_config.insert("thinkingLevel".to_string(), value.clone());
                }
            } else {
                thinking_config.insert(
                    "thinkingLevel".to_string(),
                    serde_json::json!(gemini_thinking_level(level)?),
                );
            }
        }
        if let Some(budget) = thinking.budget_tokens {
            thinking_config.insert("thinkingBudget".to_string(), serde_json::json!(budget));
        }
        if let Some(include) = thinking.include_thoughts {
            thinking_config.insert("includeThoughts".to_string(), serde_json::json!(include));
        }
        if !thinking_config.is_empty() {
            generation_config["thinkingConfig"] = serde_json::Value::Object(thinking_config);
        }
        if thinking.display.is_some() || thinking.summary.is_some() {
            tracing::warn!(
                "thinking display/summary options are not supported by Gemini and were ignored"
            );
        }
        apply_sampling_by_level(generation_config, thinking);
    }
    if let Some(ref format) = gen.response_format {
        match format.kind {
            Some(ResponseFormatKind::JsonObject) => {
                generation_config["responseMimeType"] = serde_json::json!("application/json");
                if let Some(ref schema) = format.schema {
                    generation_config["responseSchema"] = gemini_schema_value(schema);
                }
            }
            Some(ResponseFormatKind::JsonSchema) => {
                generation_config["responseMimeType"] = serde_json::json!("application/json");
                if let Some(ref schema) = format.schema {
                    generation_config["responseSchema"] = gemini_schema_value(schema);
                }
            }
            _ => {}
        }
    }
    if gen.verbosity.is_some() {
        tracing::warn!(
            "verbosity is not supported by Gemini native generationConfig and was ignored"
        );
    }
    if gen.service_tier.is_some() || gen.store.is_some() || gen.seed.is_some() {
        tracing::warn!("service_tier/store/seed are not supported by Gemini native generationConfig and were ignored");
    }
    if gen.frequency_penalty.is_some() || gen.presence_penalty.is_some() {
        tracing::warn!("frequency/presence penalties are not mapped for Gemini native generationConfig and were ignored");
    }
    if gen.user_id.is_some() {
        tracing::warn!(
            "user_id is not supported by Gemini native generationConfig and was ignored"
        );
    }
    // Audio output: `responseModalities: ["AUDIO"]` plus the voice config is
    // how a Gemini chat model speaks. Both members live inside
    // `generationConfig`.
    if let Some(ref modalities) = gen.response_modalities {
        if modalities.is_empty() {
            return Err(LlmError::ConfigError(
                "response_modalities must name at least one modality".to_string(),
            ));
        }
        generation_config["responseModalities"] =
            serde_json::json!(modalities.iter().map(|m| m.wire_name()).collect::<Vec<_>>());
    }
    if let Some(ref speech) = gen.speech_config {
        let mut speech_config = serde_json::Map::new();
        if let Some(ref voice) = speech.voice {
            speech_config.insert(
                "voiceConfig".to_string(),
                serde_json::json!({"prebuiltVoiceConfig": {"voiceName": voice}}),
            );
        }
        if let Some(ref language) = speech.language {
            speech_config.insert("languageCode".to_string(), serde_json::json!(language));
        }
        if speech_config.is_empty() {
            return Err(LlmError::ConfigError(
                "speech_config needs a voice or a language to be sent".to_string(),
            ));
        }
        generation_config["speechConfig"] = serde_json::Value::Object(speech_config);
    }
    Ok(())
}
