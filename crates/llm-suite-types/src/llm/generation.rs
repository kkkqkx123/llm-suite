use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ThinkingLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            ThinkingLevel::None => "none",
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::Xhigh => "xhigh",
            ThinkingLevel::Max => "max",
        }
    }
}

impl std::fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl ThinkingLevel {
    /// Whether a config key names a thinking level. Only the canonical
    /// lowercase names are accepted so provider value maps stay greppable.
    pub fn is_canonical_name(name: &str) -> bool {
        matches!(
            name,
            "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verbosity {
    Low,
    Medium,
    High,
}

impl Verbosity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verbosity::Low => "low",
            Verbosity::Medium => "medium",
            Verbosity::High => "high",
        }
    }
}

impl std::fmt::Display for Verbosity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

impl ReasoningSummary {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningSummary::Auto => "auto",
            ReasoningSummary::Concise => "concise",
            ReasoningSummary::Detailed => "detailed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingDisplay {
    Omitted,
    Summarized,
}

impl ThinkingDisplay {
    pub fn as_str(&self) -> &'static str {
        match self {
            ThinkingDisplay::Omitted => "omitted",
            ThinkingDisplay::Summarized => "summarized",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LlmThinkingConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<ThinkingLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_thoughts: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display: Option<ThinkingDisplay>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummary>,
    /// Provider value override per thinking level, keyed by the canonical
    /// level name (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
    /// `max`). A mapped JSON value replaces the codec builtin for that
    /// level; an explicit null marks the level unsupported and the codec
    /// omits the thinking field. Unknown keys fail profile validation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_map: Option<HashMap<String, Option<serde_json::Value>>>,
    /// Per-level sampling overrides, keyed like `value_map`. The object for
    /// the effective level is deep-merged into the request body after the
    /// typed generation mapping; profile and request parameters still win.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_by_level: Option<HashMap<String, serde_json::Value>>,
    /// Deployer-declared supported thinking levels for this profile. When
    /// present it replaces the model-catalog constraint during effective
    /// support resolution, but never widens the wire capability: levels
    /// the codec cannot emit for the format (without a `value_map`
    /// spelling) fail registration instead of being silently dropped.
    /// This is profile-owner configuration; a per-request generation
    /// override cannot carry it into effect (support resolution reads it
    /// from the profile, never from the merged request).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<ThinkingLevel>>,
}

/// Every canonical thinking level in ascending order.
pub fn canonical_thinking_levels() -> Vec<ThinkingLevel> {
    vec![
        ThinkingLevel::None,
        ThinkingLevel::Minimal,
        ThinkingLevel::Low,
        ThinkingLevel::Medium,
        ThinkingLevel::High,
        ThinkingLevel::Xhigh,
        ThinkingLevel::Max,
    ]
}

/// Levels the codec can actually emit for a format under a thinking
/// config: the canonical set minus levels the `value_map` marks
/// unsupported (explicit null) and, for Gemini, levels without a wire
/// member unless the value map supplies one. This is the hard ceiling
/// every other declaration layer is intersected with.
pub fn wire_supported_thinking_levels(
    format: &super::LlmFormat,
    thinking: Option<&LlmThinkingConfig>,
) -> Vec<ThinkingLevel> {
    let value_map = thinking.and_then(|config| config.value_map.as_ref());
    let mut levels = canonical_thinking_levels();
    levels.retain(|level| {
        !matches!(
            value_map.and_then(|map| map.get(level.as_str())),
            Some(None)
        )
    });
    if matches!(format, super::LlmFormat::GeminiNative) {
        for level in [ThinkingLevel::Xhigh, ThinkingLevel::Max] {
            let spelled = matches!(
                value_map.and_then(|map| map.get(level.as_str())),
                Some(Some(_))
            );
            if !spelled {
                levels.retain(|candidate| *candidate != level);
            }
        }
    }
    levels
}

/// Effective supported thinking levels for a profile: the wire-capable
/// set intersected with the governing constraint. A deployer declaration
/// (`thinking.levels` on the profile) replaces the catalog constraint;
/// `catalog_levels` is `None` when the catalog has no entry for the
/// model. A found catalog entry with no reasoning maps to `Some(&[None])`
/// at the call site. The result is never empty: a fully constrained set
/// degenerates to thinking-off only.
pub fn resolve_supported_thinking_levels(
    format: &super::LlmFormat,
    thinking: Option<&LlmThinkingConfig>,
    catalog_levels: Option<&[ThinkingLevel]>,
) -> Vec<ThinkingLevel> {
    let wire = wire_supported_thinking_levels(format, thinking);
    let constraint = thinking
        .and_then(|config| config.levels.as_ref())
        .map(|levels| levels.as_slice())
        .or(catalog_levels);
    let resolved: Vec<ThinkingLevel> = match constraint {
        None => wire,
        Some(list) => wire
            .into_iter()
            .filter(|level| list.contains(level))
            .collect(),
    };
    if resolved.is_empty() {
        vec![ThinkingLevel::None]
    } else {
        resolved
    }
}

/// Effective supported thinking levels for a whole profile: the
/// profile's own deployer declaration (when present) or the matched
/// catalog entry's constraint (when present), intersected with the
/// codec wire capability for the profile's format. This is the single
/// stamping rule every registration and read-enrichment path applies;
/// the paths differ only in how they obtain the catalog entry.
pub fn effective_thinking_support(
    profile: &super::LlmProfile,
    catalog_entry: Option<&super::ModelMetadata>,
) -> Vec<ThinkingLevel> {
    let thinking = profile
        .generation
        .as_ref()
        .and_then(|generation| generation.thinking.as_ref());
    let catalog_levels = catalog_entry.and_then(|entry| entry.thinking_constraint());
    resolve_supported_thinking_levels(&profile.format, thinking, catalog_levels.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoiceMode {
    Auto,
    Any,
    None,
    Required,
}

impl ToolChoiceMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ToolChoiceMode::Auto => "auto",
            ToolChoiceMode::Any => "any",
            ToolChoiceMode::None => "none",
            ToolChoiceMode::Required => "required",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LlmToolChoice {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ToolChoiceMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormatKind {
    Text,
    JsonObject,
    JsonSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LlmResponseFormat {
    #[serde(default)]
    pub kind: Option<ResponseFormatKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
    Fast,
    Ultrafast,
    StandardOnly,
}

impl LlmServiceTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            LlmServiceTier::Auto => "auto",
            LlmServiceTier::Default => "default",
            LlmServiceTier::Flex => "flex",
            LlmServiceTier::Scale => "scale",
            LlmServiceTier::Priority => "priority",
            LlmServiceTier::Fast => "fast",
            LlmServiceTier::Ultrafast => "ultrafast",
            LlmServiceTier::StandardOnly => "standard_only",
        }
    }
}

/// Which wire field `max_tokens` is emitted as on the OpenAI Chat API.
///
/// The official API deprecated `max_tokens` in favour of
/// `max_completion_tokens` and rejects the old field on reasoning models, so
/// the modern field is the default. Services that only accept the old field
/// select it explicitly per profile; the codec never inspects the model name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LlmMaxTokenField {
    /// Emit `max_completion_tokens` (the field the official API recommends).
    #[default]
    MaxCompletionTokens,
    /// Emit `max_tokens` (the legacy field, still required by some
    /// OpenAI-compatible servers).
    MaxTokens,
}

impl LlmMaxTokenField {
    pub fn as_str(&self) -> &'static str {
        match self {
            LlmMaxTokenField::MaxCompletionTokens => "max_completion_tokens",
            LlmMaxTokenField::MaxTokens => "max_tokens",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LlmGenerationParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Explicit wire-field selection for the OpenAI Chat `max_tokens`
    /// parameter. Defaults to `max_completion_tokens`, the field the
    /// official API recommends; set to `max_tokens` for servers that only
    /// accept the legacy field. Never inferred from the model name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_token_field: Option<LlmMaxTokenField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<LlmThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<Verbosity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<LlmToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<LlmResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<LlmServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    /// Modalities the model should produce (Gemini `responseModalities`,
    /// OpenAI audio-output models).
    ///
    /// `None` keeps the provider default (text). Asking for audio is what
    /// turns a chat model into a speech model; the response then carries
    /// [`crate::MessageContent::OutputAudio`] blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_modalities: Option<Vec<ResponseModality>>,
    /// Speech settings for the generated audio (`speechConfig`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_config: Option<SpeechGenerationConfig>,
}

/// A modality the model can produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseModality {
    Text,
    Audio,
}

impl ResponseModality {
    /// The wire spelling (Gemini writes them uppercase).
    pub const fn wire_name(self) -> &'static str {
        match self {
            ResponseModality::Text => "TEXT",
            ResponseModality::Audio => "AUDIO",
        }
    }

    /// The wire spelling for the OpenAI family, which uses lowercase.
    pub const fn openai_name(self) -> &'static str {
        match self {
            ResponseModality::Text => "text",
            ResponseModality::Audio => "audio",
        }
    }
}

/// Voice settings for generated speech.
///
/// Deliberately small: it carries only what the two chat-side contracts
/// actually accept (`voiceConfig.prebuiltVoiceConfig.voiceName` plus
/// `languageCode` on Gemini, `audio.voice` on OpenAI). Playback rate has no
/// wire field on either, so it is not modelled here — a caller that needs it
/// uses the `/audio/speech` capability, which has one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechGenerationConfig {
    /// Voice name (`Kore`, `alloy`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// BCP-47 language code for the generated speech.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
    )]
    pub language: Option<String>,
}

impl SpeechGenerationConfig {
    /// Voice-only configuration.
    pub fn voice(voice: impl Into<String>) -> Self {
        Self {
            voice: Some(voice.into()),
            language: None,
        }
    }

    /// Attaches a language code.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }
}

impl LlmThinkingConfig {
    /// Field-level merge of an overlay thinking config: scalars the overlay
    /// sets win, the per-level maps merge per key with the overlay winning.
    /// Level and budget tokens are alternative modes, so an overlay that
    /// sets a level clears a base budget unless it sets one itself (and
    /// symmetrically for a budget overlay), keeping mutually exclusive
    /// formats from merging into a contradictory config.
    pub fn merge_over(&mut self, over: &LlmThinkingConfig) {
        if over.level.is_some() {
            self.level = over.level;
            self.budget_tokens = over.budget_tokens;
        } else if over.budget_tokens.is_some() {
            self.budget_tokens = over.budget_tokens;
            self.level = over.level;
        }
        if over.include_thoughts.is_some() {
            self.include_thoughts = over.include_thoughts;
        }
        if over.adaptive.is_some() {
            self.adaptive = over.adaptive;
        }
        if over.display.is_some() {
            self.display = over.display;
        }
        if over.summary.is_some() {
            self.summary = over.summary;
        }
        if over.levels.is_some() {
            self.levels = over.levels.clone();
        }
        if let Some(over_map) = over.value_map.as_ref() {
            let map = self.value_map.get_or_insert_with(HashMap::new);
            for (key, value) in over_map {
                map.insert(key.clone(), value.clone());
            }
        }
        if let Some(over_sampling) = over.sampling_by_level.as_ref() {
            let sampling = self.sampling_by_level.get_or_insert_with(HashMap::new);
            for (key, value) in over_sampling {
                sampling.insert(key.clone(), value.clone());
            }
        }
    }
}

impl LlmGenerationParams {
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.max_tokens.is_none()
            && self.max_token_field.is_none()
            && self.stop.is_none()
            && self.thinking.is_none()
            && self.verbosity.is_none()
            && self.tool_choice.is_none()
            && self.parallel_tool_calls.is_none()
            && self.response_format.is_none()
            && self.service_tier.is_none()
            && self.store.is_none()
            && self.user_id.is_none()
            && self.seed.is_none()
            && self.frequency_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.response_modalities.is_none()
            && self.speech_config.is_none()
    }

    pub fn merge_over(&mut self, over: &LlmGenerationParams) {
        if over.temperature.is_some() {
            self.temperature = over.temperature;
        }
        if over.top_p.is_some() {
            self.top_p = over.top_p;
        }
        if over.top_k.is_some() {
            self.top_k = over.top_k;
        }
        if over.max_tokens.is_some() {
            self.max_tokens = over.max_tokens;
        }
        if over.max_token_field.is_some() {
            self.max_token_field = over.max_token_field;
        }
        if over.stop.is_some() {
            self.stop = over.stop.clone();
        }
        if let Some(over_thinking) = over.thinking.as_ref() {
            match self.thinking.as_mut() {
                Some(base_thinking) => base_thinking.merge_over(over_thinking),
                None => self.thinking = Some(over_thinking.clone()),
            }
        }
        if over.verbosity.is_some() {
            self.verbosity = over.verbosity;
        }
        if over.tool_choice.is_some() {
            self.tool_choice = over.tool_choice.clone();
        }
        if over.parallel_tool_calls.is_some() {
            self.parallel_tool_calls = over.parallel_tool_calls;
        }
        if over.response_format.is_some() {
            self.response_format = over.response_format.clone();
        }
        if over.service_tier.is_some() {
            self.service_tier = over.service_tier;
        }
        if over.store.is_some() {
            self.store = over.store;
        }
        if over.user_id.is_some() {
            self.user_id = over.user_id.clone();
        }
        if over.seed.is_some() {
            self.seed = over.seed;
        }
        if over.frequency_penalty.is_some() {
            self.frequency_penalty = over.frequency_penalty;
        }
        if over.presence_penalty.is_some() {
            self.presence_penalty = over.presence_penalty;
        }
        if over.response_modalities.is_some() {
            self.response_modalities = over.response_modalities.clone();
        }
        if over.speech_config.is_some() {
            self.speech_config = over.speech_config.clone();
        }
    }

    /// Whether the request asks the model to produce audio.
    pub fn wants_audio(&self) -> bool {
        self.response_modalities
            .as_ref()
            .is_some_and(|modalities| modalities.contains(&ResponseModality::Audio))
    }

    pub fn thinking_level(&self) -> Option<ThinkingLevel> {
        self.thinking.as_ref().and_then(|t| t.level)
    }

    pub fn has_reasoning(&self) -> bool {
        match self.thinking.as_ref() {
            None => false,
            Some(t) => {
                t.level.is_some_and(|l| l != ThinkingLevel::None)
                    || t.budget_tokens.is_some()
                    || t.adaptive.unwrap_or(false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_level_roundtrip() {
        for level in [
            ThinkingLevel::None,
            ThinkingLevel::Minimal,
            ThinkingLevel::Low,
            ThinkingLevel::Medium,
            ThinkingLevel::High,
            ThinkingLevel::Xhigh,
            ThinkingLevel::Max,
        ] {
            let json = serde_json::to_string(&level).unwrap();
            let back: ThinkingLevel = serde_json::from_str(&json).unwrap();
            assert_eq!(back, level);
        }
        assert_eq!(
            serde_json::from_str::<ThinkingLevel>("\"xhigh\"").unwrap(),
            ThinkingLevel::Xhigh
        );
    }

    #[test]
    fn wire_supported_respects_value_map_nulls_and_gemini_ceiling() {
        let mut map = std::collections::HashMap::new();
        map.insert("medium".to_string(), None);
        map.insert("max".to_string(), Some(serde_json::json!("MAX")));
        let thinking = LlmThinkingConfig {
            value_map: Some(map),
            ..Default::default()
        };
        let gemini =
            wire_supported_thinking_levels(&super::super::LlmFormat::GeminiNative, Some(&thinking));
        assert!(!gemini.contains(&ThinkingLevel::Medium));
        assert!(!gemini.contains(&ThinkingLevel::Xhigh));
        assert!(gemini.contains(&ThinkingLevel::Max));
        let openai = wire_supported_thinking_levels(&super::super::LlmFormat::OpenaiChat, None);
        assert_eq!(openai, canonical_thinking_levels());
    }

    #[test]
    fn resolve_supported_declaration_replaces_catalog_constraint() {
        let thinking = LlmThinkingConfig {
            levels: Some(vec![ThinkingLevel::Low, ThinkingLevel::High]),
            ..Default::default()
        };
        let catalog = vec![ThinkingLevel::None, ThinkingLevel::Max];
        let resolved = resolve_supported_thinking_levels(
            &super::super::LlmFormat::OpenaiChat,
            Some(&thinking),
            Some(&catalog),
        );
        assert_eq!(resolved, vec![ThinkingLevel::Low, ThinkingLevel::High]);
        // Without a declaration the catalog constraint applies.
        let cataloged = resolve_supported_thinking_levels(
            &super::super::LlmFormat::OpenaiChat,
            None,
            Some(&catalog),
        );
        assert_eq!(cataloged, catalog);
        // Intersecting away everything degenerates to thinking-off only.
        let empty_catalog: Vec<ThinkingLevel> = Vec::new();
        let none_only = resolve_supported_thinking_levels(
            &super::super::LlmFormat::OpenaiChat,
            None,
            Some(&empty_catalog),
        );
        assert_eq!(none_only, vec![ThinkingLevel::None]);
    }

    #[test]
    fn effective_thinking_support_combines_declaration_catalog_and_wire() {
        use super::super::{LlmProfile, ModelMetadata};
        let profile = |generation: serde_json::Value| -> LlmProfile {
            serde_json::from_value(serde_json::json!({
                "id": "p1", "name": "p1", "format": "OPENAI_CHAT",
                "model": "m", "generation": generation
            }))
            .expect("profile parses")
        };
        let meta = |value: serde_json::Value| -> ModelMetadata {
            serde_json::from_value(value).expect("metadata parses")
        };
        let cataloged = meta(serde_json::json!({
            "id": "m", "provider_id": "p", "reasoning": true,
            "thinking_levels": ["low", "high"]
        }));
        let plain = meta(serde_json::json!({
            "id": "m", "provider_id": "p", "reasoning": false
        }));
        // Catalog constraint applies when the profile declares nothing.
        assert_eq!(
            effective_thinking_support(&profile(serde_json::Value::Null), Some(&cataloged)),
            vec![ThinkingLevel::Low, ThinkingLevel::High]
        );
        // A deployer declaration replaces the catalog constraint.
        let declared = profile(serde_json::json!({
            "thinking": {"levels": ["high"]}
        }));
        assert_eq!(
            effective_thinking_support(&declared, Some(&cataloged)),
            vec![ThinkingLevel::High]
        );
        // A matched non-reasoning entry restricts support to off.
        assert_eq!(
            effective_thinking_support(&profile(serde_json::Value::Null), Some(&plain)),
            vec![ThinkingLevel::None]
        );
        // No catalog entry: only the wire capability governs.
        assert_eq!(
            effective_thinking_support(&profile(serde_json::Value::Null), None),
            canonical_thinking_levels()
        );
    }

    #[test]
    fn generation_snake_case_keys() {
        let params: LlmGenerationParams = serde_json::from_value(serde_json::json!({
            "top_p": 0.9,
            "top_k": 40,
            "max_tokens": 1024,
            "tool_choice": {"mode": "auto"},
            "parallel_tool_calls": false,
            "service_tier": "auto",
            "frequency_penalty": 0.5,
        }))
        .unwrap();
        assert_eq!(params.top_p, Some(0.9));
        assert_eq!(params.top_k, Some(40));
        assert_eq!(params.max_tokens, Some(1024));
        assert_eq!(params.parallel_tool_calls, Some(false));
        assert_eq!(params.service_tier, Some(LlmServiceTier::Auto));
        assert_eq!(params.frequency_penalty, Some(0.5));
    }

    #[test]
    fn merge_prefers_overlay() {
        let mut base = LlmGenerationParams {
            temperature: Some(0.7),
            max_tokens: Some(100),
            ..Default::default()
        };
        let over = LlmGenerationParams {
            temperature: Some(0.2),
            verbosity: Some(Verbosity::Low),
            ..Default::default()
        };
        base.merge_over(&over);
        assert_eq!(base.temperature, Some(0.2));
        assert_eq!(base.max_tokens, Some(100));
        assert_eq!(base.verbosity, Some(Verbosity::Low));
    }

    #[test]
    fn thinking_merge_is_field_level_and_level_clears_budget() {
        let mut sampling = HashMap::new();
        sampling.insert("low".to_string(), serde_json::json!({"top_p": 0.5}));
        let mut base = LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                budget_tokens: Some(4096),
                include_thoughts: Some(true),
                sampling_by_level: Some(sampling),
                ..Default::default()
            }),
            ..Default::default()
        };
        let over = LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: Some(ThinkingLevel::High),
                ..Default::default()
            }),
            ..Default::default()
        };
        base.merge_over(&over);
        let thinking = base.thinking.expect("thinking present");
        assert_eq!(thinking.level, Some(ThinkingLevel::High));
        // The level mode clears the base budget; untouched fields survive.
        assert_eq!(thinking.budget_tokens, None);
        assert_eq!(thinking.include_thoughts, Some(true));
        assert!(thinking.sampling_by_level.is_some());
    }

    #[test]
    fn thinking_merge_budget_clears_level_and_maps_merge_per_key() {
        let mut base_map = HashMap::new();
        base_map.insert("low".to_string(), Some(serde_json::json!("low-v")));
        base_map.insert("high".to_string(), Some(serde_json::json!("high-v")));
        let mut base = LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: Some(ThinkingLevel::Low),
                value_map: Some(base_map),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut over_map = HashMap::new();
        over_map.insert("high".to_string(), None);
        let over = LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                budget_tokens: Some(2048),
                value_map: Some(over_map),
                ..Default::default()
            }),
            ..Default::default()
        };
        base.merge_over(&over);
        let thinking = base.thinking.expect("thinking present");
        assert_eq!(thinking.level, None);
        assert_eq!(thinking.budget_tokens, Some(2048));
        let map = thinking.value_map.expect("value map present");
        assert_eq!(map.get("low"), Some(&Some(serde_json::json!("low-v"))));
        assert_eq!(map.get("high"), Some(&None));
    }
}
