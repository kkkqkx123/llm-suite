use serde::{Deserialize, Serialize};

/// What a model is built for. `Chat` travels the gateway hot path;
/// `Image` / `Classifier` reserve the catalog shape for the image and
/// decision phases, and `Transcription` / `Speech` for the audio phase
/// (`llm-suite-transcription` / `llm-suite-speech`). The catalog only has to
/// name the capability; the request types stay per capability crate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    #[default]
    Chat,
    Image,
    Classifier,
    /// Speech-to-text (ASR).
    Transcription,
    /// Text-to-speech (TTS).
    Speech,
}

/// Input modalities a model accepts. Used by the cross-provider message
/// transform to decide whether image blocks survive the move, and by the
/// audio capabilities to declare that a model takes audio at all.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InputModality {
    Text,
    Image,
    /// Audio input: a chat `input_audio` block or an ASR model.
    Audio,
}

/// One pricing tier: when the request input volume falls at or below
/// `up_to_tokens`, the tier rates apply to the whole request. `None` is
/// the catch-all tier above every bounded tier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCostTier {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_to_tokens: Option<u64>,
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
}

/// Per-million-token prices of one model entry in the catalog.
///
/// Currency-agnostic: callers decide whether the numbers are USD, CNY or
/// any other unit. An audio-only model (a transcription or speech entry) has
/// no token rate and sets both token prices to `0.0`, carrying its real price
/// in `audio_input_per_second` / `audio_output_per_million_chars`.
///
/// `tiers` is empty for flat pricing; when present the first tier whose
/// `up_to_tokens` covers the request input wins, and a
/// `None` tier is the catch-all. Tier selection math lives in the token
/// crate (`TokenPricing::rates_for` via `TokenPricing::from_model_cost`);
/// this struct carries data only so the leaf stays dependency-free.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCost {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
    /// Price per million cache-write input tokens at the 1-hour retention.
    /// `None` falls back to `cache_write_per_mtok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_per_mtok: Option<f64>,
    /// Price per second of transcribed audio (`whisper-1` and friends).
    ///
    /// Audio is priced in its own unit: neither a token rate nor a cache rate
    /// applies to it, so a model entry that carries this field is billed from
    /// the audio ledger and not from the token one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_input_per_second: Option<f64>,
    /// Price per million synthesized characters (most TTS services).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output_per_million_chars: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<ModelCostTier>>,
}

/// Static catalog entry describing one model.
///
/// Structural metadata only (identity, shape, capabilities, price table).
/// Provider compat that affects request encoding lives in
/// [`super::ProviderCompat`], not here, so this struct stays a pure
/// data leaf with no codec dependency beyond the format marker.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelMetadata {
    pub id: String,
    /// Namespace of the data source (such as the upstream catalog
    /// provider), not a local provider id. Consumers must never match
    /// this against profile provider ids across namespaces.
    pub provider_id: String,
    #[serde(default)]
    pub model_type: ModelType,
    /// Informational wire-format hint only. Registration backfills never
    /// apply it: switching codecs implicitly would change auth, headers
    /// and endpoint semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<super::LlmFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub input_modalities: Vec<InputModality>,
    #[serde(default)]
    pub reasoning: bool,
    /// Per-model thinking levels declared by the catalog source (e.g. the
    /// LiteLLM effort list). Empty means the source declares none; hosts
    /// intersect this with the codec wire capability when deriving a
    /// profile's effective support set.
    #[serde(default)]
    pub thinking_levels: Vec<super::generation::ThinkingLevel>,
    /// Always `None` from catalog resolvers: token cost travels the
    /// pricing-resolver path only, never duplicated here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<ModelCost>,
}

impl ModelMetadata {
    /// Whether the model accepts image input.
    pub fn supports_image(&self) -> bool {
        self.input_modalities.contains(&InputModality::Image)
    }

    /// Whether the model accepts audio input (a chat `input_audio` block or
    /// an ASR model entry).
    pub fn supports_audio(&self) -> bool {
        self.input_modalities.contains(&InputModality::Audio)
    }

    /// The thinking-level constraint this entry imposes on a profile
    /// using the model. An entry that declares levels constrains support
    /// to exactly those levels; an entry without reasoning and without
    /// a level list constrains support to thinking-off only; a reasoning
    /// entry without a level list leaves the constraint open (`None`),
    /// leaving the codec wire capability — or a deployer declaration —
    /// to govern.
    pub fn thinking_constraint(&self) -> Option<Vec<super::generation::ThinkingLevel>> {
        if self.thinking_levels.is_empty() {
            if self.reasoning {
                None
            } else {
                Some(vec![super::generation::ThinkingLevel::None])
            }
        } else {
            Some(self.thinking_levels.clone())
        }
    }

    /// Whether the model produces audio rather than only consuming it.
    pub fn is_audio_model(&self) -> bool {
        matches!(
            self.model_type,
            ModelType::Transcription | ModelType::Speech
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_support_follows_modalities() {
        let mut meta = ModelMetadata {
            id: "m".to_string(),
            provider_id: "p".to_string(),
            model_type: ModelType::Chat,
            format: None,
            context_window: None,
            max_output_tokens: None,
            input_modalities: vec![InputModality::Text],
            reasoning: false,
            thinking_levels: Vec::new(),
            cost: None,
        };
        assert!(!meta.supports_image());
        meta.input_modalities.push(InputModality::Image);
        assert!(meta.supports_image());
    }

    #[test]
    fn audio_capability_follows_modalities_and_type() {
        let mut meta = ModelMetadata {
            id: "whisper-1".to_string(),
            provider_id: "p".to_string(),
            model_type: ModelType::Transcription,
            format: None,
            context_window: None,
            max_output_tokens: None,
            input_modalities: vec![InputModality::Audio],
            reasoning: false,
            thinking_levels: Vec::new(),
            cost: None,
        };
        assert!(meta.supports_audio());
        assert!(meta.is_audio_model());
        assert!(!meta.supports_image());

        meta.model_type = ModelType::Chat;
        assert!(!meta.is_audio_model());
        assert!(meta.supports_audio(), "a chat entry can still take audio");
    }

    #[test]
    fn thinking_constraint_follows_levels_and_reasoning() {
        use super::super::generation::ThinkingLevel;
        let mut meta: ModelMetadata = serde_json::from_value(serde_json::json!({
            "id": "m", "provider_id": "p", "reasoning": false
        }))
        .expect("metadata parses");
        // No reasoning, no declared levels: thinking-off only.
        assert_eq!(meta.thinking_constraint(), Some(vec![ThinkingLevel::None]));
        // Reasoning without a level list: constraint stays open.
        meta.reasoning = true;
        assert_eq!(meta.thinking_constraint(), None);
        // A declared list constrains support to exactly that list.
        meta.thinking_levels = vec![ThinkingLevel::Low, ThinkingLevel::High];
        assert_eq!(
            meta.thinking_constraint(),
            Some(vec![ThinkingLevel::Low, ThinkingLevel::High])
        );
    }

    #[test]
    fn new_model_types_use_snake_case_wire_names() {
        let encode =
            |model_type: ModelType| serde_json::to_value(model_type).expect("serialize model type");
        assert_eq!(
            encode(ModelType::Transcription),
            serde_json::json!("transcription")
        );
        assert_eq!(encode(ModelType::Speech), serde_json::json!("speech"));
        assert_eq!(
            serde_json::to_value(InputModality::Audio).expect("serialize modality"),
            serde_json::json!("audio")
        );
        // An unknown value in an older file must not resolve to a variant.
        assert!(serde_json::from_value::<ModelType>(serde_json::json!("realtime")).is_err());
    }
}
