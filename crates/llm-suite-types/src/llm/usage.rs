use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenUsageStats {
    /// Input tokens of the request.
    ///
    /// The scope follows the provider: the OpenAI family counts the cached
    /// input into the prompt (`cached_tokens` is a subset of
    /// `prompt_tokens`), Anthropic reports the uncached input next to the
    /// cache counters. `total_tokens` always covers the whole request, so
    /// the two scopes are resolved where the money is counted
    /// (`CacheTokenScope` in the pricing layer).
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Every token the request consumed, input and output.
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    /// Cache-hit input tokens (provider `cached_tokens` / `cache_read_input_tokens`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u32>,
    /// Cache-write input tokens (provider `cache_creation_input_tokens`).
    ///
    /// Note: `cache_write_tokens` is **not** part of the official OpenAI API
    /// (`PromptTokensDetails` only carries `cached_tokens`); the key is
    /// honored as an extension for OpenAI-compatible gateways. Official
    /// OpenAI endpoints never populate it, and the Gemini codec leaves it
    /// `None` (Gemini does not report cache-write counts).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
    /// Cache-write tokens at the 5-minute retention when the provider
    /// reports the TTL breakdown (Anthropic `cache_creation`). `None`
    /// when only the merged total is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_5m_tokens: Option<u32>,
    /// Cache-write tokens at the 1-hour retention. `None` when the provider
    /// does not report the TTL breakdown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cost: Option<f64>,
    /// Billing total reported by the provider itself (e.g. an OpenRouter
    /// `cost` field). When present it wins over the catalog estimate for
    /// `total_cost` (see `TokenCost::apply_to`); the computed split still
    /// explains the prompt/completion parts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_total: Option<f64>,
    /// Seconds of audio the provider billed for this request.
    ///
    /// Audio is not a token count: transcription is priced per second of
    /// audio (`whisper-1`) and TTS per synthesized character, so the audio
    /// ledger travels next to the token one instead of being folded into
    /// `prompt_tokens`, where it would corrupt both the price-tier selection
    /// and the cache accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_input_seconds: Option<f32>,
    /// Characters synthesized, when the provider bills TTS per character.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output_characters: Option<u32>,
}

impl TokenUsageStats {
    /// Whether the request carried audio billing at all.
    pub fn has_audio_usage(&self) -> bool {
        self.audio_input_seconds.is_some() || self.audio_output_characters.is_some()
    }
}

/// Cost-track record of a single LLM request (real provider usage only).
///
/// The history is the accounting/audit trail: it never mixes in estimated
/// values. When a provider returns no usage the entry is recorded with zero
/// token fields and `estimated: Some(true)` as a marker.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenUsageHistory {
    pub request_id: String,
    pub timestamp: super::super::Timestamp,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_5m_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    /// True when the entry was filled with an estimation because the
    /// provider reported no usage (cost-track marker, never drives decisions).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated: Option<bool>,
}

impl TokenUsageHistory {
    /// Build an audit entry from real provider usage. `estimated` stays `None`
    /// for real entries; the zero-token + `Some(true)` shape is reserved for
    /// entries recorded when the provider reported no usage at all.
    #[allow(clippy::too_many_arguments)]
    pub fn from_usage(
        request_id: impl Into<String>,
        timestamp: super::super::Timestamp,
        usage: &TokenUsageStats,
        model: Option<String>,
        profile: Option<String>,
        execution_id: Option<String>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            timestamp,
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            cache_write_5m_tokens: usage.cache_write_5m_tokens,
            cache_write_1h_tokens: usage.cache_write_1h_tokens,
            cost: usage.total_cost,
            model,
            profile,
            execution_id,
            estimated: None,
        }
    }
}

impl TokenUsageStats {
    /// True when the billing total came from the provider rather than the
    /// catalog estimate.
    pub fn total_from_provider(&self) -> bool {
        self.provider_total.is_some()
    }
}

/// Layer a token count came from. Every count result states its layer
/// explicitly so consumers never infer provenance from payload presence:
/// provider counts are authoritative for the supported endpoint formats,
/// a local tokenizer is exact for text length when it is the model’s own,
/// and the coefficient heuristic is the always-available fallback.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenCountSource {
    /// Counted by the provider count-tokens endpoint.
    Provider,
    /// Counted locally with a resolved tokenizer (see `tokenizer_id`).
    LocalTokenizer,
    /// Estimated locally with the coefficient heuristic.
    #[default]
    LocalHeuristic,
}

impl TokenCountSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::LocalTokenizer => "local_tokenizer",
            Self::LocalHeuristic => "local_heuristic",
        }
    }

    /// Whether the count came from a local layer (tokenizer or heuristic)
    /// as opposed to the provider endpoint.
    pub const fn is_local(self) -> bool {
        !matches!(self, Self::Provider)
    }
}

/// Result of token counting for one request. The `source` layer is
/// decided once where the count is produced (provider endpoint when the
/// format offers one, local estimation otherwise) and travels with the
/// number end to end: `raw` is payload only and never doubles as the
/// provenance signal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenCountResult {
    pub input_tokens: u32,
    /// Layer the count came from; see [`TokenCountSource`].
    pub source: TokenCountSource,
    /// Resolved local tokenizer id when `source` is
    /// [`TokenCountSource::LocalTokenizer`]; `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

impl TokenCountResult {
    /// A count returned by the provider count-tokens endpoint, with its
    /// untouched response body as payload.
    pub fn provider(input_tokens: u32, raw: serde_json::Value) -> Self {
        Self {
            input_tokens,
            source: TokenCountSource::Provider,
            tokenizer_id: None,
            raw: Some(raw),
        }
    }

    /// A local estimate: a resolved tokenizer id marks the tokenizer
    /// layer, its absence marks the coefficient heuristic.
    pub fn local_estimated(input_tokens: u32, tokenizer_id: Option<String>) -> Self {
        let source = if tokenizer_id.is_some() {
            TokenCountSource::LocalTokenizer
        } else {
            TokenCountSource::LocalHeuristic
        };
        Self {
            input_tokens,
            source,
            tokenizer_id,
            raw: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_usage_copies_full_breakdown_without_estimation_marker() {
        let usage = TokenUsageStats {
            prompt_tokens: 100,
            completion_tokens: 20,
            total_tokens: 120,
            reasoning_tokens: Some(6),
            cache_read_tokens: Some(80),
            cache_write_tokens: Some(15),
            cache_write_5m_tokens: Some(10),
            cache_write_1h_tokens: Some(5),
            prompt_tokens_cost: None,
            completion_tokens_cost: None,
            total_cost: Some(0.42),
            provider_total: None,
            audio_input_seconds: None,
            audio_output_characters: None,
        };
        let history = TokenUsageHistory::from_usage(
            "req-1",
            1_700_000_000,
            &usage,
            Some("claude-sonnet".to_string()),
            Some("p1".to_string()),
            Some("exec-1".to_string()),
        );
        assert_eq!(history.request_id, "req-1");
        assert_eq!(history.prompt_tokens, 100);
        assert_eq!(history.completion_tokens, 20);
        assert_eq!(history.total_tokens, 120);
        assert_eq!(history.reasoning_tokens, Some(6));
        assert_eq!(history.cache_read_tokens, Some(80));
        assert_eq!(history.cache_write_tokens, Some(15));
        assert_eq!(history.cache_write_5m_tokens, Some(10));
        assert_eq!(history.cache_write_1h_tokens, Some(5));
        assert_eq!(history.cost, Some(0.42));
        assert_eq!(history.model.as_deref(), Some("claude-sonnet"));
        assert_eq!(history.profile.as_deref(), Some("p1"));
        assert_eq!(history.execution_id.as_deref(), Some("exec-1"));
        // Real entries never carry the estimation marker.
        assert_eq!(history.estimated, None);
    }

    #[test]
    fn count_result_carries_its_source_layer() {
        let provider = TokenCountResult::provider(42, serde_json::json!({"input_tokens": 42}));
        assert_eq!(provider.source, TokenCountSource::Provider);
        assert!(!provider.source.is_local());
        assert_eq!(provider.tokenizer_id, None);
        assert!(provider.raw.is_some());
        let rendered = serde_json::to_value(&provider).expect("serialize");
        assert_eq!(rendered["source"], "provider");

        let tokenized =
            TokenCountResult::local_estimated(7, Some("tiktoken:o200k_base".to_string()));
        assert_eq!(tokenized.source, TokenCountSource::LocalTokenizer);
        assert!(tokenized.source.is_local());
        assert_eq!(
            tokenized.tokenizer_id.as_deref(),
            Some("tiktoken:o200k_base")
        );
        assert_eq!(tokenized.raw, None);

        let heuristic = TokenCountResult::local_estimated(9, None);
        assert_eq!(heuristic.source, TokenCountSource::LocalHeuristic);
        assert_eq!(heuristic.source.as_str(), "local_heuristic");
        let rendered = serde_json::to_value(&heuristic).expect("serialize");
        assert_eq!(rendered["source"], "local_heuristic");
        assert!(rendered.get("tokenizer_id").is_none());

        // The source field is part of the wire shape: a payload without it
        // is rejected instead of guessed from the raw body.
        let missing: Result<TokenCountResult, _> =
            serde_json::from_value(serde_json::json!({"input_tokens": 3, "raw": {}}));
        assert!(missing.is_err(), "source must be explicit on the wire");
    }

    #[test]
    fn audio_fields_are_optional_on_the_wire() {
        // An older payload has neither field.
        let plain: TokenUsageStats = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }))
        .expect("deserialize");
        assert!(!plain.has_audio_usage());

        let with_audio: TokenUsageStats = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "audio_input_seconds": 12.5,
            "audio_output_characters": 300
        }))
        .expect("deserialize");
        assert!(with_audio.has_audio_usage());
        assert_eq!(with_audio.audio_input_seconds, Some(12.5));
        assert_eq!(with_audio.audio_output_characters, Some(300));

        // Absent fields stay out of the serialized form, so a chat-only
        // ledger entry looks exactly as it did before audio existed.
        let rendered = serde_json::to_value(&plain).expect("serialize");
        assert!(rendered.get("audio_input_seconds").is_none());
        assert!(rendered.get("audio_output_characters").is_none());
    }
}
