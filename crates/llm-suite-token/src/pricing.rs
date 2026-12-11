//! Cost computation from real provider usage.
//!
//! Pure helper for host-side cost tracking: given a `TokenUsageStats`
//! (including the cache-read / cache-write breakdown) and per-model prices,
//! it computes the request cost with differential cache pricing. It never
//! invents usage: providers that reported no cache fields are billed at the
//! base rates for those tokens.

use llm_suite_types::llm::TokenUsageStats;
use serde::{Deserialize, Serialize};

/// One input-volume pricing tier: when the request input volume falls at
/// or below `up_to_tokens`, the tier rates apply to the whole request.
/// `None` is the catch-all tier above every bounded tier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenPricingTier {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_to_tokens: Option<u64>,
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
}

/// Per-million-token prices for one model. Currency-agnostic: callers decide
/// whether the numbers are USD, CNY, and so on.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenPricing {
    /// Price per million non-cached input tokens.
    pub input_per_mtok: f64,
    /// Price per million output (completion) tokens.
    pub output_per_mtok: f64,
    /// Price per million cache-hit (read) input tokens. `None` falls back to
    /// the full input price (no cache discount).
    pub cache_read_per_mtok: Option<f64>,
    /// Price per million cache-write input tokens at the 5-minute TTL
    /// (Anthropic bills cache writes above the base input rate). `None`
    /// falls back to the full input price.
    pub cache_write_5m_per_mtok: Option<f64>,
    /// Price per million cache-write input tokens at the 1-hour TTL.
    /// Used when `TokenUsageStats.cache_write_1h_tokens` carries the split;
    /// absent split or rate falls back to the 5-minute write rate.
    pub cache_write_1h_per_mtok: Option<f64>,
    /// Price per second of transcribed audio (`whisper-1` and friends).
    ///
    /// Audio has its own unit and its own ledger: a token rate and a cache
    /// rate do not apply to it, so an entry that carries this price is billed
    /// from `TokenUsageStats::audio_input_seconds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_input_per_second: Option<f64>,
    /// Price per million synthesized characters (most TTS services).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output_per_million_chars: Option<f64>,
    /// Optional input-volume tiers. `None`/empty means flat pricing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<TokenPricingTier>>,
}

impl TokenPricing {
    /// Build a pricing table from a catalog [`ModelCost`].
    ///
    /// The catalog form is the host-facing shape (single cache-write
    /// rate, tiers without a TTL split); the 5-minute write rate carries
    /// the catalog write price and the 1-hour bucket stays empty for
    /// callers that track the TTL split themselves.
    pub fn from_model_cost(cost: &llm_suite_types::llm::ModelCost) -> Self {
        Self {
            input_per_mtok: cost.input_per_mtok,
            output_per_mtok: cost.output_per_mtok,
            cache_read_per_mtok: cost.cache_read_per_mtok,
            cache_write_5m_per_mtok: cost.cache_write_per_mtok,
            cache_write_1h_per_mtok: cost.cache_write_1h_per_mtok,
            audio_input_per_second: cost.audio_input_per_second,
            audio_output_per_million_chars: cost.audio_output_per_million_chars,
            tiers: cost.tiers.as_ref().map(|tiers| {
                tiers
                    .iter()
                    .map(|tier| TokenPricingTier {
                        up_to_tokens: tier.up_to_tokens,
                        input_per_mtok: tier.input_per_mtok,
                        output_per_mtok: tier.output_per_mtok,
                    })
                    .collect()
            }),
        }
    }

    /// Rates that apply to a request with the given input volume: the
    /// first tier covering the volume wins, otherwise the base rates.
    pub fn rates_for(&self, input_tokens: u64) -> (f64, f64) {
        if let Some(tiers) = self.tiers.as_ref() {
            for tier in tiers {
                match tier.up_to_tokens {
                    Some(limit) if input_tokens <= limit => {
                        return (tier.input_per_mtok, tier.output_per_mtok);
                    }
                    None => return (tier.input_per_mtok, tier.output_per_mtok),
                    _ => continue,
                }
            }
        }
        (self.input_per_mtok, self.output_per_mtok)
    }
}

/// Whether the provider's `prompt_tokens` already includes the cache-hit and
/// cache-write token counts or reports them on top of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheTokenScope {
    /// `prompt_tokens` includes `cache_read_tokens` / `cache_write_tokens`
    /// (OpenAI Chat Completions and Responses semantics: `cached_tokens` is
    /// a subset of `prompt_tokens`).
    IncludedInPrompt,
    /// `prompt_tokens` excludes cache tokens; the provider reports them in
    /// addition (Anthropic Messages semantics: `input_tokens` does not
    /// contain `cache_read_input_tokens` / `cache_creation_input_tokens`).
    SeparateFromPrompt,
}

/// Computed cost breakdown for a single request.
///
/// `audio_cost` is broken out because it is billed in another unit (per
/// second, per character) and cannot be explained by the token split; it is
/// included in `total_cost`, which is what a ledger spends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenCost {
    pub prompt_tokens_cost: f64,
    pub completion_tokens_cost: f64,
    pub audio_cost: f64,
    pub total_cost: f64,
}

impl TokenCost {
    /// Fill the cost fields of a `TokenUsageStats` (or of an audit copy of
    /// it) so the numbers travel with the usage they were derived from.
    /// When the provider reported its own billing total
    /// (`provider_total`), that total wins for `total_cost` while the
    /// computed split still explains the prompt/completion parts.
    pub fn apply_to(&self, usage: &mut TokenUsageStats) {
        usage.prompt_tokens_cost = Some(self.prompt_tokens_cost);
        usage.completion_tokens_cost = Some(self.completion_tokens_cost);
        usage.total_cost = Some(usage.provider_total.unwrap_or(self.total_cost));
    }
}

/// Input volume a tiered price table keys on: the whole prompt width the
/// provider billed (cache tokens included under `IncludedInPrompt`).
fn input_volume(usage: &TokenUsageStats, scope: CacheTokenScope) -> u64 {
    match scope {
        CacheTokenScope::IncludedInPrompt => u64::from(usage.prompt_tokens),
        CacheTokenScope::SeparateFromPrompt => {
            u64::from(usage.prompt_tokens)
                + u64::from(usage.cache_read_tokens.unwrap_or(0))
                + u64::from(usage.cache_write_tokens.unwrap_or(0))
        }
    }
}

/// Compute the cost of one request from real provider usage.
///
/// Under [`CacheTokenScope::IncludedInPrompt`] the cache token counts are
/// subtracted from `prompt_tokens` (saturating at zero, so malformed usage
/// payloads cannot produce a negative non-cached input); the remainder is
/// billed at the base input rate and the cache tokens at their own rates.
/// Under [`CacheTokenScope::SeparateFromPrompt`] the full `prompt_tokens` is
/// billed at the base input rate and cache tokens are billed additionally.
///
/// Cache writes are billed per TTL bucket when the provider reported the
/// split (`cache_write_5m_tokens` / `cache_write_1h_tokens`). Without a
/// split, the merged `cache_write_tokens` is billed at the 5-minute rate.
/// A missing 1-hour rate falls back to the 5-minute write rate.
pub fn compute_cost(
    usage: &TokenUsageStats,
    pricing: &TokenPricing,
    scope: CacheTokenScope,
) -> TokenCost {
    let cache_read = usage.cache_read_tokens.unwrap_or(0) as f64;
    let cache_write = usage.cache_write_tokens.unwrap_or(0) as f64;
    let (cache_write_5m, cache_write_1h) = cache_write_split(usage);

    let non_cached_input = match scope {
        CacheTokenScope::IncludedInPrompt => {
            (usage.prompt_tokens as f64 - cache_read - cache_write).max(0.0)
        }
        CacheTokenScope::SeparateFromPrompt => usage.prompt_tokens as f64,
    };

    let (input_rate, output_rate) = pricing.rates_for(input_volume(usage, scope));

    let read_rate = pricing.cache_read_per_mtok.unwrap_or(input_rate);
    let write_5m_rate = pricing.cache_write_5m_per_mtok.unwrap_or(input_rate);
    let write_1h_rate = pricing.cache_write_1h_per_mtok.unwrap_or(write_5m_rate);

    let per_mtok = 1_000_000.0;
    let prompt_tokens_cost = non_cached_input * input_rate / per_mtok
        + cache_read * read_rate / per_mtok
        + cache_write_5m * write_5m_rate / per_mtok
        + cache_write_1h * write_1h_rate / per_mtok;
    let completion_tokens_cost = usage.completion_tokens as f64 * output_rate / per_mtok;
    let audio_cost = compute_audio_cost(usage, pricing);

    TokenCost {
        prompt_tokens_cost,
        completion_tokens_cost,
        audio_cost,
        total_cost: prompt_tokens_cost + completion_tokens_cost + audio_cost,
    }
}

/// Cost of the audio part of a request.
///
/// Transcription is priced per second of audio and synthesis per character;
/// both are reported by the capability crates in [`TokenUsageStats`]'s audio
/// fields. A usage report without audio, or a price table without audio
/// rates, contributes nothing — the token path keeps working exactly as
/// before for chat requests.
pub fn compute_audio_cost(usage: &TokenUsageStats, pricing: &TokenPricing) -> f64 {
    let mut cost = 0.0;
    if let (Some(seconds), Some(rate)) = (usage.audio_input_seconds, pricing.audio_input_per_second)
    {
        // Negative durations are a malformed report, not a refund.
        cost += f64::from(seconds.max(0.0)) * rate;
    }
    if let (Some(characters), Some(rate)) = (
        usage.audio_output_characters,
        pricing.audio_output_per_million_chars,
    ) {
        cost += f64::from(characters) * rate / 1_000_000.0;
    }
    cost
}

/// Split the merged cache-write total into 5-minute and 1-hour buckets.
///
/// Both split fields present: each is billed at its own rate. One present:
/// the remainder of the merged total fills the other bucket. Neither:
/// the whole total is treated as 5-minute writes.
fn cache_write_split(usage: &TokenUsageStats) -> (f64, f64) {
    let total = usage.cache_write_tokens.unwrap_or(0) as f64;
    match (usage.cache_write_5m_tokens, usage.cache_write_1h_tokens) {
        (Some(five), Some(one)) => (five as f64, one as f64),
        (Some(five), None) => (five as f64, (total - five as f64).max(0.0)),
        (None, Some(one)) => ((total - one as f64).max(0.0), one as f64),
        (None, None) => (total, 0.0),
    }
}

/// Cost the request would have carried if every input token were billed at
/// the base input rate.
///
/// Token-only by definition: audio is billed in its own unit and the cache
/// cannot discount it.
///
/// This is the baseline the cache discount is measured against: the cache
/// only saves money when the cache rate is below the base input rate, so a
/// price table without a cache rate yields a baseline equal to the actual
/// cost.
pub fn compute_baseline_cost(
    usage: &TokenUsageStats,
    pricing: &TokenPricing,
    scope: CacheTokenScope,
) -> f64 {
    let cache_read = usage.cache_read_tokens.unwrap_or(0) as f64;
    let cache_write = usage.cache_write_tokens.unwrap_or(0) as f64;
    let baseline_input = match scope {
        CacheTokenScope::IncludedInPrompt => usage.prompt_tokens as f64,
        CacheTokenScope::SeparateFromPrompt => {
            usage.prompt_tokens as f64 + cache_read + cache_write
        }
    };
    let per_mtok = 1_000_000.0;
    baseline_input * pricing.input_per_mtok / per_mtok
        + usage.completion_tokens as f64 * pricing.output_per_mtok / per_mtok
}

/// Amount the cache saved against the baseline cost.
///
/// Zero when the cache rates are not below the base input rate, so the
/// value never goes negative.
pub fn compute_cache_savings(
    usage: &TokenUsageStats,
    pricing: &TokenPricing,
    scope: CacheTokenScope,
) -> f64 {
    let baseline = compute_baseline_cost(usage, pricing, scope);
    let actual = compute_cost(usage, pricing, scope);
    // Audio cost is not part of the cache baseline: subtracting it would
    // report a saving the cache never produced.
    (baseline - (actual.prompt_tokens_cost + actual.completion_tokens_cost)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(
        prompt: u32,
        completion: u32,
        cache_read: Option<u32>,
        cache_write: Option<u32>,
    ) -> TokenUsageStats {
        TokenUsageStats {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            reasoning_tokens: None,
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            cache_write_5m_tokens: None,
            cache_write_1h_tokens: None,
            prompt_tokens_cost: None,
            completion_tokens_cost: None,
            total_cost: None,
            provider_total: None,
            audio_input_seconds: None,
            audio_output_characters: None,
        }
    }

    #[test]
    fn openai_semantics_subtract_cache_tokens_from_prompt() {
        // OpenAI-style pricing: input $1.0/MTok, output $2.0/MTok, cached
        // read $0.1/MTok. prompt_tokens (1000) already includes the 800
        // cached tokens.
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 2.0,
            cache_read_per_mtok: Some(0.1),
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let cost = compute_cost(
            &usage(1000, 100, Some(800), None),
            &pricing,
            CacheTokenScope::IncludedInPrompt,
        );
        // 200 non-cached input + 800 cached read + 100 output.
        let expected = 200.0 * 1.0 / 1e6 + 800.0 * 0.1 / 1e6 + 100.0 * 2.0 / 1e6;
        assert!((cost.prompt_tokens_cost - (200.0 + 80.0) / 1e6).abs() < 1e-12);
        assert!((cost.completion_tokens_cost - 200.0 / 1e6).abs() < 1e-12);
        assert!((cost.total_cost - expected).abs() < 1e-12);
    }

    #[test]
    fn anthropic_semantics_bill_cache_tokens_on_top() {
        // Anthropic-style: input $3.0/MTok, read $0.3/MTok, 5m write
        // $3.75/MTok, output $15.0/MTok. prompt_tokens (10) excludes cache.
        let pricing = TokenPricing {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.3),
            cache_write_5m_per_mtok: Some(3.75),
            cache_write_1h_per_mtok: Some(6.0),
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let cost = compute_cost(
            &usage(10, 20, Some(80), Some(15)),
            &pricing,
            CacheTokenScope::SeparateFromPrompt,
        );
        let expected_prompt = 10.0 * 3.0 / 1e6 + 80.0 * 0.3 / 1e6 + 15.0 * 3.75 / 1e6;
        assert!((cost.prompt_tokens_cost - expected_prompt).abs() < 1e-12);
        assert!((cost.completion_tokens_cost - 20.0 * 15.0 / 1e6).abs() < 1e-12);
        assert!((cost.total_cost - (expected_prompt + 300.0 / 1e6)).abs() < 1e-12);
    }

    #[test]
    fn cache_write_ttl_split_uses_each_rate() {
        let pricing = TokenPricing {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.3),
            cache_write_5m_per_mtok: Some(3.75),
            cache_write_1h_per_mtok: Some(6.0),
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let mut stats = usage(0, 0, None, Some(100));
        stats.cache_write_5m_tokens = Some(40);
        stats.cache_write_1h_tokens = Some(60);
        let cost = compute_cost(&stats, &pricing, CacheTokenScope::SeparateFromPrompt);
        let expected = (40.0 * 3.75 + 60.0 * 6.0) / 1e6;
        assert!((cost.prompt_tokens_cost - expected).abs() < 1e-12);
    }

    #[test]
    fn cache_write_without_ttl_split_uses_the_5m_rate() {
        let pricing = TokenPricing {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.3),
            cache_write_5m_per_mtok: Some(3.75),
            cache_write_1h_per_mtok: Some(6.0),
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let cost = compute_cost(
            &usage(0, 0, None, Some(100)),
            &pricing,
            CacheTokenScope::SeparateFromPrompt,
        );
        assert!((cost.prompt_tokens_cost - 100.0 * 3.75 / 1e6).abs() < 1e-12);
    }

    #[test]
    fn malformed_usage_clamps_at_zero_non_cached_input() {
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 1.0,
            cache_read_per_mtok: Some(0.1),
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        // Cache read (800) exceeds prompt_tokens (10): never negative.
        let cost = compute_cost(
            &usage(10, 0, Some(800), None),
            &pricing,
            CacheTokenScope::IncludedInPrompt,
        );
        assert!(cost.prompt_tokens_cost >= 0.0);
        assert!((cost.prompt_tokens_cost - 800.0 * 0.1 / 1e6).abs() < 1e-12);
    }

    #[test]
    fn missing_cache_rates_fall_back_to_input_price() {
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 1.0,
            cache_read_per_mtok: None,
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let cost = compute_cost(
            &usage(0, 0, Some(100), Some(50)),
            &pricing,
            CacheTokenScope::SeparateFromPrompt,
        );
        // All cache tokens billed at the base input rate.
        assert!((cost.prompt_tokens_cost - 150.0 / 1e6).abs() < 1e-12);
    }

    #[test]
    fn apply_to_fills_cost_fields() {
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 1.0,
            cache_read_per_mtok: None,
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let mut stats = usage(10, 5, None, None);
        compute_cost(&stats, &pricing, CacheTokenScope::IncludedInPrompt).apply_to(&mut stats);
        assert_eq!(stats.prompt_tokens_cost, Some(10.0 / 1e6));
        assert_eq!(stats.completion_tokens_cost, Some(5.0 / 1e6));
        let total = stats.total_cost.expect("total_cost must be set");
        assert!((total - 15.0 / 1e6).abs() < 1e-15);
    }

    #[test]
    fn cache_savings_measure_the_discount_against_the_base_rate() {
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 2.0,
            cache_read_per_mtok: Some(0.1),
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        // 1000 prompt tokens of which 800 are cached, 100 output tokens.
        let stats = usage(1000, 100, Some(800), None);
        let savings = compute_cache_savings(&stats, &pricing, CacheTokenScope::IncludedInPrompt);
        // Baseline: 1000 input at 1.0 plus 100 output at 2.0.
        // Actual: 200 input at 1.0 plus 800 cached at 0.1 plus 100 output at 2.0.
        let expected = (800.0 * 1.0 - 800.0 * 0.1) / 1e6;
        assert!((savings - expected).abs() < 1e-12);
    }

    #[test]
    fn cache_savings_are_zero_without_a_cache_discount() {
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 2.0,
            cache_read_per_mtok: None,
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let stats = usage(1000, 100, Some(800), None);
        let savings = compute_cache_savings(&stats, &pricing, CacheTokenScope::IncludedInPrompt);
        assert!(savings.abs() < 1e-12);
    }

    #[test]
    fn anthropic_baseline_counts_the_cache_next_to_the_prompt() {
        let pricing = TokenPricing {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.3),
            cache_write_5m_per_mtok: Some(3.75),
            cache_write_1h_per_mtok: Some(6.0),
            tiers: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let stats = usage(10, 20, Some(80), Some(15));
        let baseline = compute_baseline_cost(&stats, &pricing, CacheTokenScope::SeparateFromPrompt);
        // 10 uncached + 80 cached read + 15 cached write at the input rate.
        assert!((baseline - (105.0 * 3.0 / 1e6 + 20.0 * 15.0 / 1e6)).abs() < 1e-12);
    }

    #[test]
    fn from_model_cost_carries_rates_and_tiers() {
        use llm_suite_types::llm::{ModelCost, ModelCostTier};
        let cost = ModelCost {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.3),
            cache_write_per_mtok: Some(3.75),
            cache_write_1h_per_mtok: Some(6.0),
            tiers: Some(vec![
                ModelCostTier {
                    up_to_tokens: Some(200_000),
                    input_per_mtok: 3.0,
                    output_per_mtok: 15.0,
                },
                ModelCostTier {
                    up_to_tokens: None,
                    input_per_mtok: 6.0,
                    output_per_mtok: 22.5,
                },
            ]),
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
        };
        let pricing = TokenPricing::from_model_cost(&cost);
        assert_eq!(pricing.input_per_mtok, 3.0);
        assert_eq!(pricing.cache_write_5m_per_mtok, Some(3.75));
        assert_eq!(pricing.cache_write_1h_per_mtok, Some(6.0));
        assert_eq!(pricing.rates_for(100), (3.0, 15.0));
        assert_eq!(pricing.rates_for(500_000), (6.0, 22.5));
    }

    fn audio_usage(seconds: Option<f32>, characters: Option<u32>) -> TokenUsageStats {
        TokenUsageStats {
            audio_input_seconds: seconds,
            audio_output_characters: characters,
            ..usage(0, 0, None, None)
        }
    }

    fn audio_pricing() -> TokenPricing {
        TokenPricing {
            input_per_mtok: 0.0,
            output_per_mtok: 0.0,
            cache_read_per_mtok: None,
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            audio_input_per_second: Some(0.0001),
            audio_output_per_million_chars: Some(15.0),
            tiers: None,
        }
    }

    #[test]
    fn duration_billed_audio_costs_per_second() {
        let usage = audio_usage(Some(60.0), None);
        assert!(usage.has_audio_usage());
        let cost = compute_cost(&usage, &audio_pricing(), CacheTokenScope::IncludedInPrompt);
        // 60 s × $0.0001/s
        assert!((cost.audio_cost - 0.006).abs() < 1e-12);
        assert!((cost.total_cost - 0.006).abs() < 1e-12);
    }

    #[test]
    fn character_billed_audio_costs_per_million_characters() {
        let usage = audio_usage(None, Some(4096));
        let cost = compute_cost(&usage, &audio_pricing(), CacheTokenScope::IncludedInPrompt);
        // 4096 chars at $15 per million.
        assert!((cost.audio_cost - 4096.0 * 15.0 / 1e6).abs() < 1e-12);
    }

    #[test]
    fn audio_and_token_costs_add_up_without_mixing_units() {
        let mut usage = audio_usage(Some(30.0), Some(1000));
        usage.prompt_tokens = 1000;
        usage.completion_tokens = 500;
        usage.total_tokens = 1500;
        let mut pricing = audio_pricing();
        pricing.input_per_mtok = 1.0;
        pricing.output_per_mtok = 2.0;
        let cost = compute_cost(&usage, &pricing, CacheTokenScope::IncludedInPrompt);
        let expected_tokens = 1000.0 / 1e6 + 1000.0 / 1e6;
        assert!(
            (cost.prompt_tokens_cost + cost.completion_tokens_cost - expected_tokens).abs() < 1e-12
        );
        assert!((cost.audio_cost - (30.0 * 0.0001 + 1000.0 * 15.0 / 1e6)).abs() < 1e-12);
        assert!(
            (cost.total_cost
                - (cost.prompt_tokens_cost + cost.completion_tokens_cost + cost.audio_cost))
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn audio_usage_without_audio_rates_costs_nothing() {
        let usage = audio_usage(Some(120.0), Some(500));
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 2.0,
            cache_read_per_mtok: None,
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            audio_input_per_second: None,
            audio_output_per_million_chars: None,
            tiers: None,
        };
        assert_eq!(compute_audio_cost(&usage, &pricing), 0.0);
    }

    #[test]
    fn audio_cost_does_not_distort_cache_savings() {
        // A request with cache discount *and* audio: the saving must measure
        // the token discount only, not the audio bill.
        let mut usage = audio_usage(Some(60.0), None);
        usage.prompt_tokens = 1000;
        usage.completion_tokens = 100;
        usage.cache_read_tokens = Some(800);
        let pricing = TokenPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 2.0,
            cache_read_per_mtok: Some(0.1),
            cache_write_5m_per_mtok: None,
            cache_write_1h_per_mtok: None,
            audio_input_per_second: Some(0.01),
            audio_output_per_million_chars: None,
            tiers: None,
        };
        let savings = compute_cache_savings(&usage, &pricing, CacheTokenScope::IncludedInPrompt);
        // 800 cached tokens save 800 × (1.0 - 0.1) / 1e6, independent of audio.
        assert!((savings - 800.0 * 0.9 / 1e6).abs() < 1e-12, "{savings}");
    }

    #[test]
    fn a_negative_duration_never_becomes_a_refund() {
        let usage = audio_usage(Some(-30.0), None);
        assert_eq!(compute_audio_cost(&usage, &audio_pricing()), 0.0);
    }
}
