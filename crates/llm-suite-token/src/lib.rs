// Token sizing: pure text estimation, provider-shaped request counting and
// cost computation from real provider usage.
pub mod count;
pub mod estimation;
pub mod pricing;
pub mod pricing_resolver;
pub mod tokenizer;
pub mod usage;

pub use count::{
    estimate_image_tokens, estimate_image_tokens_with, estimate_message_tokens,
    estimate_message_tokens_with, estimate_messages, estimate_messages_with,
    estimate_request_tokens, estimate_request_tokens_detailed, estimate_request_tokens_with,
    estimate_tool_declarations, estimate_tool_declarations_with, EstimateSummary,
};
pub use estimation::{estimate_tokens, TokenEstimator};
pub use pricing::{
    compute_baseline_cost, compute_cache_savings, compute_cost, CacheTokenScope, TokenCost,
    TokenPricing, TokenPricingTier,
};
pub use pricing_resolver::{PricingResolver, ResolvedPricing};
pub use tokenizer::{
    backend_available, resolve_tokenizer, resolve_tokenizer_checked, Tokenizer, TokenizerError,
};
pub use usage::{
    normalize_usage, token_accounting, LlmCallContext, LlmUsageReport, NormalizedUsage,
    ReasoningTokenScope, TokenAccounting,
};
