//! Token estimation for mixed-language text
//!
//! Provides fast token count estimation supporting ASCII, CJK, and other Unicode.
//! Used across the codebase for LLM request sizing, chunking, and content compression.

use std::sync::{Arc, OnceLock, RwLock};

use crate::tokenizer::Tokenizer;

/// Tokens per ASCII symbol (punctuation) character
///
/// Symbols like `->`, `(`, `{` are typically tokenized separately from
/// identifiers. Counting them at the latin factor would underestimate
/// code-heavy text; bge-m3 bills punctuation almost one token per character,
/// so symbols are counted at 1.0.
pub const SYMBOL_FACTOR: f32 = 1.0;

/// Tokens per whitespace character
///
/// A space is mostly merged into the following word during tokenization,
/// so its standalone cost is far below a full token.
pub const WHITESPACE_FACTOR: f32 = 0.2;

/// Tokens per message metadata overhead (role, separators, etc.)
pub const MESSAGE_OVERHEAD_TOKENS: u32 = 4;

/// Token estimator for mixed-language text.
///
/// Defaults are the historical built-in heuristics. Profiles can override
/// individual dimensions through [`llm_suite_types::llm::TokenEstimationConfig`]
/// so one tokenizer family does not have to fit every model. When a local
/// tokenizer is configured and resolvable, text counting uses it; the
/// coefficients remain the fallback and still cover non-text overhead.
#[derive(Debug, Clone)]
pub struct TokenEstimator {
    /// Tokens per CJK character (default: 1.0)
    pub cjk_factor: f32,
    /// Tokens per Latin character (default: 0.25, ~4 chars per token)
    pub latin_factor: f32,
    /// Tokens per ASCII punctuation character (default: 1.0)
    pub symbol_factor: f32,
    /// Tokens per ASCII whitespace character (default: 0.2)
    pub whitespace_factor: f32,
    /// Tokens per other Unicode character (default: 1.0)
    pub other_unicode_factor: f32,
    /// Fixed overhead per message (default: 4)
    pub message_overhead: u32,
    /// Fixed overhead per tool declaration (default: 0)
    pub tool_overhead: u32,
    /// Pixels per token for base64 images (default: 750.0)
    pub image_pixels_per_token: f32,
    /// Fixed overhead per base64 image (default: 200)
    pub image_base_tokens: u32,
    /// Fixed estimate per remote image (default: 170)
    pub remote_image_tokens: u32,
    /// Fixed overhead per audio/file attachment (default: 200)
    pub attachment_overhead: u32,
    /// Resolved local tokenizer; `None` keeps the coefficient heuristic.
    tokenizer: Option<Arc<dyn Tokenizer>>,
}

impl Default for TokenEstimator {
    fn default() -> Self {
        Self {
            cjk_factor: 1.0,
            latin_factor: 0.25,
            symbol_factor: SYMBOL_FACTOR,
            whitespace_factor: WHITESPACE_FACTOR,
            other_unicode_factor: 1.0,
            message_overhead: MESSAGE_OVERHEAD_TOKENS,
            tool_overhead: 0,
            image_pixels_per_token: 750.0,
            image_base_tokens: 200,
            remote_image_tokens: 170,
            attachment_overhead: 200,
            tokenizer: None,
        }
    }
}

impl TokenEstimator {
    /// Create a new token estimator with custom CJK and Latin factors.
    ///
    /// Remaining dimensions keep their defaults.
    ///
    /// # Example
    ///
    /// ```
    /// use llm_suite_token::estimation::TokenEstimator;
    ///
    /// let estimator = TokenEstimator::new(0.8, 0.3);
    /// ```
    pub const fn new(cjk_factor: f32, latin_factor: f32) -> Self {
        Self {
            cjk_factor,
            latin_factor,
            symbol_factor: SYMBOL_FACTOR,
            whitespace_factor: WHITESPACE_FACTOR,
            other_unicode_factor: 1.0,
            message_overhead: MESSAGE_OVERHEAD_TOKENS,
            tool_overhead: 0,
            image_pixels_per_token: 750.0,
            image_base_tokens: 200,
            remote_image_tokens: 170,
            attachment_overhead: 200,
            tokenizer: None,
        }
    }

    /// Merge optional profile/request overrides over the built-in defaults.
    ///
    /// A configured tokenizer is resolved here. Resolution failures degrade
    /// to the coefficient heuristic and are logged once by the resolver.
    pub fn from_config(config: &llm_suite_types::llm::TokenEstimationConfig) -> Self {
        let defaults = Self::default();
        Self {
            cjk_factor: config.cjk_factor.unwrap_or(defaults.cjk_factor),
            latin_factor: config.latin_factor.unwrap_or(defaults.latin_factor),
            symbol_factor: config.symbol_factor.unwrap_or(defaults.symbol_factor),
            whitespace_factor: config
                .whitespace_factor
                .unwrap_or(defaults.whitespace_factor),
            other_unicode_factor: config
                .other_unicode_factor
                .unwrap_or(defaults.other_unicode_factor),
            message_overhead: config.message_overhead.unwrap_or(defaults.message_overhead),
            tool_overhead: config.tool_overhead.unwrap_or(defaults.tool_overhead),
            image_pixels_per_token: config
                .image_pixels_per_token
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(defaults.image_pixels_per_token),
            image_base_tokens: config
                .image_base_tokens
                .unwrap_or(defaults.image_base_tokens),
            remote_image_tokens: config
                .remote_image_tokens
                .unwrap_or(defaults.remote_image_tokens),
            attachment_overhead: config
                .attachment_overhead
                .unwrap_or(defaults.attachment_overhead),
            tokenizer: crate::tokenizer::resolve_tokenizer(config.tokenizer.as_ref()),
        }
    }

    /// Diagnostic id of the resolved local tokenizer, if any.
    pub fn tokenizer_id(&self) -> Option<&str> {
        self.tokenizer.as_ref().map(|tokenizer| tokenizer.id())
    }

    /// Estimate token count for text using default factors
    ///
    /// # Example
    ///
    /// ```
    /// use llm_suite_token::estimation::TokenEstimator;
    ///
    /// let tokens = TokenEstimator::estimate("Hello world");
    /// ```
    pub fn estimate(text: &str) -> usize {
        match global_token_estimator() {
            Some(estimator) => estimator.estimate_with_config(text),
            None => DEFAULT_ESTIMATOR.estimate_with_config(text),
        }
    }

    /// Estimate token count for text with this estimator's configuration
    ///
    /// Uses a resolved local tokenizer when available; otherwise falls back
    /// to the coefficient heuristic. The heuristic fast path handles
    /// ASCII-only text without per-character work.
    pub fn estimate_with_config(&self, text: &str) -> usize {
        match &self.tokenizer {
            Some(tokenizer) => tokenizer.encode_len(text),
            None => self.estimate_heuristic(text),
        }
    }

    /// Token end offsets from the resolved tokenizer, when it can
    /// produce them faithfully. `None` means the caller should use
    /// coefficient weights instead.
    pub fn token_ends(&self, text: &str) -> Option<Vec<usize>> {
        self.tokenizer
            .as_ref()
            .and_then(|tokenizer| tokenizer.encode_token_ends(text))
    }

    /// Coefficient-based estimate, ignoring any resolved tokenizer.
    pub fn estimate_heuristic(&self, text: &str) -> usize {
        let bytes = text.as_bytes();

        // Fast path: ASCII-only text
        if text.is_ascii() {
            let ascii_ws =
                count_byte(bytes, b' ') + count_byte(bytes, b'\t') + count_byte(bytes, b'\n');
            let non_ws = text.len() - ascii_ws;
            let symbols = bytes.iter().filter(|&&b| b.is_ascii_punctuation()).count();
            let letters = non_ws - symbols;
            let tokens = letters as f32 * self.latin_factor
                + symbols as f32 * self.symbol_factor
                + ascii_ws as f32 * self.whitespace_factor;
            return tokens.round() as usize;
        }

        let mut count = 0.0f32;

        // Count ASCII whitespace quickly
        let ascii_ws =
            count_byte(bytes, b' ') + count_byte(bytes, b'\t') + count_byte(bytes, b'\n');
        count += ascii_ws as f32 * self.whitespace_factor;

        // Process each character
        for ch in text.chars() {
            if ch.is_ascii_whitespace() || ch.is_ascii_control() {
                continue;
            }

            if Self::is_cjk(ch) {
                count += self.cjk_factor;
            } else if ch.is_ascii_punctuation() {
                // Symbols are tokenized separately from identifiers
                count += self.symbol_factor;
            } else if ch.is_ascii() {
                count += self.latin_factor;
            } else {
                count += self.other_unicode_factor;
            }
        }

        count.round() as usize
    }

    /// Estimate tokens for text (instance method)
    ///
    /// Convenience method that delegates to estimate_with_config.
    pub fn estimate_text(&self, text: &str) -> usize {
        self.estimate_with_config(text)
    }

    /// Check if character is CJK (Chinese, Japanese, Korean)
    #[inline]
    pub fn is_cjk(ch: char) -> bool {
        let code = ch as u32;
        // CJK Unified Ideographs
        (0x4E00..=0x9FFF).contains(&code)
            || (0x3400..=0x4DBF).contains(&code)
            || (0x20000..=0x2A6DF).contains(&code)
            // Hiragana & Katakana
            || (0x3040..=0x309F).contains(&code)
            || (0x30A0..=0x30FF).contains(&code)
            // Hangul (Korean)
            || (0xAC00..=0xD7AF).contains(&code)
            || (0x1100..=0x11FF).contains(&code)
            || (0x3130..=0x318F).contains(&code)
    }

    /// Find split point that fits within token limit
    ///
    /// Returns the byte offset where to split. The offset always advances by
    /// whole chars, so the result is guaranteed to be a char boundary.
    pub fn find_split_point(&self, text: &str, max_tokens: usize) -> usize {
        // With a resolved tokenizer, split at a token boundary so the
        // prefix encodes to at most `max_tokens` real tokens; without
        // usable ends the coefficient walk below applies.
        if let Some(ends) = self.token_ends(text) {
            if max_tokens == 0 {
                return 0;
            }
            if ends.len() <= max_tokens {
                return text.len();
            }
            return floor_char_boundary(text, ends[max_tokens - 1]);
        }

        let mut bytes = 0;
        let mut tokens = 0.0f32;
        let mut last_break = 0; // byte index of last safe split (newline/space)

        for ch in text.chars() {
            let ch_bytes = ch.len_utf8();
            let ch_tokens = if Self::is_cjk(ch) {
                self.cjk_factor
            } else if ch.is_ascii_punctuation() {
                self.symbol_factor
            } else if ch.is_ascii() && !ch.is_ascii_whitespace() && !ch.is_ascii_control() {
                self.latin_factor
            } else if ch.is_ascii_whitespace() {
                self.whitespace_factor
            } else {
                self.other_unicode_factor
            };

            if tokens + ch_tokens > max_tokens as f32 {
                // If we have a previous safe break, split there; otherwise split at current byte offset
                let split = if last_break > 0 { last_break } else { bytes };
                // Both `last_break` and `bytes` advance by whole chars, so this
                // holds in practice; floor keeps release builds safe if the
                // invariant is ever broken by future edits.
                let split = floor_char_boundary(text, split);
                return split;
            }

            tokens += ch_tokens;
            bytes += ch_bytes;

            // Record safe split positions (after newline or space)
            if ch == '\n' || ch == ' ' {
                last_break = bytes;
            }
        }

        debug_assert!(text.is_char_boundary(text.len()));
        text.len()
    }
}

/// Floor a byte index down to the nearest UTF-8 char boundary.
///
/// Mirrors the host-side `cce_utils::floor_char_boundary` semantics: llm-suite
/// stays free of core dependencies, so the same floor is kept locally.
#[inline]
fn floor_char_boundary(text: &str, position: usize) -> usize {
    let mut position = position.min(text.len());
    while position > 0 && !text.is_char_boundary(position) {
        position -= 1;
    }
    position
}

/// Count occurrences of a byte in a slice
#[inline]
fn count_byte(bytes: &[u8], target: u8) -> usize {
    bytes.iter().filter(|&&b| b == target).count()
}

/// Global default estimator
static DEFAULT_ESTIMATOR: TokenEstimator = TokenEstimator::new(1.0, 0.25);

/// Process-wide estimator override installed by the host at assembly
/// time (for example from the embedding model's configured tokenizer).
/// When present, [`estimate_tokens`] counts with it instead of the
/// built-in heuristic defaults; absent, behavior is unchanged.
static GLOBAL_TOKEN_ESTIMATOR: OnceLock<RwLock<Option<TokenEstimator>>> = OnceLock::new();

fn global_slot() -> &'static RwLock<Option<TokenEstimator>> {
    GLOBAL_TOKEN_ESTIMATOR.get_or_init(|| RwLock::new(None))
}

/// Install (or replace) the process-wide estimator override.
pub fn set_global_token_estimator(estimator: TokenEstimator) {
    let mut guard = global_slot()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(estimator);
}

/// Remove the process-wide estimator override.
///
/// Assembly calls this when the new configuration carries no token
/// estimation settings, so a previously installed estimator from an
/// earlier model cannot leak into later counting.
pub fn clear_global_token_estimator() {
    let mut guard = global_slot()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = None;
}

/// The installed process-wide estimator override, if any.
pub fn global_token_estimator() -> Option<TokenEstimator> {
    global_slot()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Estimate tokens using default estimator
///
/// This is the primary function for token estimation.
pub fn estimate_tokens(text: &str) -> usize {
    TokenEstimator::estimate(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_estimator_override_roundtrips() {
        // Installing a default-equivalent estimator keeps counts identical
        // while proving the override slot is consulted.
        set_global_token_estimator(TokenEstimator::from_config(
            &llm_suite_types::llm::TokenEstimationConfig::default(),
        ));
        assert!(global_token_estimator().is_some());
        assert_eq!(estimate_tokens("Hello World"), 3);
        clear_global_token_estimator();
        assert!(global_token_estimator().is_none());
        assert_eq!(estimate_tokens("Hello World"), 3);
    }

    #[cfg(feature = "tokenizer-tiktoken")]
    #[test]
    fn test_tokenizer_estimator_counts_and_splits_exactly() {
        use llm_suite_types::llm::{TiktokenEncoding, TokenizerKind, TokenizerSpec};
        let estimator = TokenEstimator::from_config(
            &llm_suite_types::llm::TokenEstimationConfig {
                tokenizer: Some(TokenizerSpec {
                    kind: TokenizerKind::Tiktoken,
                    encoding: Some(TiktokenEncoding::O200kBase),
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        assert_eq!(estimator.tokenizer_id(), Some("tiktoken:o200k_base"));
        let text = "fn handle_request(input: &str) -> Result<String, Error> { parse(input) }";
        let total = estimator.estimate_text(text);
        let ends = estimator.token_ends(text).expect("token ends");
        assert_eq!(ends.len(), total);
        for budget in [1usize, 3, 7] {
            let split = estimator.find_split_point(text, budget);
            assert!(
                estimator.estimate_text(&text[..split]) <= budget,
                "split at {split} must fit budget {budget}"
            );
            assert!(text.is_char_boundary(split));
        }
    }

    #[test]
    fn test_empty_text() {
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn test_ascii_text() {
        let text = "Hello World";
        let tokens = estimate_tokens(text);
        // 9 letters * 0.25 + 2 whitespace * 0.2 = 2.65 -> 3
        assert_eq!(tokens, 3, "tokens: {}", tokens);
    }

    #[test]
    fn test_cjk_text() {
        let text = "你好，世界！";
        let tokens = estimate_tokens(text);
        // 4 CJK chars = 4 + full-width punctuation "，！" 2 (non-ASCII) = 6
        assert_eq!(tokens, 6, "tokens: {}", tokens);
    }

    #[test]
    fn test_mixed_text() {
        let text = "Hello 世界";
        let tokens = estimate_tokens(text);
        // "Hello" 5 * 0.25 = 1.25 + 1 ws * 0.2 + 2 CJK = 2 -> 3.45 -> 3
        assert_eq!(tokens, 3, "tokens: {}", tokens);
    }

    #[test]
    fn test_whitespace() {
        let text = "Hello   World";
        let tokens = estimate_tokens(text);
        // 9 letters * 0.25 = 2.25 + 3 ws * 0.2 = 0.6 -> 2.85 -> 3
        assert_eq!(tokens, 3, "tokens: {}", tokens);
    }

    #[test]
    fn test_long_ascii() {
        let text = "The quick brown fox jumps over the lazy dog";
        let tokens = estimate_tokens(text);
        // ~35 letters * 0.25 + 8 spaces * 0.2 ~= 10
        assert!((10..=16).contains(&tokens), "tokens: {}", tokens);
    }

    #[test]
    fn test_japanese() {
        let text = "こんにちは世界";
        let tokens = estimate_tokens(text);
        // 5 hiragana + 2 kanji = 7 tokens
        assert_eq!(tokens, 7, "tokens: {}", tokens);
    }

    #[test]
    fn test_korean() {
        let text = "안녕하세요";
        let tokens = estimate_tokens(text);
        // 5 hangul chars = 5 tokens
        assert_eq!(tokens, 5, "tokens: {}", tokens);
    }

    #[test]
    fn test_custom_estimator() {
        // Test with custom factors for different tokenization behavior
        let estimator = TokenEstimator::new(0.8, 0.3);

        let text = "Hello";
        let tokens = estimator.estimate_with_config(text);
        // 5 ASCII chars * 0.3 = 1.5 -> rounded to 2 tokens
        assert_eq!(tokens, 2, "tokens: {}", tokens);

        let text = "How are you?";
        let tokens = estimator.estimate_with_config(text);
        // 9 letters * 0.3 = 2.7 + "?" 1.0 + 2 ws * 0.2 = 4.1 -> 4
        assert_eq!(tokens, 4, "tokens: {}", tokens);
    }

    #[test]
    fn test_custom_estimator_ascii_fast_path() {
        // Test that ASCII fast path respects latin_factor
        let estimator = TokenEstimator::new(1.0, 0.2); // 5 chars per token

        let text = "ABCDEFGHIJ"; // 10 chars
        let tokens = estimator.estimate_with_config(text);
        // 10 chars / 5 = 2 tokens
        assert_eq!(tokens, 2, "tokens: {}", tokens);
    }

    #[test]
    fn test_default_estimator_consistency() {
        // Ensure default estimator matches estimate_tokens function
        let text = "Hello World 123";
        let estimator = TokenEstimator::default();
        assert_eq!(estimator.estimate_text(text), estimate_tokens(text));
    }

    #[test]
    fn test_ascii_symbols_counted_separately() {
        let text = "fn foo() -> u32";
        let tokens = estimate_tokens(text);
        // letters: "fnfoou32" = 8 * 0.25 = 2.0
        // symbols: "()->" = 4 * 1.0 = 4.0
        // whitespace: 3 * 0.2 = 0.6
        // total 6.6 -> 7
        assert_eq!(tokens, 7, "tokens: {}", tokens);
    }

    #[test]
    fn test_symbol_estimation_matches_find_split_point() {
        // Symbol-heavy text must be estimated consistently by the splitter
        let text = "map(|x| x + 1) -> Result<(), Error>";
        let estimator = TokenEstimator::default();
        let total = estimator.estimate_text(text);
        let split = estimator.find_split_point(text, total);
        // Split point must never exceed the requested budget (float accumulation
        // may stop a few bytes early at the exact boundary, never late).
        assert!(
            estimator.estimate_text(&text[..split]) <= total,
            "split text ({}) must fit within budget {}",
            estimator.estimate_text(&text[..split]),
            total
        );
        assert!(split > 0, "split point must be non-empty");
    }

    #[test]
    fn test_find_split_point() {
        let text = "This is a test string that is longer than the limit.";
        let split = TokenEstimator::default().find_split_point(text, 5);
        assert!(split < text.len());
        assert!(split > 0);
    }

    #[test]
    fn test_find_split_point_cjk() {
        let text = "这是一个用于测试分段的较长的中文字符串内容";
        let split = TokenEstimator::default().find_split_point(text, 8);
        assert!(split < text.len());
        assert!(split > 0);
        assert!(
            TokenEstimator::default().estimate_text(&text[..split]) <= 8,
            "split text must fit within budget"
        );
    }
}
