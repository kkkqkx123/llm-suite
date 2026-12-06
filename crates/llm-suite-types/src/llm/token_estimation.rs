//! Per-model token estimation overrides.
//!
//! Tokenizers differ by provider and model family: the same English, CJK,
//! code or JSON prefix can cost a different number of tokens. These optional
//! coefficients let a profile calibrate the estimator without changing the
//! global defaults. Absent fields keep the built-in values.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Local tokenizer backend selected for a profile.
///
/// `Auto` lets the host resolve a model-specific default at request assembly
/// time. `Heuristic` keeps the coefficient-based estimator. `Tiktoken` and
/// `Hf` select a concrete local tokenizer.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    #[default]
    Auto,
    Heuristic,
    Tiktoken,
    Hf,
}

impl TokenizerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Heuristic => "heuristic",
            Self::Tiktoken => "tiktoken",
            Self::Hf => "hf",
        }
    }
}

/// OpenAI BPE encoding supported by the local tiktoken backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TiktokenEncoding {
    O200kBase,
    Cl100kBase,
    P50kBase,
    P50kEdit,
    R50kBase,
}

impl TiktokenEncoding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::O200kBase => "o200k_base",
            Self::Cl100kBase => "cl100k_base",
            Self::P50kBase => "p50k_base",
            Self::P50kEdit => "p50k_edit",
            Self::R50kBase => "r50k_base",
        }
    }
}

/// Local tokenizer selection for one profile or request.
///
/// The spec is declarative: the estimator resolves it lazily and falls back
/// to the coefficient heuristic when the requested backend is unavailable.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenizerSpec {
    /// Backend selector. Defaults to `auto`.
    #[serde(default)]
    pub kind: TokenizerKind,
    /// Required for `kind = "tiktoken"`; the model default is used by `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<TiktokenEncoding>,
    /// Required for `kind = "hf"`; must be a local regular file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// Whether the HF tokenizer counts its own special tokens (default: false).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub add_special_tokens: Option<bool>,
}

impl TokenizerSpec {
    /// Reject combinations that cannot be resolved or that would silently
    /// ignore user intent.
    pub fn validate(&self) -> Result<(), String> {
        match self.kind {
            TokenizerKind::Tiktoken => {
                if self.encoding.is_none() {
                    return Err(
                        "tokenizer.encoding is required when kind = \"tiktoken\"".to_string()
                    );
                }
                if self.path.is_some() {
                    return Err("tokenizer.path is only valid when kind = \"hf\"".to_string());
                }
                if self.add_special_tokens.is_some() {
                    return Err(
                        "tokenizer.add_special_tokens is only valid when kind = \"hf\"".to_string(),
                    );
                }
            }
            TokenizerKind::Hf => {
                let Some(path) = self.path.as_ref() else {
                    return Err("tokenizer.path is required when kind = \"hf\"".to_string());
                };
                if path.as_os_str().is_empty() {
                    return Err("tokenizer.path must not be empty".to_string());
                }
                let display = path.to_string_lossy();
                if display.starts_with("http://") || display.starts_with("https://") {
                    return Err("tokenizer.path must be a local file, not a URL".to_string());
                }
                if self.encoding.is_some() {
                    return Err(
                        "tokenizer.encoding is only valid when kind = \"tiktoken\"".to_string()
                    );
                }
            }
            TokenizerKind::Auto | TokenizerKind::Heuristic => {
                if self.encoding.is_some() {
                    return Err(
                        "tokenizer.encoding is only valid when kind = \"tiktoken\"".to_string()
                    );
                }
                if self.path.is_some() {
                    return Err("tokenizer.path is only valid when kind = \"hf\"".to_string());
                }
                if self.add_special_tokens.is_some() {
                    return Err(
                        "tokenizer.add_special_tokens is only valid when kind = \"hf\"".to_string(),
                    );
                }
            }
        }
        Ok(())
    }
}

/// Optional token-estimation coefficients.
///
/// Every field is optional so a profile only overrides the dimensions that
/// were actually calibrated. Resolution order is request override, profile
/// override, then [`Default`] values in `llm-suite-token`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenEstimationConfig {
    /// Tokens per CJK character (default: 1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cjk_factor: Option<f32>,
    /// Tokens per ASCII letter or digit (default: 0.25).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latin_factor: Option<f32>,
    /// Tokens per ASCII punctuation character (default: 1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_factor: Option<f32>,
    /// Tokens per ASCII whitespace character (default: 0.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitespace_factor: Option<f32>,
    /// Tokens per non-CJK, non-ASCII character (default: 1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_unicode_factor: Option<f32>,
    /// Fixed overhead per message (default: 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_overhead: Option<u32>,
    /// Fixed overhead per tool declaration (default: 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_overhead: Option<u32>,
    /// Pixels per token for base64 images (default: 750.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_pixels_per_token: Option<f32>,
    /// Fixed overhead per base64 image (default: 200).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_base_tokens: Option<u32>,
    /// Fixed estimate per remote image (default: 170).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_image_tokens: Option<u32>,
    /// Fixed overhead per audio/file attachment (default: 200).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment_overhead: Option<u32>,
    /// Optional local tokenizer. When present and resolvable, text counting
    /// uses the real tokenizer; the coefficients above remain the fallback
    /// and still cover message, tool, image and attachment overhead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerSpec>,
}

impl TokenEstimationConfig {
    /// Reject values that would make the estimator non-deterministic or
    /// produce nonsensical costs. Called by profile validation.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("cjk_factor", self.cjk_factor),
            ("latin_factor", self.latin_factor),
            ("symbol_factor", self.symbol_factor),
            ("whitespace_factor", self.whitespace_factor),
            ("other_unicode_factor", self.other_unicode_factor),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value < 0.0 {
                    return Err(format!("{name} must be a finite non-negative number"));
                }
            }
        }
        if let Some(value) = self.image_pixels_per_token {
            if !value.is_finite() || value <= 0.0 {
                return Err("image_pixels_per_token must be a finite positive number".to_string());
            }
        }
        if let Some(tokenizer) = &self.tokenizer {
            tokenizer.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_coefficients() {
        let mut config = TokenEstimationConfig::default();
        assert!(config.validate().is_ok());

        config.latin_factor = Some(-0.1);
        assert!(config.validate().unwrap_err().contains("latin_factor"));

        config.latin_factor = Some(f32::NAN);
        assert!(config.validate().is_err());

        config = TokenEstimationConfig {
            image_pixels_per_token: Some(0.0),
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn validates_tokenizer_spec() {
        let mut config = TokenEstimationConfig::default();
        assert!(config.validate().is_ok());

        config.tokenizer = Some(TokenizerSpec {
            kind: TokenizerKind::Tiktoken,
            encoding: None,
            ..Default::default()
        });
        assert!(config.validate().unwrap_err().contains("encoding"));

        config.tokenizer = Some(TokenizerSpec {
            kind: TokenizerKind::Tiktoken,
            encoding: Some(TiktokenEncoding::O200kBase),
            ..Default::default()
        });
        assert!(config.validate().is_ok());

        config.tokenizer = Some(TokenizerSpec {
            kind: TokenizerKind::Hf,
            path: Some(PathBuf::from("https://example.com/tokenizer.json")),
            ..Default::default()
        });
        assert!(config.validate().unwrap_err().contains("local file"));

        config.tokenizer = Some(TokenizerSpec {
            kind: TokenizerKind::Hf,
            path: Some(PathBuf::from("/tmp/tokenizer.json")),
            add_special_tokens: Some(true),
            ..Default::default()
        });
        assert!(config.validate().is_ok());

        config.tokenizer = Some(TokenizerSpec {
            kind: TokenizerKind::Heuristic,
            encoding: Some(TiktokenEncoding::Cl100kBase),
            ..Default::default()
        });
        assert!(config.validate().unwrap_err().contains("encoding"));
    }
}
