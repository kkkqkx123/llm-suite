//! Per-model token estimation overrides.
//!
//! Tokenizers differ by provider and model family: the same English, CJK,
//! code or JSON prefix can cost a different number of tokens. These optional
//! coefficients let a profile calibrate the estimator without changing the
//! global defaults. Absent fields keep the built-in values.

use serde::{Deserialize, Serialize};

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
}
