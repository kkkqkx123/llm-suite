use serde::{Deserialize, Serialize};

use super::generation::LlmMaxTokenField;

/// How a codec carries an image that a tool returned inside its result.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultImages {
    /// Lift the image into a `user` message that follows the tool message.
    ///
    /// Chat Completions has no image part on a `tool` message, but every
    /// OpenAI-compatible endpoint accepts one in the next `user` turn, so the
    /// observation survives without changing the tool-result protocol.
    #[default]
    FollowupUser,
    /// Keep tool messages text-only and tell the model that the image was
    /// withheld. The escape hatch for endpoints that reject images outright.
    TextOnly,
}

/// Narrow compatibility surface a codec actually branches on.
///
/// Every field is `Option`: `None` means "no opinion, use the codec
/// default". An explicit `Some` on the profile wins over the definition,
/// New fields must be added
/// only together with a codec branch that reads them; dead metadata is
/// rejected. Current consumers: `supports_developer_role` (OpenAI Chat
/// message roles), `supports_mid_convo_system_messages` (OpenAI Chat system
/// placement), `supports_long_cache_retention` (Anthropic cache ttl),
/// `supports_cache_control_on_tools` (Anthropic tool breakpoints),
/// `max_tokens_field` (OpenAI Chat output-limit field via generation; the
/// per-request generation value wins over this profile-wide default),
/// `tool_result_images` (OpenAI Chat tool-result images).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ProviderCompat {
    /// Whether the OpenAI Chat wire format may send the `developer` role.
    /// Older gateways only know `system`; when `Some(false)` callers keep
    /// sending `system`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_developer_role: Option<bool>,
    /// Whether system messages may appear mid-conversation (after the
    /// first turn) instead of leading the history only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_mid_convo_system_messages: Option<bool>,
    /// Whether a long (1h) prompt-cache TTL is accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_long_cache_retention: Option<bool>,
    /// Whether `cache_control` is accepted on tool declarations. Some
    /// Anthropic-compatible gateways only accept breakpoints on system and
    /// message content; `Some(false)` keeps tools uncached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_cache_control_on_tools: Option<bool>,
    /// Wire field used for the OpenAI Chat output limit. Falls back to
    /// the per-request `max_token_field` in `LlmGenerationParams` when
    /// set; compat only supplies the profile-wide default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_field: Option<LlmMaxTokenField>,
    /// How the OpenAI Chat codec delivers an image that a tool returned.
    /// `None` follows the default (lift it into a following `user` message).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_result_images: Option<ToolResultImages>,
}

impl ProviderCompat {
    /// Overlay `over` on top of `self`: `Some` values in `over` win.
    pub fn merge_over(&mut self, over: &ProviderCompat) {
        if over.supports_developer_role.is_some() {
            self.supports_developer_role = over.supports_developer_role;
        }
        if over.supports_mid_convo_system_messages.is_some() {
            self.supports_mid_convo_system_messages = over.supports_mid_convo_system_messages;
        }
        if over.supports_long_cache_retention.is_some() {
            self.supports_long_cache_retention = over.supports_long_cache_retention;
        }
        if over.supports_cache_control_on_tools.is_some() {
            self.supports_cache_control_on_tools = over.supports_cache_control_on_tools;
        }
        if over.max_tokens_field.is_some() {
            self.max_tokens_field = over.max_tokens_field;
        }
        if over.tool_result_images.is_some() {
            self.tool_result_images = over.tool_result_images;
        }
    }

    /// True when no compat opinion is expressed at all.
    pub fn is_empty(&self) -> bool {
        self.supports_developer_role.is_none()
            && self.supports_mid_convo_system_messages.is_none()
            && self.supports_long_cache_retention.is_none()
            && self.supports_cache_control_on_tools.is_none()
            && self.max_tokens_field.is_none()
            && self.tool_result_images.is_none()
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_by_default() {
        assert!(ProviderCompat::default().is_empty());
    }

    #[test]
    fn merge_prefers_overlay() {
        let mut base = ProviderCompat {
            supports_developer_role: Some(false),
            max_tokens_field: Some(LlmMaxTokenField::MaxCompletionTokens),
            ..Default::default()
        };
        let over = ProviderCompat {
            supports_developer_role: Some(true),
            ..Default::default()
        };
        base.merge_over(&over);
        assert_eq!(base.supports_developer_role, Some(true));
        assert_eq!(
            base.max_tokens_field,
            Some(LlmMaxTokenField::MaxCompletionTokens)
        );
    }

    #[test]
    fn tool_result_images_default_to_a_followup_message() {
        assert_eq!(
            ProviderCompat::default().tool_result_images,
            None,
            "an absent opinion is not an opinion"
        );
        assert_eq!(ToolResultImages::default(), ToolResultImages::FollowupUser);
    }

    #[test]
    fn merge_keeps_the_overlay_tool_result_images() {
        let mut base = ProviderCompat {
            tool_result_images: Some(ToolResultImages::TextOnly),
            ..Default::default()
        };
        assert!(!base.is_empty());
        let over = ProviderCompat {
            tool_result_images: Some(ToolResultImages::FollowupUser),
            ..Default::default()
        };
        base.merge_over(&over);
        assert_eq!(
            base.tool_result_images,
            Some(ToolResultImages::FollowupUser)
        );
    }

}
