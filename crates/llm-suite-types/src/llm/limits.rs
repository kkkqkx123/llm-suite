use crate::message::{Message, MessageContent, MessageContentValue};

/// Admission limits for one LLM request.
///
/// These guard the request before encoding, not the provider behavior after
/// it. Oversized images are rejected instead of silently downscaled; callers
/// resize before sending. Counts cover image blocks only, matching the Pi
/// `inputLimits.images` semantics; byte size covers the serialized messages
/// plus tool declarations as a pre-codec approximation.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LlmRequestLimits {
    /// Maximum serialized size of messages plus tool declarations in bytes.
    pub max_request_bytes: Option<u64>,
    /// Maximum image blocks accepted in one message.
    pub max_images_per_message: Option<u32>,
    /// Maximum image blocks accepted across one request.
    pub max_images_per_request: Option<u32>,
}

/// Enforce admission limits against the effective request. Returns the first
/// violation; callers map it onto their own error surface.
pub fn check_request_limits(
    limits: &LlmRequestLimits,
    messages: &[Message],
    tools: &Option<Vec<crate::tool::Tool>>,
) -> Result<(), String> {
    if let Some(max_bytes) = limits.max_request_bytes {
        let size = request_body_size(messages, tools)
            .map_err(|e| format!("failed to size request for 'request_limits': {e}"))?;
        if size > max_bytes {
            return Err(format!(
                "request size {size} bytes exceeds 'request_limits.max_request_bytes' ({max_bytes})"
            ));
        }
    }
    if limits.max_images_per_message.is_some() || limits.max_images_per_request.is_some() {
        let mut total: u32 = 0;
        for (index, message) in messages.iter().enumerate() {
            let count = message_image_count(message);
            if let Some(max_per_message) = limits.max_images_per_message {
                if count > max_per_message {
                    return Err(format!(
                        "message {index} carries {count} images, exceeding 'request_limits.max_images_per_message' ({max_per_message})"
                    ));
                }
            }
            total = total.saturating_add(count);
        }
        if let Some(max_per_request) = limits.max_images_per_request {
            if total > max_per_request {
                return Err(format!(
                    "request carries {total} images, exceeding 'request_limits.max_images_per_request' ({max_per_request})"
                ));
            }
        }
    }
    Ok(())
}

fn message_image_count(message: &Message) -> u32 {
    match &message.content {
        MessageContentValue::Text(_) => 0,
        MessageContentValue::Rich(blocks) => blocks
            .iter()
            .filter(|block| matches!(block, MessageContent::ImageUrl { .. }))
            .count() as u32,
    }
}

fn request_body_size(
    messages: &[Message],
    tools: &Option<Vec<crate::tool::Tool>>,
) -> Result<u64, serde_json::Error> {
    let body = serde_json::json!({
        "messages": messages,
        "tools": tools,
    });
    serde_json::to_string(&body).map(|rendered| rendered.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_round_trip_through_serde() {
        let limits = LlmRequestLimits {
            max_request_bytes: Some(1024),
            max_images_per_message: Some(2),
            max_images_per_request: Some(4),
        };
        let value = serde_json::to_value(&limits).expect("limits serialize");
        let parsed: LlmRequestLimits =
            serde_json::from_value(value).expect("limits parse");
        assert_eq!(parsed, limits);
    }
}
