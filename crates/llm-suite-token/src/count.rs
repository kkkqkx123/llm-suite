//! Pure token estimation for LLM requests
//!
//! Estimation layer built on top of [`TokenEstimator`]: counts messages,
//! tools, and multimodal content. Transport-level counting (provider
//! count-tokens API first, estimation as fallback) lives in
//! `client::LlmClientImpl::count_tokens_inner`; this module never touches
//! HTTP clients or codecs.

use super::estimation::TokenEstimator;
use llm_suite_types::llm::{LlmRequest, TokenCountResult};
use llm_suite_types::message::{Message, MessageContent, MessageContentValue};

/// Estimate tokens for a single message with the built-in estimator.
pub fn estimate_message_tokens(msg: &Message) -> u32 {
    estimate_message_tokens_with(msg, &TokenEstimator::default())
}

/// Estimate tokens for a single message: content (text / rich blocks),
/// thinking, tool calls, plus the estimator's per-message overhead.
pub fn estimate_message_tokens_with(msg: &Message, estimator: &TokenEstimator) -> u32 {
    let mut total = 0u32;
    let tokens = |value: &str| estimator.estimate_with_config(value) as u32;

    match &msg.content {
        MessageContentValue::Text(text) => total += tokens(text),
        MessageContentValue::Rich(blocks) => {
            for block in blocks {
                total += match block {
                    MessageContent::Text { text } => tokens(text),
                    MessageContent::Thinking { thinking, .. } => tokens(thinking),
                    MessageContent::ToolUse { tool_use } => {
                        let json = serde_json::to_string(&tool_use.input).unwrap_or_default();
                        tokens(&json)
                    }
                    MessageContent::ToolResult { tool_result } => {
                        // The plain-text content of the result counts on
                        // its own; the rich blocks add the media they
                        // carry.
                        let mut total = tokens(&tool_result.content);
                        if let Some(blocks) = &tool_result.blocks {
                            for block in blocks {
                                total += match block {
                                    MessageContent::Text { text } => tokens(text),
                                    MessageContent::ImageUrl { image_url } => {
                                        estimate_image_tokens_with(&image_url.url, estimator)
                                    }
                                    _ => 0,
                                };
                            }
                        }
                        total
                    }
                    MessageContent::ImageUrl { image_url } => {
                        estimate_image_tokens_with(&image_url.url, estimator)
                    }
                    MessageContent::RedactedThinking { data } => tokens(data),
                    // Audio and file inputs are billed as their metadata
                    // plus a fixed per-item overhead; the payload itself is
                    // not text.
                    MessageContent::InputAudio { input_audio } => {
                        tokens(&input_audio.format) + estimator.attachment_overhead
                    }
                    // Generated speech: the transcript is text the model
                    // "wrote", so it counts; the audio itself is not tokens.
                    MessageContent::OutputAudio { audio } => match audio.transcript.as_deref() {
                        Some(transcript) => tokens(transcript),
                        None => tokens(&audio.format) + estimator.attachment_overhead,
                    },
                    MessageContent::FileInput { file } => match &file.source {
                        llm_suite_types::message::FileSource::Base64 { media_type, .. } => {
                            tokens(media_type) + estimator.attachment_overhead
                        }
                        llm_suite_types::message::FileSource::Url { url } => {
                            tokens(url) + estimator.attachment_overhead
                        }
                        llm_suite_types::message::FileSource::FileId { file_id } => {
                            tokens(file_id) + estimator.attachment_overhead
                        }
                        llm_suite_types::message::FileSource::Content { blocks } => blocks
                            .iter()
                            .map(|block| match block {
                                MessageContent::Text { text } => tokens(text),
                                MessageContent::ImageUrl { image_url } => {
                                    estimate_image_tokens_with(&image_url.url, estimator)
                                }
                                _ => 0,
                            })
                            .sum(),
                    },
                    // A native block is provider JSON; its size is what
                    // the provider charges for.
                    MessageContent::Native { payload, .. } => tokens(&payload.to_string()),
                };
            }
        }
    }

    if let Some(thinking) = &msg.thinking {
        total += tokens(thinking);
    }

    if let Some(tool_calls) = &msg.tool_calls {
        if let Ok(json) = serde_json::to_string(tool_calls) {
            total += tokens(&json);
        }
    }

    total + estimator.message_overhead
}

/// Estimate tokens for tool declarations alone (the per-request dynamic
/// overhead that never accumulates into a message-array ledger).
pub fn estimate_tool_declarations(tools: Option<&[llm_suite_types::tool::Tool]>) -> u32 {
    estimate_tool_declarations_with(tools, &TokenEstimator::default())
}

/// Estimate tokens for tool declarations with an explicit estimator.
pub fn estimate_tool_declarations_with(
    tools: Option<&[llm_suite_types::tool::Tool]>,
    estimator: &TokenEstimator,
) -> u32 {
    let mut total = 0u32;
    for tool in tools.unwrap_or_default() {
        total += estimator.estimate_with_config(&tool.name) as u32;
        total += estimator.estimate_with_config(&tool.description) as u32;
        if let Some(params) = &tool.parameters {
            if let Ok(json) = serde_json::to_string(params) {
                total += estimator.estimate_with_config(&json) as u32;
            }
        }
        total += estimator.tool_overhead;
    }
    total
}

/// Estimate tokens for a full LLM request: messages + tool declarations.
///
/// Uses the request-level `token_estimation` override when present, then
/// falls back to the built-in defaults. Hosts populate the override from the
/// selected profile so one model's tokenizer does not skew another's budget.
pub fn estimate_request_tokens(request: &LlmRequest) -> u32 {
    estimate_request_tokens_with(request, &estimator_for_request(request))
}

/// Estimate result plus the resolved tokenizer used for text counting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EstimateSummary {
    pub tokens: u32,
    /// `None` means the coefficient heuristic was used.
    pub tokenizer: Option<String>,
}

/// Detailed counterpart of [`estimate_request_tokens`].
///
/// The tokenizer id is intended for diagnostics and UI display, not for
/// billing. Provider usage remains the only billing source.
pub fn estimate_request_tokens_detailed(request: &LlmRequest) -> EstimateSummary {
    let estimator = estimator_for_request(request);
    EstimateSummary {
        tokens: estimate_request_tokens_with(request, &estimator),
        tokenizer: estimator.tokenizer_id().map(str::to_string),
    }
}

/// Locally estimated token count for a request, marked with the layer
/// that produced it: the resolved tokenizer when one applies, otherwise
/// the coefficient heuristic. This is the single mapping from a detailed
/// estimate to a [`TokenCountResult`], so client fallback and test
/// doubles mark provenance identically.
pub fn estimate_request_token_count(request: &LlmRequest) -> TokenCountResult {
    let summary = estimate_request_tokens_detailed(request);
    TokenCountResult::local_estimated(summary.tokens, summary.tokenizer)
}

fn estimator_for_request(request: &LlmRequest) -> TokenEstimator {
    request
        .token_estimation
        .as_ref()
        .map(TokenEstimator::from_config)
        .unwrap_or_default()
}

/// Estimate tokens for a full LLM request with an explicit estimator.
pub fn estimate_request_tokens_with(request: &LlmRequest, estimator: &TokenEstimator) -> u32 {
    let mut total = 0u32;

    for msg in &request.messages {
        total += estimate_message_tokens_with(msg, estimator);
    }

    total += estimate_tool_declarations_with(request.tools.as_deref(), estimator);

    total
}

/// Estimate tokens for an image reference with the built-in estimator.
pub fn estimate_image_tokens(url_or_data_uri: &str) -> u32 {
    estimate_image_tokens_with(url_or_data_uri, &TokenEstimator::default())
}

/// Estimate tokens for an image reference.
///
/// Heuristic:
/// - data URI: derive pixel count from base64 length,
///   `ceil(pixels / image_pixels_per_token) + image_base_tokens`
/// - remote URL: the estimator's `remote_image_tokens`
pub fn estimate_image_tokens_with(url_or_data_uri: &str, estimator: &TokenEstimator) -> u32 {
    if let Some(rest) = url_or_data_uri.strip_prefix("data:") {
        let b64 = if let Some(semicolon) = rest.find(';') {
            rest[semicolon + 1..]
                .strip_prefix("base64,")
                .unwrap_or(&rest[semicolon + 1..])
        } else {
            rest
        };
        // Raw bytes ≈ 3/4 of base64 length; ~3 bytes per pixel (RGB)
        let bytes = b64.len() as f64 * 3.0 / 4.0;
        let pixels = bytes / 3.0;
        let pixels_per_token = estimator.image_pixels_per_token.max(f32::EPSILON) as f64;
        (pixels / pixels_per_token).ceil() as u32 + estimator.image_base_tokens
    } else {
        estimator.remote_image_tokens
    }
}

/// Estimate the token count of the current conversation messages.
pub fn estimate_messages(messages: &[Message]) -> u32 {
    estimate_messages_with(messages, &TokenEstimator::default())
}

/// Estimate the token count of messages with an explicit estimator.
pub fn estimate_messages_with(messages: &[Message], estimator: &TokenEstimator) -> u32 {
    messages
        .iter()
        .map(|message| estimate_message_tokens_with(message, estimator))
        .sum()
}

/// Estimator used by counting helpers.
pub fn default_estimator() -> TokenEstimator {
    TokenEstimator::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::TokenEstimationConfig;
    use llm_suite_types::message::{
        ImageUrlContent, Message, MessageContent, MessageContentValue, MessageRole,
        ToolResultContent,
    };

    fn text_message(role: MessageRole, text: &str) -> Message {
        Message {
            id: "id".to_string(),
            role,
            content: MessageContentValue::Text(text.to_string()),
            timestamp: 0,
            tool_call_id: None,
            tool_name: None,
            tool_calls: None,
            thinking: None,
            thinking_signature: None,
            metadata: None,
        }
    }

    #[test]
    fn test_estimate_simple_message() {
        let msg = text_message(MessageRole::User, "Hello");
        // 5 * 0.25 = 1.25 -> 1 + 4 overhead = 5
        assert_eq!(estimate_message_tokens(&msg), 5);
    }

    #[test]
    fn test_estimate_cjk_message() {
        let msg = text_message(MessageRole::User, "你好世界");
        // 4 CJK = 4 + 4 overhead = 8
        assert_eq!(estimate_message_tokens(&msg), 8);
    }

    #[test]
    fn test_estimate_message_with_thinking() {
        let mut msg = text_message(MessageRole::Assistant, "result");
        msg.thinking = Some("思考过程".to_string());
        // content "result" 6 * 0.25 = 1.5 -> 2 + thinking 4 CJK = 4 + 4 overhead = 10
        assert_eq!(estimate_message_tokens(&msg), 10);
    }

    #[test]
    fn test_estimate_message_with_tool_calls() {
        let mut msg = text_message(MessageRole::Assistant, "");
        msg.tool_calls = Some(vec![llm_suite_types::message::LlmToolCall {
            id: "call_1".to_string(),
            r#type: "function".to_string(),
            call_id: None,
            function: llm_suite_types::message::LlmFunctionCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city":"Beijing"}"#.to_string(),
            },
            thought_signature: None,
        }]);
        let total = estimate_message_tokens(&msg);
        // JSON estimate + 4 overhead; must be at least overhead
        assert!(total >= 4, "tokens: {}", total);
    }

    #[test]
    fn test_estimate_rich_content() {
        let msg = Message {
            id: "id".to_string(),
            role: MessageRole::User,
            content: MessageContentValue::Rich(vec![
                MessageContent::Text {
                    text: "look at this".to_string(),
                },
                MessageContent::ImageUrl {
                    image_url: ImageUrlContent {
                        url: "https://example.com/img.png".to_string(),
                        detail: None,
                        file_id: None,
                    },
                },
            ]),
            timestamp: 0,
            tool_call_id: None,
            tool_name: None,
            tool_calls: None,
            thinking: None,
            thinking_signature: None,
            metadata: None,
        };
        let total = estimate_message_tokens(&msg);
        // text ~3 + image 170 + 4 overhead
        assert!(total >= 170, "tokens: {}", total);
    }

    #[test]
    fn test_estimate_rich_tool_result() {
        let msg = Message {
            id: "id".to_string(),
            role: MessageRole::Tool,
            content: MessageContentValue::Rich(vec![MessageContent::ToolResult {
                tool_result: ToolResultContent {
                    tool_use_id: "call_1".to_string(),
                    content: "the weather is sunny".to_string(),
                    blocks: Some(vec![MessageContent::ImageUrl {
                        image_url: ImageUrlContent {
                            url: "https://example.com/img.png".to_string(),
                            detail: None,
                            file_id: None,
                        },
                    }]),
                    is_error: None,
                },
            }]),
            timestamp: 0,
            tool_call_id: None,
            tool_name: None,
            tool_calls: None,
            thinking: None,
            thinking_signature: None,
            metadata: None,
        };
        let total = estimate_message_tokens(&msg);
        assert!(
            total >= 170,
            "the image of the result must be counted: {total}"
        );
    }

    #[test]
    fn test_estimate_image_tokens_url() {
        assert_eq!(estimate_image_tokens("https://example.com/a.png"), 170);
    }

    #[test]
    fn test_estimate_image_tokens_data_uri() {
        // 900 pixels -> ceil(900/750) + 200 = 202
        // b64 length for 900*3 bytes = 2700 bytes -> ceil(2700/3)=900 px
        // base64 of 2700 bytes is 3600 chars
        let uri = format!("data:image/png;base64,{}", "A".repeat(3600));
        assert_eq!(estimate_image_tokens(&uri), 202);
    }

    #[test]
    fn test_estimate_request_tokens() {
        let req = LlmRequest {
            conversation: None,
            profile_id: "default".to_string(),
            messages: vec![
                text_message(MessageRole::System, "You are a helper"),
                text_message(MessageRole::User, "你好"),
            ],
            request_limits: None,
            generation: None,
            tools: None,
            tool_call_protocol: None,
            locked_tool_call_protocol: None,
            execution_id: None,
            stream: None,
            dead_loop_detection: None,
            timeout_ms: None,
            prompt_caching: None,
            token_estimation: None,
            cached_content: None,
            extra_headers: None,
        };
        // system: 13 letters * 0.25 + 3 spaces * 0.2 = 3.85 -> 4 + 4 = 8;
        // user: 2 + 4 = 6; total 14
        assert_eq!(estimate_request_tokens(&req), 14);
    }

    fn bare_request(messages: Vec<Message>) -> LlmRequest {
        LlmRequest {
            conversation: None,
            profile_id: "default".to_string(),
            messages,
            request_limits: None,
            generation: None,
            tools: None,
            tool_call_protocol: None,
            locked_tool_call_protocol: None,
            execution_id: None,
            stream: None,
            dead_loop_detection: None,
            timeout_ms: None,
            prompt_caching: None,
            token_estimation: None,
            cached_content: None,
            extra_headers: None,
        }
    }

    #[test]
    fn local_count_marks_the_heuristic_layer_without_a_tokenizer() {
        use llm_suite_types::llm::TokenCountSource;
        let req = bare_request(vec![text_message(MessageRole::User, "Hello")]);
        let counted = estimate_request_token_count(&req);
        assert_eq!(counted.source, TokenCountSource::LocalHeuristic);
        assert_eq!(counted.tokenizer_id, None);
        assert_eq!(counted.input_tokens, estimate_request_tokens(&req));
        assert_eq!(counted.raw, None);
    }

    #[cfg(feature = "tokenizer-tiktoken")]
    #[test]
    fn local_count_marks_the_tokenizer_layer_with_its_id() {
        use llm_suite_types::llm::{
            TiktokenEncoding, TokenCountSource, TokenizerKind, TokenizerSpec,
        };
        let mut req = bare_request(vec![text_message(MessageRole::User, "Hello, world!")]);
        req.token_estimation = Some(TokenEstimationConfig {
            tokenizer: Some(TokenizerSpec {
                kind: TokenizerKind::Tiktoken,
                encoding: Some(TiktokenEncoding::O200kBase),
                ..Default::default()
            }),
            ..Default::default()
        });
        let counted = estimate_request_token_count(&req);
        assert_eq!(counted.source, TokenCountSource::LocalTokenizer);
        assert_eq!(counted.tokenizer_id.as_deref(), Some("tiktoken:o200k_base"));
    }

    #[test]
    fn test_estimate_messages_empty() {
        assert_eq!(estimate_messages(&[]), 0);
    }

    #[test]
    fn custom_estimator_changes_message_cost() {
        let msg = text_message(MessageRole::User, "Hello");
        let estimator = TokenEstimator::from_config(&TokenEstimationConfig {
            latin_factor: Some(0.5),
            message_overhead: Some(10),
            ..Default::default()
        });
        // 5 * 0.5 = 2.5 -> 3, plus 10 overhead
        assert_eq!(estimate_message_tokens_with(&msg, &estimator), 13);
    }

    #[test]
    fn request_override_wins_over_defaults() {
        let mut req = LlmRequest {
            conversation: None,
            profile_id: "default".to_string(),
            messages: vec![
                text_message(MessageRole::System, "You are a helper"),
                text_message(MessageRole::User, "你好"),
            ],
            request_limits: None,
            generation: None,
            tools: None,
            tool_call_protocol: None,
            locked_tool_call_protocol: None,
            execution_id: None,
            stream: None,
            dead_loop_detection: None,
            timeout_ms: None,
            prompt_caching: None,
            token_estimation: None,
            cached_content: None,
            extra_headers: None,
        };
        let default = estimate_request_tokens(&req);
        req.token_estimation = Some(TokenEstimationConfig {
            message_overhead: Some(50),
            ..Default::default()
        });
        // Two messages gain 46 overhead tokens each.
        assert_eq!(estimate_request_tokens(&req), default + 92);
    }

    #[test]
    fn custom_image_and_attachment_coefficients() {
        let estimator = TokenEstimator::from_config(&TokenEstimationConfig {
            remote_image_tokens: Some(10),
            attachment_overhead: Some(7),
            ..Default::default()
        });
        assert_eq!(
            estimate_image_tokens_with("https://example.com/a.png", &estimator),
            10
        );
        let msg = Message {
            id: "id".to_string(),
            role: MessageRole::User,
            content: MessageContentValue::Rich(vec![MessageContent::InputAudio {
                input_audio: llm_suite_types::message::InputAudioContent {
                    data: "AAAA".to_string(),
                    format: "wav".to_string(),
                },
            }]),
            timestamp: 0,
            tool_call_id: None,
            tool_name: None,
            tool_calls: None,
            thinking: None,
            thinking_signature: None,
            metadata: None,
        };
        let total = estimate_message_tokens_with(&msg, &estimator);
        assert!(total >= 7, "attachment overhead must apply: {total}");
    }
}
