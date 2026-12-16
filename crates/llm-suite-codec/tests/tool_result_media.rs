//! Whether a tool result that carries a screenshot still reaches the model.
//!
//! Computer-use tools answer with a screenshot plus a text summary. The
//! framework keeps both in `ToolResultContent::blocks`, but a codec may not be
//! able to carry an image inside a tool result. Dropping it silently turns a
//! desktop agent blind while every layer reports success, so each codec has to
//! either forward the image or say that it did not.

use llm_suite_codec::{
    AnthropicCodec, GeminiNativeCodec, LlmCodec, OpenaiChatCodec, OpenaiResponseCodec,
};
use llm_suite_types::llm::{LlmFormat, LlmProfile, LlmRequest, ProviderCompat, ToolResultImages};
use llm_suite_types::message::{
    ImageUrlContent, LlmFunctionCall, LlmToolCall, Message, MessageContent, MessageContentValue,
    MessageRole, ToolResultContent,
};
use std::sync::Arc;

/// 1x1 PNG, standing in for the driver's screenshot.
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AH/\
                   nhLzAwAAAABJRU5ErkJggg==";

/// The sentence a codec uses when it withholds media. Asserting on it is what
/// separates "told the model" from "dropped it silently".
const WITHHELD: &str = "was not delivered";

fn profile(format: LlmFormat, model: &str) -> LlmProfile {
    LlmProfile {
        ws: None,
        id: "p1".to_string(),
        name: "test".to_string(),
        format,
        provider_id: None,
        model: model.to_string(),
        supported_thinking_levels: Vec::new(),
        api_key: Some("sk-test".to_string()),
        base_url: None,
        parameters: None,
        generation: None,
        timeout: None,
        max_retries: None,
        retry_delay: None,
        headers: None,
        metadata: None,
        tool_call_protocol: None,
        auth_type: None,
        custom_headers: None,
        custom_body: None,
        custom_body_enabled: None,
        query_params: None,
        stream_options: None,
        prompt_caching: None,
        token_estimation: None,
        context_window_size: None,
        max_output_tokens: None,
        proxy: None,
        no_proxy: None,
        circuit_breaker: None,
        auth: None,
        compat: None,
        identity: None,
        transport: None,
        env: None,
    }
}

fn text(role: MessageRole, body: &str) -> Message {
    Message {
        id: llm_suite_types::Id::new(),
        role,
        content: MessageContentValue::Text(body.to_string()),
        timestamp: 0,
        tool_call_id: None,
        tool_name: None,
        tool_calls: None,
        thinking: None,
        thinking_signature: None,
        metadata: None,
    }
}

fn screenshot_block() -> MessageContent {
    MessageContent::ImageUrl {
        image_url: ImageUrlContent {
            url: format!("data:image/png;base64,{PNG}"),
            file_id: None,
            detail: None,
        },
    }
}

/// One screenshot-returning tool call, shaped the way the computer adapter
/// builds it. `blocks` and `content` vary per case so the empty-body path is
/// covered too.
fn request(blocks: Vec<MessageContent>, content: &str) -> LlmRequest {
    let mut assistant = text(MessageRole::Assistant, "");
    assistant.tool_calls = Some(vec![LlmToolCall {
        id: "call_1".to_string(),
        r#type: "function".to_string(),
        call_id: Some("call_1".to_string()),
        function: LlmFunctionCall {
            name: "get_desktop_state".to_string(),
            arguments: "{}".to_string(),
        },
        thought_signature: None,
    }]);

    let mut result = text(MessageRole::Tool, "");
    result.tool_call_id = Some("call_1".to_string());
    result.content = MessageContentValue::Rich(vec![MessageContent::ToolResult {
        tool_result: ToolResultContent {
            tool_use_id: "call_1".to_string(),
            content: content.to_string(),
            blocks: Some(blocks),
            is_error: None,
        },
    }]);

    let mut built = base_request();
    built.messages = vec![
        text(MessageRole::System, "You drive a desktop"),
        text(MessageRole::User, "what is on screen?"),
        assistant,
        result,
    ];
    built
}

fn base_request() -> LlmRequest {
    LlmRequest {
        conversation: None,
        profile_id: "p1".to_string(),
        messages: Vec::new(),
        parameters: None,
        generation: None,
        tools: None,
        tool_call_protocol: None,
        locked_tool_call_protocol: None,
        violation_policy: None,
        execution_id: None,
        stream: None,
        dead_loop_detection: None,
        protocol_auto_converted: None,
        timeout_ms: None,
        prompt_caching: None,
        token_estimation: None,
        cached_content: None,
        max_retries: None,
        retry_delay_ms: None,
        extra_headers: None,
    }
}

fn body_of(
    codec: &Arc<dyn LlmCodec>,
    profile: &LlmProfile,
    request: &LlmRequest,
) -> serde_json::Value {
    let built = codec
        .build_request(request, profile)
        .expect("the request must build");
    serde_json::from_slice(built.body().expect("body").as_bytes().unwrap())
        .expect("the body must be JSON")
}

/// Every codec that is handed a screenshot must either forward it or admit
/// that it did not. Returns the wire body for further assertions.
fn assert_media_visible(
    name: &str,
    codec: &Arc<dyn LlmCodec>,
    profile: &LlmProfile,
    request: &LlmRequest,
) -> serde_json::Value {
    let body = body_of(codec, profile, request);
    let wire = body.to_string();
    let forwards_image = wire.contains("image_url")
        || wire.contains("inline_data")
        || wire.contains("inlineData")
        || wire.contains(PNG);
    let withheld = wire.contains(WITHHELD);
    assert!(
        forwards_image || withheld,
        "`{name}` neither forwarded the screenshot nor told the model it was withheld:\n{wire}"
    );
    body
}

fn cases() -> Vec<(&'static str, Arc<dyn LlmCodec>, LlmProfile)> {
    vec![
        (
            "openai_chat",
            Arc::new(OpenaiChatCodec::new()),
            profile(LlmFormat::OpenaiChat, "gpt-4o"),
        ),
        (
            "openai_response",
            Arc::new(OpenaiResponseCodec::new()),
            profile(LlmFormat::OpenaiResponse, "gpt-4o"),
        ),
        (
            "anthropic",
            Arc::new(AnthropicCodec::new()),
            profile(LlmFormat::Anthropic, "claude-sonnet"),
        ),
        (
            "gemini_native",
            Arc::new(GeminiNativeCodec::new()),
            profile(LlmFormat::GeminiNative, "gemini-2.5-pro"),
        ),
    ]
}

/// The shape the computer adapter really produces: a summary plus a picture.
#[test]
fn a_screenshot_in_a_tool_result_is_never_silently_dropped() {
    let request = request(
        vec![
            screenshot_block(),
            MessageContent::Text {
                text: "Desktop screenshot 1280x800".to_string(),
            },
        ],
        "",
    );
    for (name, codec, profile) in cases() {
        assert_media_visible(name, &codec, &profile, &request);
    }
}

/// A tool that answered with a picture and no words at all: the body the
/// codecs used to build from it was an empty string.
#[test]
fn an_image_only_result_never_degrades_to_an_empty_body() {
    let request = request(vec![screenshot_block()], "");
    for (name, codec, profile) in cases() {
        assert_media_visible(name, &codec, &profile, &request);
    }
}

/// Chat cannot put an image inside a `tool` message, so the picture arrives in
/// the `user` message that follows it, tied to the call by its position.
#[test]
fn the_chat_codec_lifts_the_screenshot_into_the_next_user_message() {
    let request = request(
        vec![
            screenshot_block(),
            MessageContent::Text {
                text: "Desktop screenshot 1280x800".to_string(),
            },
        ],
        "",
    );
    let profile = profile(LlmFormat::OpenaiChat, "gpt-4o");
    let codec: Arc<dyn LlmCodec> = Arc::new(OpenaiChatCodec::new());
    let body = assert_media_visible("openai_chat", &codec, &profile, &request);
    let messages = body["messages"].as_array().expect("messages");
    let tool_index = messages
        .iter()
        .position(|message| message["role"] == serde_json::json!("tool"))
        .expect("the tool message survives");
    assert_eq!(messages[tool_index]["tool_call_id"], "call_1");
    // The body of the tool message must not claim the image was withheld: the
    // very next message carries it.
    let tool_body = messages[tool_index]["content"].as_str().expect("text body");
    assert!(tool_body.contains("Desktop screenshot"), "{tool_body}");
    assert!(!tool_body.contains(WITHHELD), "{tool_body}");
    let followup = &messages[tool_index + 1];
    assert_eq!(followup["role"], serde_json::json!("user"));
    assert!(followup.to_string().contains("data:image/png;base64,"));
}

/// An endpoint that rejects images outright keeps a text-only tool message,
/// and the model is told what it is missing.
#[test]
fn a_text_only_profile_keeps_the_message_text_only_and_says_so() {
    let request = request(vec![screenshot_block()], "");
    let mut profile = profile(LlmFormat::OpenaiChat, "gpt-4o");
    profile.compat = Some(ProviderCompat {
        tool_result_images: Some(ToolResultImages::TextOnly),
        ..Default::default()
    });
    let codec: Arc<dyn LlmCodec> = Arc::new(OpenaiChatCodec::new());
    let body = assert_media_visible("openai_chat", &codec, &profile, &request);
    let wire = body.to_string();
    assert!(!wire.contains("image_url"), "{wire}");
    assert!(!wire.contains(PNG), "{wire}");
    assert!(wire.contains(WITHHELD), "{wire}");
}
