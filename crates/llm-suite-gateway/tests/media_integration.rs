//! End-to-end media tests: gateway -> profile resolution -> provider ->
//! reqwest transport -> bare-TCP mock server (no network access).
//!
//! These cover the part of the media path that unit tests cannot: that a
//! registered profile really reaches the right endpoint, with the right auth
//! scheme and body shape, for all three capabilities that share `media.rs`.

use llm_suite_client::http_mock::{MockResponse, MockServer};
use llm_suite_gateway::LlmGateway;
use llm_suite_types::llm::{LlmFormat, LlmProfile};
use llm_suite_types::{AudioFormat, AudioInput};

fn media_profile(id: &str, format: LlmFormat, base_url: &str, model: &str) -> LlmProfile {
    LlmProfile {
        ws: None,
        id: id.to_string(),
        name: id.to_string(),
        format,
        provider_id: None,
        model: model.to_string(),
        supported_thinking_levels: Vec::new(),
        api_key: Some("test-key".to_string()),
        base_url: Some(base_url.to_string()),
        parameters: None,
        generation: None,
        timeout: None,
        max_retries: Some(0),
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

fn wav() -> AudioInput {
    AudioInput::bytes(
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00".to_vec(),
        AudioFormat::Wav,
    )
}

#[tokio::test]
async fn gateway_synthesizes_speech_from_a_profile() {
    let server = MockServer::spawn(|request| {
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/audio/speech");
        assert_eq!(request.header("authorization"), Some("Bearer test-key"));
        MockResponse::binary("audio/mpeg", b"ID3\x04\0\0".to_vec())
    })
    .await;

    let gateway = LlmGateway::new();
    gateway
        .register_profile(media_profile(
            "tts",
            LlmFormat::OpenaiChat,
            &format!("{}/v1", server.url("")),
            "gpt-4o-mini-tts",
        ))
        .expect("register");

    let output = gateway
        .synthesize("tts", &llm_suite_speech::SpeechRequest::new("hi", "alloy"))
        .await
        .expect("synthesize");
    assert_eq!(output.bytes, b"ID3\x04\0\0");
    assert_eq!(server.call_count(), 1);
}

#[tokio::test]
async fn gateway_transcribes_audio_from_a_profile() {
    let server = MockServer::spawn(|request| {
        assert_eq!(request.path, "/v1/audio/transcriptions");
        let body = String::from_utf8_lossy(&request.raw_body);
        assert!(body.contains("name=\"file\""), "{body}");
        assert!(body.contains("whisper-1"), "{body}");
        MockResponse::ok_json(r#"{"text":"hello","usage":{"type":"duration","seconds":1.0}}"#)
    })
    .await;

    let gateway = LlmGateway::new();
    gateway
        .register_profile(media_profile(
            "asr",
            LlmFormat::OpenaiChat,
            &format!("{}/v1", server.url("")),
            "whisper-1",
        ))
        .expect("register");

    let result = gateway
        .transcribe(
            "asr",
            &llm_suite_transcription::TranscriptionRequest::new(wav()),
        )
        .await
        .expect("transcribe");
    assert_eq!(result.text, "hello");
}

#[tokio::test]
async fn a_custom_format_routes_to_the_vendor_contract() {
    let server = MockServer::spawn(|request| {
        assert!(
            request.path.starts_with("/v1/listen?"),
            "{}",
            request.path
        );
        assert_eq!(request.header("authorization"), Some("Token test-key"));
        assert_eq!(request.header("content-type"), Some("audio/wav"));
        MockResponse::ok_json(
            r#"{"metadata":{"duration":2.0},"results":{"channels":[{"alternatives":[{"transcript":"hi","words":[]}]}]}}"#,
        )
    })
    .await;

    let gateway = LlmGateway::new();
    gateway
        .register_profile(media_profile(
            "deepgram",
            LlmFormat::Custom("deepgram".to_string()),
            &server.url(""),
            "nova-2",
        ))
        .expect("register");

    let result = gateway
        .transcribe(
            "deepgram",
            &llm_suite_transcription::TranscriptionRequest::new(wav()),
        )
        .await
        .expect("transcribe");
    assert_eq!(result.text, "hi");
}

#[tokio::test]
async fn images_still_resolve_through_the_shared_media_path() {
    let server = MockServer::spawn(|request| {
        assert_eq!(request.path, "/v1/images/generations");
        MockResponse::ok_json(r#"{"created":1,"data":[{"url":"http://example.test/1.png"}]}"#)
    })
    .await;

    let gateway = LlmGateway::new();
    gateway
        .register_profile(media_profile(
            "img",
            LlmFormat::OpenaiChat,
            &format!("{}/v1", server.url("")),
            "dall-e-3",
        ))
        .expect("register");

    let result = gateway
        .generate_images("img", "a cat", &llm_suite_images::ImagesOptions::new())
        .await
        .expect("images");
    assert_eq!(result.images.len(), 1);
}

#[tokio::test]
async fn a_failing_media_call_maps_onto_the_gateway_error_surface() {
    let server = MockServer::spawn(|_| MockResponse::status(400, r#"{"error":"bad voice"}"#)).await;

    let gateway = LlmGateway::new();
    gateway
        .register_profile(media_profile(
            "tts",
            LlmFormat::OpenaiChat,
            &format!("{}/v1", server.url("")),
            "tts-1",
        ))
        .expect("register");

    let error = gateway
        .synthesize("tts", &llm_suite_speech::SpeechRequest::new("hi", "alloy"))
        .await
        .expect_err("must fail");
    match error {
        llm_suite_codec::error::LlmError::ProviderError {
            status, message, ..
        } => {
            assert_eq!(status, Some(400));
            assert!(message.contains("bad voice"), "{message}");
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[tokio::test]
async fn media_endpoints_reject_unknown_profiles_before_http() {
    let gateway = LlmGateway::new();
    let error = gateway
        .transcribe(
            "missing",
            &llm_suite_transcription::TranscriptionRequest::new(wav()),
        )
        .await
        .expect_err("unknown profile");
    assert!(matches!(
        error,
        llm_suite_codec::error::LlmError::ProfileNotFound(_)
    ));
}
