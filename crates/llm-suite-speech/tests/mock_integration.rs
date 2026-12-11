//! End-to-end speech tests against a real socket, no network.
//!
//! The mock server speaks HTTP/1.1 over a local port, so these tests exercise
//! the actual reqwest path — headers, body encoding, status mapping, binary
//! and SSE bodies — rather than a stubbed transport.

use llm_suite_client::http_mock::{MockResponse, MockServer};
use llm_suite_speech::{
    provider_from_config, OpenAiCompatibleSpeechProvider, SpeechConfig, SpeechProvider,
    SpeechRequest, Voice,
};
use llm_suite_types::{AudioFormat, AudioUsage};

fn provider_for(server: &MockServer) -> OpenAiCompatibleSpeechProvider {
    let config = SpeechConfig::new(server.url("/v1/audio/speech"), "tts-1").with_api_key("sk-test");
    OpenAiCompatibleSpeechProvider::new(config).expect("provider")
}

#[tokio::test]
async fn synthesizes_binary_audio_and_sends_the_openai_body() {
    let server =
        MockServer::spawn(|_| MockResponse::binary("audio/mpeg", b"ID3\x04\0\0".to_vec())).await;
    let provider = provider_for(&server);

    let output = provider
        .synthesize(&SpeechRequest::new("hello", Voice::named("alloy")).with_speed(1.5))
        .await
        .expect("synthesize");

    assert_eq!(output.bytes, b"ID3\x04\0\0");
    assert_eq!(output.format, AudioFormat::Mp3);
    assert!(output.alignment.is_none());

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/audio/speech");
    assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
    assert_eq!(request.header("content-type"), Some("application/json"));

    let body: serde_json::Value = serde_json::from_str(&request.body).expect("json body");
    assert_eq!(body["input"], "hello");
    assert_eq!(body["voice"], "alloy");
    assert_eq!(body["model"], "tts-1");
    assert_eq!(body["response_format"], "mp3");
    assert_eq!(body["speed"], 1.5);
    assert!(body.get("stream_format").is_none(), "plain call: {body}");
}

#[tokio::test]
async fn custom_api_key_header_and_query_params_reach_the_wire() {
    // Azure and ElevenLabs key their credential onto their own header.
    let server =
        MockServer::spawn(|_| MockResponse::binary("audio/wav", b"RIFF\0\0\0\0WAVE".to_vec()))
            .await;
    let mut config = SpeechConfig::azure(
        server.url("/openai/deployments/tts/audio/speech"),
        "2024-06-01",
        "az-key",
        "tts-1",
    );
    config
        .headers
        .insert("X-Trace".to_string(), "abc".to_string());
    let provider = OpenAiCompatibleSpeechProvider::new(config).expect("provider");

    provider
        .synthesize(&SpeechRequest::new("hi", "alloy").with_format(AudioFormat::Wav))
        .await
        .expect("synthesize");

    let request = server.requests().remove(0);
    assert_eq!(request.header("api-key"), Some("az-key"));
    assert_eq!(request.header("authorization"), None);
    assert_eq!(request.header("x-trace"), Some("abc"));
    assert_eq!(
        request.path,
        "/openai/deployments/tts/audio/speech?api-version=2024-06-01"
    );
}

#[tokio::test]
async fn provider_errors_keep_the_status_and_retry_window() {
    let server = MockServer::spawn(|_| {
        MockResponse::status(429, r#"{"error":{"message":"slow down"}}"#)
            .with_header("Retry-After", "3")
    })
    .await;
    let provider = provider_for(&server);

    let error = provider
        .synthesize(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect_err("rate limited");
    match &error {
        llm_suite_speech::SpeechError::Provider {
            status,
            message,
            retry_after_ms,
        } => {
            assert_eq!(*status, 429);
            assert!(message.contains("slow down"), "{message}");
            assert_eq!(*retry_after_ms, Some(3000));
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(error.is_retryable());
}

#[tokio::test]
async fn a_json_error_body_with_200_is_not_mistaken_for_audio() {
    let server =
        MockServer::spawn(|_| MockResponse::ok_json(r#"{"error":"upstream misconfigured"}"#)).await;
    let provider = provider_for(&server);

    let error = provider
        .synthesize(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect_err("json is not audio");
    assert!(matches!(error, llm_suite_speech::SpeechError::Decode(_)));
    assert!(!error.is_retryable(), "a decode failure is permanent");
}

#[tokio::test]
async fn an_empty_audio_body_is_rejected() {
    let server = MockServer::spawn(|_| MockResponse::binary("audio/mpeg", Vec::new())).await;
    let provider = provider_for(&server);
    let error = provider
        .synthesize(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect_err("empty body");
    assert!(error.to_string().contains("empty"), "{error}");
}

#[tokio::test]
async fn streams_raw_audio_bytes() {
    let payload: Vec<u8> = {
        let mut bytes = b"ID3\x04\0\0".to_vec();
        bytes.extend_from_slice(&[0xAB; 2048]);
        bytes
    };
    let expected = payload.clone();
    let server =
        MockServer::spawn(move |_| MockResponse::binary("audio/mpeg", payload.clone())).await;
    let provider = provider_for(&server);

    let stream = provider
        .synthesize_stream(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect("stream");
    assert_eq!(stream.collect().await.expect("collect"), expected);

    let body: serde_json::Value =
        serde_json::from_str(&server.requests().remove(0).body).expect("json body");
    assert_eq!(body["stream_format"], "audio");
}

#[tokio::test]
async fn streams_base64_deltas_from_an_sse_response() {
    let server = MockServer::spawn(|_| MockResponse::Sse {
        status: 200,
        events: vec![
            r#"{"type":"speech.audio.delta","audio":"SUQz"}"#.to_string(),
            r#"{"type":"speech.audio.delta","audio":"BAQE"}"#.to_string(),
            r#"{"type":"speech.audio.done","usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}"#
                .to_string(),
        ],
    })
    .await;
    let mut config = SpeechConfig::new(server.url("/v1/audio/speech"), "gpt-4o-mini-tts")
        .with_api_key("sk-test");
    config.stream_format = llm_suite_speech::SpeechStreamFormat::Sse;
    let provider = OpenAiCompatibleSpeechProvider::new(config).expect("provider");

    let stream = provider
        .synthesize_stream(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect("stream");
    let collected = stream.collect().await.expect("collect");
    assert_eq!(collected, b"ID3\x04\x04\x04");

    let request: serde_json::Value =
        serde_json::from_str(&server.requests().remove(0).body).expect("json body");
    assert_eq!(request["stream_format"], "sse");
}

#[tokio::test]
async fn sse_usage_is_readable_after_the_stream_is_drained() {
    let server = MockServer::spawn(|_| MockResponse::Sse {
        status: 200,
        events: vec![
            r#"{"type":"speech.audio.delta","audio":"SUQz"}"#.to_string(),
            r#"{"type":"speech.audio.done","usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}"#
                .to_string(),
        ],
    })
    .await;
    let mut config = SpeechConfig::new(server.url("/v1/audio/speech"), "gpt-4o-mini-tts");
    config.stream_format = llm_suite_speech::SpeechStreamFormat::Sse;
    let provider = OpenAiCompatibleSpeechProvider::new(config).expect("provider");

    let mut stream = provider
        .synthesize_stream(&SpeechRequest::new("hi", "alloy"))
        .await
        .expect("stream");
    while stream.next_chunk().await.is_some() {}
    assert!(matches!(
        stream.usage(),
        Some(AudioUsage::Tokens {
            total_tokens: 6,
            ..
        })
    ));
}

#[tokio::test]
async fn unsupported_requests_never_reach_the_server() {
    let server =
        MockServer::spawn(|_| MockResponse::binary("audio/mpeg", b"ID3\x04".to_vec())).await;
    let provider = provider_for(&server);

    // Too long, unsupported container, out-of-range speed, empty text.
    let long = SpeechRequest::new("a".repeat(5000), "alloy");
    assert!(provider.synthesize(&long).await.is_err());
    // `m4a` is a transcription container, not a synthesis one.
    let container = SpeechRequest::new("hi", "alloy").with_format(AudioFormat::M4a);
    assert!(provider.synthesize(&container).await.is_err());
    let fast = SpeechRequest::new("hi", "alloy").with_speed(9.0);
    assert!(provider.synthesize(&fast).await.is_err());
    let empty = SpeechRequest::new("  ", "alloy");
    assert!(provider.synthesize(&empty).await.is_err());

    assert_eq!(server.call_count(), 0, "no rejected request hit the wire");
}

#[tokio::test]
async fn the_config_selects_the_transport() {
    let server =
        MockServer::spawn(|_| MockResponse::binary("audio/mpeg", b"ID3\x04".to_vec())).await;

    let config = SpeechConfig::new(server.url("/v1/audio/speech"), "tts-1");
    let provider = provider_from_config(config).expect("factory");
    assert_eq!(provider.protocol_name(), "openai-compatible");
    assert_eq!(provider.model_name(), "tts-1");
    assert!(provider.supported_formats().contains(&AudioFormat::Pcm));
}
