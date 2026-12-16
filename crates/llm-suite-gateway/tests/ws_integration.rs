//! Gateway-level WebSocket tests: profile decision, socket dispatch and the
//! pre-send HTTP fallback.
//!
//! Everything runs against local listeners — no network access. The fallback
//! tests use one server that answers the WebSocket upgrade with `400` while
//! still serving the SSE endpoint over plain HTTP, which is exactly the
//! situation the fallback exists for: the socket path is unusable but HTTP
//! works on the same host.

#![cfg(feature = "ws")]

use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use llm_suite_gateway::LlmGateway;
use llm_suite_message::message_builder::user_text;
use llm_suite_types::llm::{LlmFormat, LlmProfile, LlmRequest, LlmWsTransport, MessageStreamEvent};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as WsMessage;

fn ws_profile(id: &str, base_url: &str, ws: LlmWsTransport) -> LlmProfile {
    LlmProfile {
        ws: Some(ws),
        id: id.to_string(),
        name: id.to_string(),
        format: LlmFormat::OpenaiResponse,
        provider_id: None,
        model: "gpt-5.6".to_string(),
        supported_thinking_levels: Vec::new(),
        api_key: Some("sk-test".to_string()),
        base_url: Some(base_url.to_string()),
        parameters: None,
        generation: None,
        timeout: Some(5),
        max_retries: Some(0),
        retry_delay: Some(10),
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

fn stream_request(profile_id: &str) -> LlmRequest {
    LlmRequest {
        conversation: None,
        profile_id: profile_id.to_string(),
        messages: vec![user_text("hello")],
        parameters: None,
        generation: None,
        tools: None,
        tool_call_protocol: None,
        locked_tool_call_protocol: None,
        violation_policy: None,
        execution_id: None,
        stream: Some(true),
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

/// Drive a gateway stream to completion and return `(text, final_content)`.
async fn collect(mut stream: Box<dyn llm_suite_client::MessageStream>) -> (String, String) {
    let mut text = String::new();
    let mut final_content = String::new();
    while let Some(item) = stream.next().await {
        match item.expect("stream must not fail") {
            MessageStreamEvent::Text(delta) => text.push_str(&delta.text),
            MessageStreamEvent::FinalMessage(message) => {
                if let llm_suite_types::message::MessageContentValue::Text(content) =
                    &message.message.content
                {
                    final_content = content.clone();
                }
            }
            _ => {}
        }
    }
    (text, final_content)
}

/// A gateway profile that enables the socket transport and points at `port`.
fn gateway_with_ws_profile(port: u16, ws: LlmWsTransport) -> Arc<LlmGateway> {
    let gateway = LlmGateway::new();
    gateway
        .register_profile(ws_profile(
            "ws-1",
            &format!("http://127.0.0.1:{port}/v1"),
            ws,
        ))
        .expect("register profile");
    Arc::new(gateway)
}

#[tokio::test]
async fn a_ws_profile_streams_over_the_socket() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let mut socket = tokio_tungstenite::accept_async(stream)
            .await
            .expect("handshake");
        // The first frame must be a `response.create` on an allocated lane.
        match socket.next().await {
            Some(Ok(WsMessage::Text(text))) => {
                let payload: serde_json::Value = serde_json::from_str(&text).expect("json");
                assert_eq!(payload["type"], serde_json::json!("response.create"));
                assert!(
                    payload.get("stream").is_none(),
                    "the socket payload must not carry the HTTP stream flag: {payload}"
                );
            }
            other => panic!("expected response.create, got {other:?}"),
        }
        // Answer on the implicit lane (no `stream_id` echo needed).
        for frame in [
            r#"{"type":"response.created","response":{"id":"resp_ws","model":"gpt-5.6"}}"#,
            r#"{"type":"response.output_text.delta","delta":"from the socket"}"#,
            r#"{"type":"response.completed","response":{"id":"resp_ws","usage":{"input_tokens":1,"output_tokens":3,"total_tokens":4},"output":[{"type":"message","content":[{"type":"output_text","text":"from the socket"}]}]}}"#,
        ] {
            socket
                .send(WsMessage::Text(frame.to_string().into()))
                .await
                .expect("send");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let _ = socket.close(None).await;
    });

    let gateway = gateway_with_ws_profile(
        port,
        LlmWsTransport {
            enabled: Some(true),
            ..Default::default()
        },
    );

    let stream = gateway
        .generate_stream(&stream_request("ws-1"), None)
        .await
        .expect("the socket path must be used");
    let (text, final_content) = collect(stream).await;
    assert_eq!(text, "from the socket");
    assert_eq!(final_content, "from the socket");

    // The pool reports the connection it opened, with the lane released again
    // once the stream finished.
    let connections = gateway.ws_connections();
    assert_eq!(connections.len(), 1, "{connections:?}");
    assert_eq!(
        connections[0].in_flight, 0,
        "the turn must release its lane"
    );
    assert!(connections[0].endpoint.contains("/v1/responses"));

    server.await.expect("server task");
}

/// Answer a WebSocket upgrade with `400` and a plain `POST` with an SSE body.
///
/// One listener, two behaviours, keyed by the request line: the socket and the
/// HTTP twin of the same base URL always share a host and port.
async fn spawn_sse_but_no_upgrade() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();

    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buffer = vec![0u8; 4096];
            let Ok(read) = stream.read(&mut buffer).await else {
                continue;
            };
            let head = String::from_utf8_lossy(&buffer[..read]).to_string();
            let is_upgrade = head.starts_with("GET ");

            if is_upgrade {
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = stream.shutdown().await;
                continue;
            }

            let body = concat!(
                "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_http\",\"model\":\"gpt-5.6\"}}\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"over http\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_http\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"over http\"}]}]}}\n\n",
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });

    port
}

#[tokio::test]
async fn a_failed_upgrade_falls_back_to_http_when_the_profile_allows_it() {
    let port = spawn_sse_but_no_upgrade().await;
    let gateway = gateway_with_ws_profile(
        port,
        LlmWsTransport {
            enabled: Some(true),
            fallback_to_http: Some(true),
            ..Default::default()
        },
    );

    let stream = gateway
        .generate_stream(&stream_request("ws-1"), None)
        .await
        .expect("the fallback must produce a stream");
    let (text, final_content) = collect(stream).await;
    assert_eq!(text, "over http", "the HTTP path must serve the turn");
    assert_eq!(final_content, "over http");
    assert!(
        gateway.ws_connections().is_empty(),
        "a failed upgrade must not leave a pooled socket behind"
    );
}

#[tokio::test]
async fn a_failed_upgrade_surfaces_when_the_fallback_is_off() {
    let port = spawn_sse_but_no_upgrade().await;
    let gateway = gateway_with_ws_profile(
        port,
        LlmWsTransport {
            enabled: Some(true),
            ..Default::default()
        },
    );

    let error = gateway
        .generate_stream(&stream_request("ws-1"), None)
        .await
        .err()
        .expect("without fallback the failure must surface");
    assert!(
        matches!(error, llm_suite_codec::error::LlmError::WsConnect(_)),
        "{error:?}"
    );
    // Safe to retry: nothing reached the server.
    assert!(error.is_retryable());
}

#[tokio::test]
async fn a_ws_profile_on_a_format_without_a_socket_is_refused_at_build_time() {
    let gateway = LlmGateway::new();
    let mut profile = ws_profile(
        "ws-chat",
        "http://127.0.0.1:1/v1",
        LlmWsTransport {
            enabled: Some(true),
            ..Default::default()
        },
    );
    profile.format = LlmFormat::OpenaiChat;
    gateway
        .register_profile(profile)
        .expect("profile registers");

    // The transport is built on first use, so the mismatch surfaces there —
    // never as a silent HTTP call that ignores the enabled flag.
    let error = gateway
        .generate_stream(&stream_request("ws-chat"), None)
        .await
        .err()
        .expect("a chat profile has no socket transport");
    assert!(
        matches!(error, llm_suite_codec::error::LlmError::ConfigError(_)),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_plain_http_profile_never_opens_a_socket() {
    let gateway = LlmGateway::new();
    let mut profile = ws_profile(
        "http-only",
        "http://127.0.0.1:1/v1",
        LlmWsTransport::default(),
    );
    profile.ws = None;
    gateway.register_profile(profile).expect("register");

    // Nothing listens on port 1; the failure proves the HTTP path ran (a
    // socket attempt would have failed differently) and that no connector was
    // attached at all.
    let error = gateway
        .generate_stream(&stream_request("http-only"), None)
        .await
        .err()
        .expect("nothing is listening");
    assert!(
        !matches!(error, llm_suite_codec::error::LlmError::WsConnect(_)),
        "the HTTP path must not report a socket error: {error:?}"
    );
    assert!(gateway.ws_connections().is_empty());
}
