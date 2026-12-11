//! Loopback tests against a local `tokio-tungstenite` server.
//!
//! These cover the three things the socket layer exists for and that no unit
//! test can prove: a binary uplink survives unchanged, a binary downlink is not
//! killed as "invalid UTF-8", and a full queue behaves the way the configured
//! policy says instead of panicking.

use std::time::Duration;

use futures::{SinkExt, StreamExt};
use llm_suite_socket::{
    CloseInfo, Inbound, Outbound, OverflowPolicy, Socket, SocketConfig, SocketError,
};

/// Start a server that runs `handler` against the first accepted socket and
/// return the port it listens on.
async fn spawn_server<F, Fut>(handler: F) -> u16
where
    F: FnOnce(tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>) -> Fut
        + Send
        + 'static,
    Fut: std::future::Future<Output = ()> + Send,
{
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        let Ok((stream, _)) = listener.accept().await else {
            return;
        };
        let socket = tokio_tungstenite::accept_async(stream)
            .await
            .expect("server handshake");
        handler(socket).await;
    });
    port
}

fn config(port: u16) -> SocketConfig {
    SocketConfig {
        url: format!("ws://127.0.0.1:{port}/v1/ws"),
        headers: vec![("Authorization".to_string(), "Bearer sk-test".to_string())],
        connect_timeout: Some(Duration::from_secs(5)),
        ..SocketConfig::default()
    }
}

#[tokio::test]
async fn a_text_frame_round_trips_and_the_close_is_reported_last() {
    let port = spawn_server(|mut socket| async move {
        while let Some(Ok(message)) = socket.next().await {
            if let tokio_tungstenite::tungstenite::Message::Text(text) = message {
                socket
                    .send(tokio_tungstenite::tungstenite::Message::Text(text))
                    .await
                    .expect("echo");
                break;
            }
        }
        socket.close(None).await.ok();
    })
    .await;

    let mut socket = Socket::connect(&config(port)).await.expect("connect");
    socket
        .send(Outbound::text(r#"{"type":"response.create"}"#))
        .await
        .expect("send");

    let mut seen = Vec::new();
    while let Some(frame) = socket.recv().await {
        seen.push(frame.expect("no transport error"));
    }
    assert!(
        matches!(seen.first(), Some(Inbound::Text(text)) if text.contains("response.create")),
        "{seen:?}"
    );
    assert!(
        matches!(seen.last(), Some(Inbound::Closed(_))),
        "the close notification must come last: {seen:?}"
    );
}

#[tokio::test]
async fn a_binary_uplink_reaches_the_server_byte_for_byte() {
    // Deepgram's live endpoint takes raw audio on the uplink. Without
    // `Outbound::Binary` this protocol is simply not implementable.
    let (tx, rx) = tokio::sync::oneshot::channel();
    let port = spawn_server(move |mut socket| async move {
        while let Some(Ok(message)) = socket.next().await {
            if let tokio_tungstenite::tungstenite::Message::Binary(bytes) = message {
                let _ = tx.send(bytes.to_vec());
                break;
            }
        }
        socket.close(None).await.ok();
    })
    .await;

    let payload: Vec<u8> = (0u8..=255).collect();
    let socket = Socket::connect(&config(port)).await.expect("connect");
    socket
        .send(Outbound::binary(payload.clone()))
        .await
        .expect("send binary");

    let received = tokio::time::timeout(Duration::from_secs(5), rx)
        .await
        .expect("server must see the frame")
        .expect("payload");
    assert_eq!(received, payload);
}

#[tokio::test]
async fn a_non_utf8_binary_downlink_is_delivered_instead_of_killing_the_socket() {
    let port = spawn_server(|mut socket| async move {
        socket
            .send(tokio_tungstenite::tungstenite::Message::Binary(
                vec![0xff, 0xfe, 0x00, 0x01].into(),
            ))
            .await
            .expect("send");
        tokio::time::sleep(Duration::from_millis(50)).await;
        socket.close(None).await.ok();
    })
    .await;

    let mut socket = Socket::connect(&config(port)).await.expect("connect");
    match socket.recv().await {
        Some(Ok(Inbound::Binary(bytes))) => assert_eq!(bytes.as_ref(), &[0xff, 0xfe, 0x00, 0x01]),
        other => panic!("expected the raw bytes, got {other:?}"),
    }
    // The socket stays usable after a binary frame: previously this was a 1007
    // close of the whole connection.
    assert!(socket.is_open());
}

#[tokio::test]
async fn a_server_close_code_is_preserved() {
    use tokio_tungstenite::tungstenite::protocol::{CloseFrame, frame::coding::CloseCode};

    let port = spawn_server(|mut socket| async move {
        let _ = socket.next().await;
        socket
            .close(Some(CloseFrame {
                code: CloseCode::from(1011u16),
                reason: "internal".into(),
            }))
            .await
            .ok();
    })
    .await;

    let mut socket = Socket::connect(&config(port)).await.expect("connect");
    socket.send(Outbound::text("hi")).await.expect("send");

    let mut closed = None;
    while let Some(frame) = socket.recv().await {
        if let Ok(Inbound::Closed(info)) = frame {
            closed = Some(info);
            break;
        }
    }
    let info = closed.expect("a close notification");
    assert_eq!(info.code, Some(1011));
    assert!(!info.local, "the peer closed, not us");
}

#[tokio::test]
async fn fail_turn_surfaces_backpressure_when_the_consumer_stops_draining() {
    let port = spawn_server(|mut socket| async move {
        let _ = socket.next().await;
        for index in 0..20 {
            if socket
                .send(tokio_tungstenite::tungstenite::Message::Text(
                    format!(r#"{{"n":{index}}}"#).into(),
                ))
                .await
                .is_err()
            {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        socket.close(None).await.ok();
    })
    .await;

    let mut config = config(port);
    config.inbound_capacity = 2;
    config.overflow = OverflowPolicy::FailTurn;

    let mut socket = Socket::connect(&config).await.expect("connect");
    socket.send(Outbound::text("start")).await.expect("send");
    // Deliberately slow: the server wins the race and fills the queue.
    tokio::time::sleep(Duration::from_millis(150)).await;

    let mut saw_backpressure = false;
    while let Some(frame) = socket.recv().await {
        match frame {
            Err(SocketError::Backpressure { queue }) => {
                assert_eq!(queue, "inbound");
                saw_backpressure = true;
            }
            Err(other) => panic!("unexpected error: {other}"),
            Ok(_) => {}
        }
    }
    assert!(saw_backpressure, "a full queue must fail the turn");
}

#[tokio::test]
async fn drop_oldest_keeps_the_newest_frames_and_counts_the_loss() {
    let port = spawn_server(|mut socket| async move {
        let _ = socket.next().await;
        for index in 0..20 {
            if socket
                .send(tokio_tungstenite::tungstenite::Message::Text(
                    format!(r#"{{"n":{index}}}"#).into(),
                ))
                .await
                .is_err()
            {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        socket.close(None).await.ok();
    })
    .await;

    let mut config = config(port);
    config.inbound_capacity = 2;
    config.overflow = OverflowPolicy::DropOldest;

    let mut socket = Socket::connect(&config).await.expect("connect");
    socket.send(Outbound::text("start")).await.expect("send");
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        socket.handle().dropped_frames() > 0,
        "the oldest frames must be dropped and counted"
    );

    let mut received = Vec::new();
    while let Some(frame) = socket.recv().await {
        match frame {
            Ok(Inbound::Text(text)) => received.push(text),
            Ok(_) => {}
            Err(error) => panic!("drop-oldest must not fail the socket: {error}"),
        }
    }
    assert!(!received.is_empty(), "some frames must survive");
    // The newest frame the server managed to write is among them.
    assert!(
        received
            .iter()
            .any(|text| text.contains("\"n\":19") || text.contains("\"n\":18")),
        "the newest frame must win: {received:?}"
    );
}

#[tokio::test]
async fn closing_locally_wakes_the_consumer_without_a_server_round_trip() {
    let port = spawn_server(|mut socket| async move {
        let _ = socket.next().await;
        tokio::time::sleep(Duration::from_secs(5)).await;
        socket.close(None).await.ok();
    })
    .await;

    let mut socket = Socket::connect(&config(port)).await.expect("connect");
    let handle = socket.handle();
    socket.send(Outbound::text("hi")).await.expect("send");
    handle.close();

    let info = match tokio::time::timeout(Duration::from_secs(2), socket.recv()).await {
        Ok(Some(Ok(Inbound::Closed(info)))) => info,
        other => panic!("expected a local close, got {other:?}"),
    };
    assert!(info.local);
    assert_eq!(info, CloseInfo::local("closed locally"));
    assert!(socket.recv().await.is_none(), "a drained socket ends");
}

#[tokio::test]
async fn an_unreachable_endpoint_is_a_retryable_connect_error() {
    // Reserve a port and drop the listener: nothing is listening any more.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);

    let error = Socket::connect(&config(port))
        .await
        .expect_err("connect must fail");
    assert!(matches!(error, SocketError::Connect(_)), "{error:?}");
    assert!(error.is_terminal());
}
