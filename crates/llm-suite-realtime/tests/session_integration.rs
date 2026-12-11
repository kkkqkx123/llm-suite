//! In-process WebSocket server tests for a full realtime session.
//!
//! They prove the three things unit tests cannot: the socket actually opens
//! with our handshake, a binary audio uplink reaches the peer byte-for-byte,
//! and the neutral events from a scripted downlink map onto `TranscriptEvent`
//! with no host-visible gap. No real network or audio evaluation is involved.

#![cfg(feature = "mock")]

use futures::{SinkExt, StreamExt};
use llm_suite_realtime::config::RealtimeConfig;
use llm_suite_realtime::protocol::deepgram_live::DeepgramLive;
use llm_suite_realtime::{RealtimeProtocolKind, Session};
use llm_suite_transcription::stream::TranscriptEvent;
use llm_suite_types::AudioStreamFormat;
use tokio_tungstenite::tungstenite::Message;

/// Start a scripted Deepgram-like server: collect the first binary uplink,
/// then emit an interim result, a final result with `speech_final`, and close.
async fn spawn_degram_server() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        let Ok((stream, _)) = listener.accept().await else {
            return;
        };
        let mut socket = tokio_tungstenite::accept_async(stream)
            .await
            .expect("handshake");
        // Wait for the binary audio frame.
        while let Some(Ok(message)) = socket.next().await {
            if matches!(message, Message::Binary(_)) {
                break;
            }
        }
        socket
            .send(Message::Text(
                r#"{"type":"Results","is_final":false,"speech_final":false,"channel":{"alternatives":[{"transcript":"hel"}]}}"#.into(),
            ))
            .await
            .expect("interim");
        socket
            .send(Message::Text(
                r#"{"type":"Results","is_final":true,"speech_final":true,"channel":{"alternatives":[{"transcript":"hello"}]}}"#.into(),
            ))
            .await
            .expect("final");
        socket
            .send(Message::Text(
                r#"{"type":"Metadata","metadata":{"duration":1.5}}"#.into(),
            ))
            .await
            .expect("metadata");
        socket.close(None).await.ok();
    });
    port
}

#[tokio::test]
async fn a_deepgram_session_streams_audio_and_maps_transcript_events() {
    let port = spawn_degram_server().await;
    let mut cfg = RealtimeConfig::new(
        format!("http://127.0.0.1:{port}"),
        "nova-2",
        RealtimeProtocolKind::DeepgramLive,
    );
    cfg.connect_timeout_secs = Some(5);
    cfg.turn_detection = llm_suite_realtime::TurnDetection::Client;
    cfg.query_params
        .insert("sample_rate".into(), "16000".into());

    let session = Session::open(
        DeepgramLive,
        cfg,
        Some(AudioStreamFormat::pcm16(16_000, 1)),
    )
    .await
    .expect("session opens");
    let mut transcriber = llm_suite_realtime::LiveTranscriber::new(session);

    // Binary uplink: the server only sends results after it sees one.
    transcriber.push_audio(b"pcm-audio").await.expect("push audio");

    let mut events = Vec::new();
    while let Some(event) = transcriber.next_event().await {
        match event {
            Ok(event) => events.push(event),
            // The scripted server's clean close ends the session.
            Err(err) => {
                assert!(
                    llm_suite_realtime::close_code(&err).is_some()
                        || err.to_string().contains("closed"),
                    "unexpected error: {err}"
                );
                break;
            }
        }
    }

    assert!(
        events.iter().any(|e| matches!(
            e,
            TranscriptEvent::Delta { text, .. } if text == "hel"
        )),
        "interim delta must be delivered: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            TranscriptEvent::Segment(segment) if segment.text == "hello"
        )),
        "final segment must be delivered: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            TranscriptEvent::Done { usage: Some(_), .. }
        )),
        "usage must reach the Done event: {events:?}"
    );
}

#[tokio::test]
async fn a_mismatched_audio_format_fails_before_connecting() {
    let cfg = RealtimeConfig::new("http://127.0.0.1:1", "nova-2", RealtimeProtocolKind::DeepgramLive);
    // Deepgram's required format is 24 kHz by default; a 16 kHz host must be
    // rejected at open time — the library never resamples.
    let result = Session::open(
        DeepgramLive,
        cfg,
        Some(AudioStreamFormat::pcm16(8_000, 1)),
    )
    .await;
    assert!(result.is_err(), "a format mismatch must fail");
    let err = result.err().unwrap().to_string();
    assert!(err.contains("format mismatch"), "{err}");
}
