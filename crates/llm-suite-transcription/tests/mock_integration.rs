//! End-to-end transcription tests against a real socket, no network.
//!
//! These exercise the parts a unit test cannot: the multipart body actually
//! serialized onto the wire, the auth scheme per protocol, the raw audio
//! upload Deepgram expects, and the SSE event stream.

use llm_suite_client::http_mock::{MockResponse, MockServer};
use llm_suite_transcription::{
    provider_from_config, TimestampGranularity, TranscriptFormat, TranscriptionConfig,
    TranscriptionProvider, TranscriptionRequest,
};
use llm_suite_types::{AudioFormat, AudioInput, AudioUsage};

const WAV: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";

fn audio() -> AudioInput {
    AudioInput::bytes(WAV.to_vec(), AudioFormat::Wav)
}

fn openai_provider(server: &MockServer) -> Box<dyn TranscriptionProvider> {
    provider_from_config(
        TranscriptionConfig::new(server.url("/v1/audio/transcriptions"), "whisper-1")
            .with_api_key("sk-test"),
    )
    .expect("provider")
}

#[tokio::test]
async fn uploads_multipart_and_reads_the_json_transcript() {
    let server = MockServer::spawn(|_| {
        MockResponse::ok_json(r#"{"text":"hello world","usage":{"type":"duration","seconds":2.5}}"#)
    })
    .await;
    let provider = openai_provider(&server);

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_language("en"))
        .await
        .expect("transcribe");

    assert_eq!(result.text, "hello world");
    assert_eq!(result.usage.and_then(AudioUsage::duration_secs), Some(2.5));

    let request = server.requests().remove(0);
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/audio/transcriptions");
    assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
    assert!(
        request
            .header("content-type")
            .unwrap_or_default()
            .starts_with("multipart/form-data; boundary="),
        "{:?}",
        request.header("content-type")
    );

    // Field order is part of the contract every OpenAI-compatible server
    // probes, and the audio bytes must survive the encoding untouched.
    let body = String::from_utf8_lossy(&request.raw_body);
    let file_at = body.find("name=\"file\"").expect("file part");
    let model_at = body.find("name=\"model\"").expect("model part");
    let format_at = body.find("name=\"response_format\"").expect("format part");
    assert!(file_at < model_at && model_at < format_at, "{body}");
    assert!(body.contains("filename=\"audio.wav\""), "{body}");
    assert!(body.contains("Content-Type: audio/wav"), "{body}");
    assert!(body.contains("whisper-1"), "{body}");
    let audio_at = body.find("RIFF").expect("audio bytes");
    assert_eq!(
        &request.raw_body[audio_at..audio_at + WAV.len()],
        WAV,
        "the upload must carry the audio bytes verbatim"
    );
}

#[tokio::test]
async fn subtitle_responses_are_returned_verbatim() {
    let srt = "1\n00:00:00,000 --> 00:00:01,000\nhello\n";
    let server =
        MockServer::spawn(move |_| MockResponse::binary("text/plain", srt.as_bytes().to_vec()))
            .await;
    let provider = openai_provider(&server);

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_format(TranscriptFormat::Srt))
        .await
        .expect("transcribe");
    assert_eq!(result.subtitles(), Some(srt));
    assert_eq!(result.text, srt);

    let body = String::from_utf8_lossy(&server.requests().remove(0).raw_body).to_string();
    assert!(
        body.contains("name=\"response_format\"\r\n\r\nsrt"),
        "{body}"
    );
}

#[tokio::test]
async fn timestamps_promote_the_request_to_verbose_json() {
    let server = MockServer::spawn(|_| {
        MockResponse::ok_json(
            r#"{"text":"hi","language":"en","duration":1.0,"segments":[{"id":0,"start":0.0,"end":1.0,"text":"hi"}],"words":[{"word":"hi","start":0.0,"end":1.0}],"usage":{"type":"tokens","input_tokens":7,"output_tokens":1,"total_tokens":8,"input_token_details":{"audio_tokens":7,"text_tokens":0}}}"#,
        )
    })
    .await;
    let provider = openai_provider(&server);

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_timestamps(TimestampGranularity::Word))
        .await
        .expect("transcribe");

    assert_eq!(result.segments.len(), 1);
    assert_eq!(result.words.len(), 1);
    assert_eq!(result.usage.and_then(AudioUsage::total_tokens), Some(8));

    let body = String::from_utf8_lossy(&server.requests().remove(0).raw_body).to_string();
    assert!(body.contains("verbose_json"), "{body}");
    assert!(
        body.contains("name=\"timestamp_granularities[]\"\r\n\r\nword"),
        "{body}"
    );
}

#[tokio::test]
async fn provider_errors_keep_the_retry_window() {
    let server = MockServer::spawn(|_| {
        MockResponse::status(503, r#"{"error":{"message":"overloaded"}}"#)
            .with_header("Retry-After", "7")
    })
    .await;
    let provider = openai_provider(&server);

    let error = provider
        .transcribe(&TranscriptionRequest::new(audio()))
        .await
        .expect_err("must fail");
    match &error {
        llm_suite_transcription::TranscriptionError::Provider {
            status,
            message,
            retry_after_ms,
        } => {
            assert_eq!(*status, 503);
            assert!(message.contains("overloaded"), "{message}");
            assert_eq!(*retry_after_ms, Some(7000));
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(error.is_retryable());
}

#[tokio::test]
async fn deepgram_uploads_raw_audio_with_its_own_auth_scheme() {
    let server = MockServer::spawn(|_| {
        MockResponse::ok_json(
            r#"{"metadata":{"duration":4.0},"results":{"channels":[{"alternatives":[{"transcript":"hi there","words":[{"word":"hi","start":0.0,"end":0.5,"speaker":0}]}]}]}}"#,
        )
    })
    .await;
    let provider = provider_from_config({
        let mut config = TranscriptionConfig::deepgram("dg-test", "nova-2");
        config.base_url = server.url("/v1/listen");
        config
    })
    .expect("provider");

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_diarization())
        .await
        .expect("transcribe");
    assert_eq!(result.text, "hi there");
    assert_eq!(result.usage.and_then(AudioUsage::duration_secs), Some(4.0));

    let request = server.requests().remove(0);
    assert_eq!(request.header("authorization"), Some("Token dg-test"));
    assert_eq!(request.header("content-type"), Some("audio/wav"));
    assert_eq!(
        request.raw_body, WAV,
        "deepgram takes the audio as the raw body, not multipart"
    );
    assert!(request.path.contains("model=nova-2"), "{}", request.path);
    assert!(request.path.contains("diarize=true"), "{}", request.path);
}

#[tokio::test]
async fn elevenlabs_uses_multipart_and_its_own_key_header() {
    let server = MockServer::spawn(|_| {
        MockResponse::ok_json(
            r#"{"language_code":"en","text":"hi","words":[{"text":"hi","start":0.0,"end":0.6,"type":"word","speaker_id":"speaker_0"}]}"#,
        )
    })
    .await;
    let provider = provider_from_config({
        let mut config = TranscriptionConfig::elevenlabs("xi-test", "scribe_v1");
        config.base_url = server.url("/v1/speech-to-text");
        config
    })
    .expect("provider");

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_diarization())
        .await
        .expect("transcribe");
    assert_eq!(result.text, "hi");
    assert_eq!(result.words[0].speaker.as_deref(), Some("speaker_0"));

    let request = server.requests().remove(0);
    assert_eq!(request.header("xi-api-key"), Some("xi-test"));
    assert_eq!(request.header("authorization"), None);
    let body = String::from_utf8_lossy(&request.raw_body);
    assert!(body.contains("name=\"model_id\""), "{body}");
    assert!(body.contains("name=\"diarize\""), "{body}");
}

#[tokio::test]
async fn streams_transcript_events_from_sse() {
    let server = MockServer::spawn(|_| MockResponse::Sse {
        status: 200,
        events: vec![
            r#"{"type":"transcript.text.delta","delta":"hel"}"#.to_string(),
            r#"{"type":"transcript.text.delta","delta":"lo"}"#.to_string(),
            r#"{"type":"transcript.text.done","text":"hello","usage":{"type":"duration","seconds":1.5}}"#
                .to_string(),
        ],
    })
    .await;
    let provider = openai_provider(&server);

    let mut stream = provider
        .transcribe_stream(&TranscriptionRequest::new(audio()))
        .await
        .expect("stream");

    let mut deltas = String::new();
    let mut usage = None;
    while let Some(event) = stream.next_event().await {
        match event.expect("event") {
            llm_suite_transcription::TranscriptEvent::Delta { text, .. } => deltas.push_str(&text),
            llm_suite_transcription::TranscriptEvent::Done {
                text,
                usage: reported,
            } => {
                assert_eq!(text, "hello");
                usage = reported;
            }
            llm_suite_transcription::TranscriptEvent::Segment(_) => {}
        }
    }
    assert_eq!(deltas, "hello");
    assert_eq!(usage.and_then(AudioUsage::duration_secs), Some(1.5));

    let body = String::from_utf8_lossy(&server.requests().remove(0).raw_body).to_string();
    assert!(body.contains("name=\"stream\"\r\n\r\ntrue"), "{body}");
}

#[tokio::test]
async fn a_missing_audio_file_fails_before_the_upload() {
    let server = MockServer::spawn(|_| MockResponse::ok_json(r#"{"text":"x"}"#)).await;
    let provider = openai_provider(&server);

    let request = TranscriptionRequest::new(AudioInput::path(
        "/nonexistent/meeting.wav",
        AudioFormat::Wav,
    ));
    let error = provider
        .transcribe(&request)
        .await
        .expect_err("missing file");
    assert!(error.to_string().contains("meeting.wav"), "{error}");
    assert!(matches!(
        error,
        llm_suite_transcription::TranscriptionError::InvalidRequest(_)
    ));
    assert_eq!(server.call_count(), 0);
}

#[tokio::test]
async fn an_empty_audio_payload_is_rejected_locally() {
    let server = MockServer::spawn(|_| MockResponse::ok_json(r#"{"text":"x"}"#)).await;
    let provider = openai_provider(&server);

    let request = TranscriptionRequest::new(AudioInput::bytes(Vec::new(), AudioFormat::Wav));
    let error = provider
        .transcribe(&request)
        .await
        .expect_err("empty audio");
    assert!(error.to_string().contains("empty"), "{error}");
    assert_eq!(server.call_count(), 0);
}

#[tokio::test]
async fn diarized_json_returns_speaker_turns() {
    let server = MockServer::spawn(|_| {
        MockResponse::ok_json(
            r#"{"text":"hi there","duration":3.0,"segments":[{"id":"0","start":0.0,"end":1.0,"text":"hi","speaker":"A"},{"id":"1","start":1.0,"end":3.0,"text":"there","speaker":"B"}],"usage":{"type":"duration","seconds":3.0}}"#,
        )
    })
    .await;
    let provider = openai_provider(&server);

    let result = provider
        .transcribe(&TranscriptionRequest::new(audio()).with_diarization())
        .await
        .expect("transcribe");
    assert_eq!(result.speakers.len(), 2);
    assert_eq!(result.speakers[0].speaker, "A");

    let body = String::from_utf8_lossy(&server.requests().remove(0).raw_body).to_string();
    assert!(body.contains("diarized_json"), "{body}");
}
