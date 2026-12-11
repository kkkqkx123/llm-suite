//! OpenAI-compatible transcription transport.
//!
//! One transport covers every endpoint that speaks
//! `POST /audio/transcriptions` — OpenAI, Azure OpenAI, Groq, and every
//! self-hosted whisper server that copied the contract (whisper.cpp server,
//! faster-whisper-server, LocalAI, vLLM, FunASR's OpenAI bridge).
//!
//! Three things this module owns that a naive implementation gets wrong:
//!
//! * the body is **multipart**, and the field *order* is part of the contract
//!   every one of those servers probes;
//! * `response_format` changes the response *type*, so parsing branches on
//!   what was asked for, and a text/SRT/VTT answer is kept verbatim instead of
//!   being forced through a JSON parser;
//! * `usage` is a tagged union — `duration` for whisper-class models, `tokens`
//!   for the gpt-4o-transcribe class — and neither is converted into the
//!   other.

use async_trait::async_trait;
use llm_suite_common::{build_multipart, MultipartBody, MultipartPart};
use serde::Deserialize;

use crate::config::TranscriptionConfig;
use crate::error::{Result, TranscriptionError};
use crate::provider::TranscriptionProvider;
use crate::stream::TranscriptStream;
use crate::types::{
    parse_usage, SpeakerSegment, TimestampGranularity, TranscriptFormat, TranscriptionRequest,
    TranscriptionResult, TranscriptionSegment, TranscriptionWord,
};

/// Response shapes the OpenAI contract can return.
pub const FORMATS: [TranscriptFormat; 5] = [
    TranscriptFormat::Json,
    TranscriptFormat::Text,
    TranscriptFormat::Srt,
    TranscriptFormat::Vtt,
    TranscriptFormat::VerboseJson,
];

/// `response_format` sent when the caller asked for speaker separation.
const DIARIZED_JSON: &str = "diarized_json";

/// Provider that talks to any OpenAI-compatible `/audio/transcriptions`
/// endpoint.
pub struct OpenAiCompatibleTranscriptionProvider {
    config: TranscriptionConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for OpenAiCompatibleTranscriptionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatibleTranscriptionProvider")
            .field("model", &self.config.model)
            .field("base_url", &self.config.base_url)
            .finish()
    }
}

/// `{"text": "..."}` shape.
#[derive(Debug, Deserialize)]
struct JsonResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    duration: Option<f32>,
    #[serde(default)]
    usage: Option<serde_json::Value>,
}

/// `verbose_json` shape.
#[derive(Debug, Deserialize)]
struct VerboseResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    duration: Option<f32>,
    #[serde(default)]
    segments: Vec<VerboseSegment>,
    #[serde(default)]
    words: Vec<VerboseWord>,
    #[serde(default)]
    usage: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct VerboseSegment {
    #[serde(default)]
    id: Option<u32>,
    #[serde(default)]
    start: f32,
    #[serde(default)]
    end: f32,
    #[serde(default)]
    text: String,
    #[serde(default)]
    avg_logprob: Option<f32>,
    #[serde(default)]
    no_speech_prob: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct VerboseWord {
    #[serde(default)]
    word: String,
    #[serde(default)]
    start: f32,
    #[serde(default)]
    end: f32,
}

/// `diarized_json` shape.
#[derive(Debug, Deserialize)]
struct DiarizedResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    duration: Option<f32>,
    #[serde(default)]
    segments: Vec<DiarizedSegment>,
    #[serde(default)]
    usage: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct DiarizedSegment {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    start: f32,
    #[serde(default)]
    end: f32,
    #[serde(default)]
    text: String,
    #[serde(default)]
    speaker: Option<String>,
}

impl OpenAiCompatibleTranscriptionProvider {
    /// Creates a provider; fails fast when the config is incomplete.
    pub fn new(config: TranscriptionConfig) -> Result<Self> {
        config.validate()?;
        let client = llm_suite_proxy::build_http_client_with_options(
            config.timeout_secs,
            config.proxy.as_deref(),
            &config.no_proxy,
            &llm_suite_proxy::HttpTransportOptions {
                connect_timeout_secs: config.connect_timeout_secs,
                danger_accept_invalid_certs: config.danger_accept_invalid_certs.unwrap_or(false),
            },
        )
        .map_err(|err| TranscriptionError::Config(err.to_string()))?;
        Ok(Self { config, client })
    }

    /// Returns the provider config.
    pub fn config(&self) -> &TranscriptionConfig {
        &self.config
    }

    /// The `response_format` value this request needs.
    ///
    /// Two promotions happen here, both to avoid silently dropping data:
    /// `diarization` forces `diarized_json` (the only shape with speakers),
    /// and asking for timestamps on plain `json` promotes the request to
    /// `verbose_json` (plain `json` has no field to carry them).
    fn wire_format(request: &TranscriptionRequest) -> &'static str {
        if request.diarization {
            return DIARIZED_JSON;
        }
        if request.timestamps != TimestampGranularity::None
            && request.format == TranscriptFormat::Json
        {
            return TranscriptFormat::VerboseJson.wire_name();
        }
        request.format.wire_name()
    }

    /// Encodes the multipart body.
    ///
    /// Field order is fixed and asserted by the tests: `file` first (servers
    /// probe the extension), then the scalar knobs, then the repeated
    /// granularity fields, then `stream`.
    fn build_multipart(
        &self,
        request: &TranscriptionRequest,
        audio: &[u8],
        stream: bool,
    ) -> MultipartBody {
        let mut parts = vec![
            MultipartPart::file(
                "file",
                request.audio.filename_or_default(),
                request.audio.media_type(),
                audio.to_vec(),
            ),
            MultipartPart::text(
                "model",
                request.model.as_deref().unwrap_or(&self.config.model),
            ),
            MultipartPart::text("response_format", Self::wire_format(request)),
        ];
        if let Some(language) = request.language.as_deref() {
            parts.push(MultipartPart::text("language", language));
        }
        if let Some(prompt) = request.prompt.as_deref() {
            parts.push(MultipartPart::text("prompt", prompt));
        }
        if let Some(temperature) = request.temperature {
            parts.push(MultipartPart::text("temperature", temperature.to_string()));
        }
        match request.timestamps {
            TimestampGranularity::None => {}
            TimestampGranularity::Word => {
                parts.push(MultipartPart::text("timestamp_granularities[]", "word"));
            }
            TimestampGranularity::Segment => {
                parts.push(MultipartPart::text("timestamp_granularities[]", "segment"));
            }
        }
        if stream {
            parts.push(MultipartPart::text("stream", "true"));
        }
        build_multipart(&llm_suite_common::media::new_boundary(), &parts)
    }

    /// Sends a request and returns the open response.
    async fn send(&self, body: &MultipartBody) -> Result<reqwest::Response> {
        let mut outgoing = self
            .client
            .post(&self.config.base_url)
            .header(reqwest::header::CONTENT_TYPE, &body.content_type)
            .body(body.body.clone());
        if let Some(api_key) = self.config.api_key.as_deref() {
            outgoing = match self.config.api_key_header.as_deref() {
                // Azure and ElevenLabs name their own header; the value is
                // sent bare.
                Some(header) if !header.eq_ignore_ascii_case("authorization") => {
                    outgoing.header(header, api_key)
                }
                _ => outgoing.bearer_auth(api_key),
            };
        }
        for (name, value) in &self.config.headers {
            outgoing = outgoing.header(name, value);
        }
        if !self.config.query_params.is_empty() {
            outgoing = outgoing.query(&self.config.query_params);
        }
        let response = outgoing.send().await.map_err(TranscriptionError::from)?;
        if !response.status().is_success() {
            return Err(llm_suite_common::provider_error_from_response(response).await);
        }
        Ok(response)
    }

    /// Parses a finished response body according to the requested shape.
    fn parse_body(
        &self,
        request: &TranscriptionRequest,
        body: &[u8],
    ) -> Result<TranscriptionResult> {
        let wire = Self::wire_format(request);
        if wire == TranscriptFormat::Text.wire_name()
            || wire == TranscriptFormat::Srt.wire_name()
            || wire == TranscriptFormat::Vtt.wire_name()
        {
            let text = String::from_utf8_lossy(body).to_string();
            let mut result = TranscriptionResult::text(text.clone());
            result.raw = Some(text);
            return Ok(result);
        }
        if wire == DIARIZED_JSON {
            let decoded: DiarizedResponse = serde_json::from_slice(body)
                .map_err(|err| TranscriptionError::Decode(err.to_string()))?;
            let speakers = decoded
                .segments
                .iter()
                .filter_map(|segment| {
                    segment.speaker.as_ref().map(|speaker| SpeakerSegment {
                        speaker: speaker.clone(),
                        start: segment.start,
                        end: segment.end,
                        text: segment.text.clone(),
                    })
                })
                .collect::<Vec<_>>();
            let segments = decoded
                .segments
                .into_iter()
                .map(|segment| TranscriptionSegment {
                    id: segment.id.and_then(|id| id.parse().ok()),
                    start: segment.start,
                    end: segment.end,
                    text: segment.text,
                    avg_logprob: None,
                    no_speech_prob: None,
                    speaker: segment.speaker,
                })
                .collect();
            return Ok(TranscriptionResult {
                text: decoded.text,
                language: None,
                duration_secs: decoded.duration,
                segments,
                words: Vec::new(),
                speakers,
                usage: decoded.usage.as_ref().and_then(parse_usage),
                raw: None,
            });
        }
        if wire == TranscriptFormat::VerboseJson.wire_name() {
            let decoded: VerboseResponse = serde_json::from_slice(body)
                .map_err(|err| TranscriptionError::Decode(err.to_string()))?;
            return Ok(TranscriptionResult {
                text: decoded.text,
                language: decoded.language,
                duration_secs: decoded.duration,
                segments: decoded
                    .segments
                    .into_iter()
                    .map(|segment| TranscriptionSegment {
                        id: segment.id,
                        start: segment.start,
                        end: segment.end,
                        text: segment.text,
                        avg_logprob: segment.avg_logprob,
                        no_speech_prob: segment.no_speech_prob,
                        speaker: None,
                    })
                    .collect(),
                words: decoded
                    .words
                    .into_iter()
                    .map(|word| TranscriptionWord {
                        word: word.word,
                        start: word.start,
                        end: word.end,
                        speaker: None,
                    })
                    .collect(),
                speakers: Vec::new(),
                usage: decoded.usage.as_ref().and_then(parse_usage),
                raw: None,
            });
        }
        let decoded: JsonResponse = serde_json::from_slice(body)
            .map_err(|err| TranscriptionError::Decode(err.to_string()))?;
        Ok(TranscriptionResult {
            text: decoded.text,
            language: decoded.language,
            duration_secs: decoded.duration,
            segments: Vec::new(),
            words: Vec::new(),
            speakers: Vec::new(),
            usage: decoded.usage.as_ref().and_then(parse_usage),
            raw: None,
        })
    }
}

#[async_trait]
impl TranscriptionProvider for OpenAiCompatibleTranscriptionProvider {
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult> {
        if !FORMATS.contains(&request.format) {
            return Err(TranscriptionError::InvalidRequest(format!(
                "response format {:?} is not supported by this provider",
                request.format
            )));
        }
        let audio = llm_suite_common::media::read_audio(&request.audio).await?;
        let body = self.build_multipart(request, &audio, false);
        let response = self.send(&body).await?;
        let bytes = response.bytes().await.map_err(TranscriptionError::from)?;
        self.parse_body(request, &bytes)
    }

    async fn transcribe_stream(&self, request: &TranscriptionRequest) -> Result<TranscriptStream> {
        if request.diarization {
            return Err(TranscriptionError::InvalidRequest(
                "diarized transcription is not available as a stream; drop the diarization \
                 flag or use the non-streaming call"
                    .to_string(),
            ));
        }
        if !matches!(
            request.format,
            TranscriptFormat::Json | TranscriptFormat::Text
        ) {
            return Err(TranscriptionError::InvalidRequest(format!(
                "streaming transcription only supports json or text output, not {:?}",
                request.format
            )));
        }
        let audio = llm_suite_common::media::read_audio(&request.audio).await?;
        let body = self.build_multipart(request, &audio, true);
        let response = self.send(&body).await?;
        Ok(TranscriptStream::sse(response))
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn protocol_name(&self) -> &'static str {
        "openai-compatible"
    }

    fn supported_formats(&self) -> &'static [TranscriptFormat] {
        &FORMATS
    }

    fn supports_diarization(&self) -> bool {
        // `diarized_json` is served by the gpt-4o-transcribe-diarize family;
        // other models on the same endpoint answer 400, which the caller sees
        // as a provider error.
        true
    }

    fn supports_timestamps(&self) -> bool {
        true
    }
}

/// Splits a multipart body into its parts for assertions in tests.
///
/// Kept here rather than in `common` because it is a test helper: the encoder
/// has no business parsing what it produced.
#[cfg(test)]
fn multipart_field_order(body: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(body);
    text.split("\r\n")
        .filter_map(|line| line.strip_prefix("Content-Disposition: form-data; name=\""))
        .map(|rest| rest.split('"').next().unwrap_or_default().to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::{AudioFormat, AudioInput, AudioUsage};

    fn provider() -> OpenAiCompatibleTranscriptionProvider {
        OpenAiCompatibleTranscriptionProvider::new(TranscriptionConfig::openai(
            "sk-test",
            "whisper-1",
        ))
        .expect("valid config")
    }

    fn request() -> TranscriptionRequest {
        TranscriptionRequest::new(AudioInput::bytes(
            b"RIFF\0\0\0\0WAVE".to_vec(),
            AudioFormat::Wav,
        ))
    }

    #[test]
    fn requires_a_complete_config() {
        let mut config = TranscriptionConfig::openai("sk-test", "whisper-1");
        config.base_url = String::new();
        assert!(OpenAiCompatibleTranscriptionProvider::new(config).is_err());
    }

    #[test]
    fn multipart_fields_keep_their_order() {
        let provider = provider();
        let request = request()
            .with_language("zh")
            .with_prompt("llm-suite")
            .with_temperature(0.2)
            .with_timestamps(TimestampGranularity::Word);
        let body = provider.build_multipart(&request, b"RIFF", false);
        assert_eq!(
            multipart_field_order(&body.body),
            vec![
                "file",
                "model",
                "response_format",
                "language",
                "prompt",
                "temperature",
                "timestamp_granularities[]"
            ]
        );
        assert!(
            body.content_type
                .starts_with("multipart/form-data; boundary=llm-suite-"),
            "{}",
            body.content_type
        );

        let streamed = provider.build_multipart(&request, b"RIFF", true);
        assert_eq!(
            multipart_field_order(&streamed.body)
                .last()
                .map(String::as_str),
            Some("stream")
        );
    }

    #[test]
    fn timestamp_granularity_and_diarization_promote_the_response_format() {
        let provider = provider();
        let json = request();
        assert_eq!(
            OpenAiCompatibleTranscriptionProvider::wire_format(&json),
            "json"
        );

        let verbose = request().with_timestamps(TimestampGranularity::Segment);
        assert_eq!(
            OpenAiCompatibleTranscriptionProvider::wire_format(&verbose),
            "verbose_json",
            "json cannot carry segments, so the request is promoted"
        );

        let kept = request().with_format(TranscriptFormat::Vtt);
        assert_eq!(
            OpenAiCompatibleTranscriptionProvider::wire_format(&kept),
            "vtt"
        );

        let diarized = request().with_diarization();
        assert_eq!(
            OpenAiCompatibleTranscriptionProvider::wire_format(&diarized),
            "diarized_json"
        );

        let body = provider.build_multipart(&diarized, b"RIFF", false);
        assert!(String::from_utf8_lossy(&body.body).contains("diarized_json"));
    }

    #[test]
    fn json_responses_carry_text_and_usage() {
        let provider = provider();
        let result = provider
            .parse_body(
                &request(),
                br#"{"text":"hello","language":"en","usage":{"type":"duration","seconds":3.5}}"#,
            )
            .expect("parse");
        assert_eq!(result.text, "hello");
        assert_eq!(result.language.as_deref(), Some("en"));
        assert_eq!(result.usage.and_then(AudioUsage::duration_secs), Some(3.5));
        assert!(result.raw.is_none());
    }

    #[test]
    fn text_and_subtitle_responses_are_kept_verbatim() {
        let provider = provider();
        let vtt = b"WEBVTT\n\n00:00.000 --> 00:01.000\nhello";
        let result = provider
            .parse_body(&request().with_format(TranscriptFormat::Vtt), vtt)
            .expect("parse");
        assert_eq!(result.text.as_bytes(), vtt);
        assert_eq!(
            result.subtitles(),
            Some("WEBVTT\n\n00:00.000 --> 00:01.000\nhello")
        );

        let srt = b"1\n00:00:00,000 --> 00:00:01,000\nhello\n";
        let result = provider
            .parse_body(&request().with_format(TranscriptFormat::Srt), srt)
            .expect("parse");
        assert_eq!(result.raw.as_deref().map(str::as_bytes), Some(&srt[..]));
    }

    #[test]
    fn verbose_responses_carry_segments_words_and_token_usage() {
        let provider = provider();
        let body = serde_json::json!({
            "text": "hello world",
            "language": "en",
            "duration": 2.0,
            "segments": [{"id": 0, "start": 0.0, "end": 2.0, "text": "hello world", "avg_logprob": -0.2, "no_speech_prob": 0.01}],
            "words": [{"word": "hello", "start": 0.0, "end": 1.0}],
            "usage": {"type": "tokens", "input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        });
        let result = provider
            .parse_body(
                &request().with_timestamps(TimestampGranularity::Word),
                serde_json::to_vec(&body).expect("encode").as_slice(),
            )
            .expect("parse");
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.segments[0].avg_logprob, Some(-0.2));
        assert_eq!(result.words.len(), 1);
        assert_eq!(result.words[0].word, "hello");
        assert_eq!(result.usage.and_then(AudioUsage::total_tokens), Some(12));
    }

    #[test]
    fn diarized_responses_produce_speaker_turns() {
        let provider = provider();
        let body = serde_json::json!({
            "text": "hi there",
            "duration": 3.0,
            "segments": [
                {"id": "0", "start": 0.0, "end": 1.0, "text": "hi", "speaker": "A"},
                {"id": "1", "start": 1.0, "end": 3.0, "text": "there", "speaker": "B"}
            ],
            "usage": {"type": "duration", "seconds": 3.0}
        });
        let result = provider
            .parse_body(
                &request().with_diarization(),
                serde_json::to_vec(&body).expect("encode").as_slice(),
            )
            .expect("parse");
        assert_eq!(result.speakers.len(), 2);
        assert_eq!(result.speakers[1].speaker, "B");
        assert_eq!(result.segments[1].speaker.as_deref(), Some("B"));
        assert_eq!(result.segments[0].id, Some(0));
    }

    #[test]
    fn malformed_responses_fail_as_decode_errors() {
        let provider = provider();
        let error = provider
            .parse_body(&request(), b"not json")
            .expect_err("must fail");
        assert!(matches!(error, TranscriptionError::Decode(_)));

        // A missing `text` is a valid JSON object with an empty transcript,
        // not a decode failure: some servers omit it for silent audio.
        let result = provider.parse_body(&request(), b"{}").expect("parse");
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn streaming_rejects_shapes_it_cannot_deliver() {
        let provider = provider();
        let diarized = request().with_diarization();
        assert!(provider.transcribe_stream(&diarized).await.is_err());

        let srt = request().with_format(TranscriptFormat::Srt);
        assert!(provider.transcribe_stream(&srt).await.is_err());
    }
}
