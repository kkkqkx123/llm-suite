//! ElevenLabs speech-to-text transport.
//!
//! `POST /v1/speech-to-text` takes a multipart body (`file`, `model_id`,
//! `language_code`, `diarize`) and authenticates with `xi-api-key`. The
//! transcript comes back as its own JSON shape with a `words[]` array that
//! already carries timings and, when `diarize=true`, a `speaker_id` per word.
//!
//! ElevenLabs reports no usage object. Its billing unit is the audio
//! duration, and the last word's `end` is the only duration the response
//! carries, so that is what the result reports — a derived number, and the
//! docs say so.

use async_trait::async_trait;
use serde::Deserialize;

use crate::config::TranscriptionConfig;
use crate::error::{Result, TranscriptionError};
use crate::provider::TranscriptionProvider;
use crate::types::{
    TranscriptFormat, TranscriptionRequest, TranscriptionResult, TranscriptionWord,
};
use llm_suite_common::{build_multipart, MultipartPart};
use llm_suite_types::{AudioSource, AudioUsage};

/// The only response shape this provider serves.
pub const FORMATS: [TranscriptFormat; 1] = [TranscriptFormat::Json];

/// Provider for the ElevenLabs speech-to-text API.
pub struct ElevenLabsTranscriptionProvider {
    config: TranscriptionConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for ElevenLabsTranscriptionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElevenLabsTranscriptionProvider")
            .field("model", &self.config.model)
            .field("base_url", &self.config.base_url)
            .finish()
    }
}

#[derive(Debug, Deserialize)]
struct SpeechToTextResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language_code: Option<String>,
    #[serde(default)]
    words: Vec<SpeechToTextWord>,
}

#[derive(Debug, Deserialize)]
struct SpeechToTextWord {
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: Option<f32>,
    #[serde(default)]
    end: Option<f32>,
    /// `word` or `spacing`; only words carry timing worth keeping.
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    speaker_id: Option<String>,
}

impl ElevenLabsTranscriptionProvider {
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

    /// Build the ordered form fields, shared by the in-memory and streaming
    /// encoders so both produce byte-identical bodies.
    fn build_parts(
        &self,
        request: &TranscriptionRequest,
        file_body: Vec<u8>,
    ) -> Vec<MultipartPart> {
        let mut parts = vec![
            MultipartPart::file(
                "file",
                request.audio.filename_or_default(),
                request.audio.media_type(),
                file_body,
            ),
            MultipartPart::text(
                "model_id",
                request.model.as_deref().unwrap_or(&self.config.model),
            ),
        ];
        if let Some(language) = request.language.as_deref() {
            parts.push(MultipartPart::text("language_code", language));
        }
        if request.diarization {
            parts.push(MultipartPart::text("diarize", "true"));
        }
        parts
    }

    fn build_multipart(
        &self,
        request: &TranscriptionRequest,
        audio: &[u8],
    ) -> llm_suite_common::MultipartBody {
        let parts = self.build_parts(request, audio.to_vec());
        build_multipart(&llm_suite_common::media::new_boundary(), &parts)
    }

    fn parse_body(&self, body: &[u8]) -> Result<TranscriptionResult> {
        let decoded: SpeechToTextResponse = serde_json::from_slice(body)
            .map_err(|err| TranscriptionError::Decode(err.to_string()))?;
        let words = decoded
            .words
            .iter()
            .filter(|word| word.kind.as_deref() != Some("spacing"))
            .map(|word| TranscriptionWord {
                word: word.text.clone(),
                start: word.start.unwrap_or(0.0),
                end: word.end.unwrap_or(0.0),
                speaker: word.speaker_id.clone(),
            })
            .collect::<Vec<_>>();
        let duration = words
            .iter()
            .map(|word| word.end)
            .fold(None::<f32>, |max, end| {
                Some(max.map_or(end, |max| max.max(end)))
            });
        Ok(TranscriptionResult {
            text: decoded.text,
            language: decoded.language_code,
            duration_secs: duration,
            segments: Vec::new(),
            words,
            speakers: Vec::new(),
            // Derived from the transcript, not reported by the endpoint.
            usage: duration.map(|seconds| AudioUsage::Duration { seconds }),
            raw: None,
        })
    }
}

#[async_trait]
impl TranscriptionProvider for ElevenLabsTranscriptionProvider {
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult> {
        if !FORMATS.contains(&request.format) {
            return Err(TranscriptionError::InvalidRequest(format!(
                "elevenlabs returns its own JSON shape and cannot emit {:?}",
                request.format
            )));
        }
        if request.prompt.is_some() {
            return Err(TranscriptionError::InvalidRequest(
                "elevenlabs speech-to-text has no free-form prompt parameter".to_string(),
            ));
        }
        let mut outgoing = self.client.post(&self.config.base_url);
        if let Some(streaming) =
            llm_suite_common::media::StreamingMultipart::should_stream(&request.audio)?
                .then(|| {
                    let AudioSource::Path { path } = &request.audio.source else {
                        return None;
                    };
                    let parts = self.build_parts(request, Vec::new());
                    let boundary = llm_suite_common::media::new_boundary();
                    Some((path.clone(), parts, boundary))
                })
                .flatten()
        {
            let (path, parts, boundary) = streaming;
            let streaming = llm_suite_common::media::StreamingMultipart::new(
                &boundary,
                &parts,
                path,
                request.audio.format,
            )
            .await?;
            outgoing = outgoing
                .header(reqwest::header::CONTENT_TYPE, streaming.content_type())
                .header(reqwest::header::CONTENT_LENGTH, streaming.content_length())
                .body(streaming.into_body());
        } else {
            let audio = llm_suite_common::media::read_audio(&request.audio).await?;
            let body = self.build_multipart(request, &audio);
            outgoing = outgoing
                .header(reqwest::header::CONTENT_TYPE, &body.content_type)
                .body(body.body);
        }
        if let Some(api_key) = self.config.api_key.as_deref() {
            outgoing = match self.config.api_key_header.as_deref() {
                Some(header) => outgoing.header(header, api_key),
                None => outgoing.bearer_auth(api_key),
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
        let bytes = response.bytes().await.map_err(TranscriptionError::from)?;
        self.parse_body(&bytes)
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn protocol_name(&self) -> &'static str {
        "elevenlabs"
    }

    fn supported_formats(&self) -> &'static [TranscriptFormat] {
        &FORMATS
    }

    fn supports_diarization(&self) -> bool {
        true
    }

    fn supports_timestamps(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::{AudioFormat, AudioInput};

    fn provider() -> ElevenLabsTranscriptionProvider {
        ElevenLabsTranscriptionProvider::new(TranscriptionConfig::elevenlabs(
            "xi-test",
            "scribe_v1",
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
    fn multipart_uses_the_vendor_field_names() {
        let provider = provider();
        let body =
            provider.build_multipart(&request().with_language("en").with_diarization(), b"x");
        let text = String::from_utf8_lossy(&body.body);
        assert!(text.contains("name=\"file\""), "{text}");
        assert!(text.contains("name=\"model_id\""), "{text}");
        assert!(text.contains("scribe_v1"), "{text}");
        assert!(text.contains("name=\"language_code\""), "{text}");
        assert!(text.contains("name=\"diarize\""), "{text}");
        assert!(!text.contains("name=\"model\""), "{text}");
    }

    #[test]
    fn parses_words_and_derives_the_duration() {
        let provider = provider();
        let body = serde_json::json!({
            "language_code": "en",
            "text": "hi there",
            "words": [
                {"text": "hi", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0"},
                {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing"},
                {"text": "there", "start": 0.5, "end": 2.25, "type": "word", "speaker_id": "speaker_1"}
            ]
        });
        let result = provider
            .parse_body(serde_json::to_vec(&body).expect("encode").as_slice())
            .expect("parse");
        assert_eq!(result.text, "hi there");
        assert_eq!(result.language.as_deref(), Some("en"));
        assert_eq!(result.words.len(), 2, "spacing entries are dropped");
        assert_eq!(result.words[1].speaker.as_deref(), Some("speaker_1"));
        assert_eq!(result.duration_secs, Some(2.25));
        assert_eq!(result.usage.and_then(AudioUsage::duration_secs), Some(2.25));
    }

    #[test]
    fn a_response_without_words_reports_no_usage() {
        let provider = provider();
        let result = provider.parse_body(br#"{"text":""}"#).expect("parse");
        assert!(result.is_empty());
        assert!(result.usage.is_none(), "no duration can be derived");
    }

    #[tokio::test]
    async fn unsupported_requests_fail_before_the_wire() {
        let provider = provider();
        assert!(provider
            .transcribe(&request().with_format(TranscriptFormat::Vtt))
            .await
            .is_err());
        assert!(provider
            .transcribe(&request().with_prompt("hint"))
            .await
            .is_err());
    }
}
