//! Deepgram transcription transport.
//!
//! Deepgram does not speak the OpenAI contract at all: the audio travels as
//! the **raw request body** (not multipart), the parameters are **query
//! parameters** (`model`, `language`, `diarize`, `smart_format`), the
//! credential is `Authorization: Token <key>`, and the transcript comes back
//! under `results.channels[0].alternatives[0]`.
//!
//! Because the response shape is Deepgram's own, this provider only offers
//! [`TranscriptFormat::Json`]; asking for SRT fails before the upload instead
//! of producing a 400 (or worse, a JSON blob saved as `.srt`).

use async_trait::async_trait;
use serde::Deserialize;

use crate::config::TranscriptionConfig;
use crate::error::{Result, TranscriptionError};
use crate::provider::TranscriptionProvider;
use crate::types::{
    TranscriptFormat, TranscriptionRequest, TranscriptionResult, TranscriptionSegment,
    TranscriptionWord,
};
use llm_suite_types::AudioUsage;

/// The only response shape this provider serves.
pub const FORMATS: [TranscriptFormat; 1] = [TranscriptFormat::Json];

/// Provider for the Deepgram prerecorded-audio API (`POST /v1/listen`).
pub struct DeepgramTranscriptionProvider {
    config: TranscriptionConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for DeepgramTranscriptionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepgramTranscriptionProvider")
            .field("model", &self.config.model)
            .field("base_url", &self.config.base_url)
            .finish()
    }
}

#[derive(Debug, Deserialize)]
struct ListenResponse {
    #[serde(default)]
    metadata: Option<ListenMetadata>,
    #[serde(default)]
    results: Option<ListenResults>,
}

#[derive(Debug, Deserialize)]
struct ListenMetadata {
    #[serde(default)]
    duration: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct ListenResults {
    #[serde(default)]
    channels: Vec<ListenChannel>,
}

#[derive(Debug, Deserialize)]
struct ListenChannel {
    #[serde(default)]
    alternatives: Vec<ListenAlternative>,
}

#[derive(Debug, Deserialize)]
struct ListenAlternative {
    #[serde(default)]
    transcript: String,
    #[serde(default)]
    words: Vec<ListenWord>,
}

#[derive(Debug, Deserialize)]
struct ListenWord {
    #[serde(default)]
    word: String,
    #[serde(default)]
    punctuated_word: Option<String>,
    #[serde(default)]
    start: f32,
    #[serde(default)]
    end: f32,
    /// Present when `diarize=true`.
    #[serde(default)]
    speaker: Option<u32>,
}

impl DeepgramTranscriptionProvider {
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

    /// Query parameters for one request.
    ///
    /// `smart_format` and `punctuate` are on by default: without them the
    /// transcript has no capitals and no sentence breaks, which surprises
    /// every caller that compares it with the OpenAI output.
    fn query_params(&self, request: &TranscriptionRequest) -> Vec<(String, String)> {
        let mut params = vec![
            (
                "model".to_string(),
                request
                    .model
                    .clone()
                    .unwrap_or_else(|| self.config.model.clone()),
            ),
            ("smart_format".to_string(), "true".to_string()),
            ("punctuate".to_string(), "true".to_string()),
        ];
        if let Some(language) = request.language.as_deref() {
            params.push(("language".to_string(), language.to_string()));
        }
        if request.diarization {
            params.push(("diarize".to_string(), "true".to_string()));
        }
        // Profile-level parameters are applied first so the structured ones
        // win on a name clash.
        let mut merged = self
            .config
            .query_params
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<Vec<_>>();
        for (name, value) in params {
            if let Some(existing) = merged.iter_mut().find(|(key, _)| *key == name) {
                existing.1 = value;
            } else {
                merged.push((name, value));
            }
        }
        merged
    }

    fn parse_body(&self, body: &[u8]) -> Result<TranscriptionResult> {
        let decoded: ListenResponse = serde_json::from_slice(body)
            .map_err(|err| TranscriptionError::Decode(err.to_string()))?;
        let alternative = decoded
            .results
            .and_then(|results| results.channels.into_iter().next())
            .and_then(|channel| channel.alternatives.into_iter().next())
            .ok_or_else(|| {
                TranscriptionError::Decode(
                    "deepgram response carried no results.channels[].alternatives[]".to_string(),
                )
            })?;
        let words = alternative
            .words
            .into_iter()
            .map(|word| TranscriptionWord {
                word: word.punctuated_word.unwrap_or(word.word),
                start: word.start,
                end: word.end,
                speaker: word.speaker.map(|speaker| speaker.to_string()),
            })
            .collect::<Vec<_>>();
        let duration = decoded.metadata.and_then(|metadata| metadata.duration);
        // Deepgram reports no usage object; its billing unit is the audio
        // duration, which `metadata.duration` is.
        let usage = duration.map(|seconds| AudioUsage::Duration { seconds });
        Ok(TranscriptionResult {
            text: alternative.transcript,
            language: None,
            duration_secs: duration,
            segments: Vec::new(),
            words,
            speakers: Vec::new(),
            usage,
            raw: None,
        })
    }
}

#[async_trait]
impl TranscriptionProvider for DeepgramTranscriptionProvider {
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult> {
        if !FORMATS.contains(&request.format) {
            return Err(TranscriptionError::InvalidRequest(format!(
                "deepgram returns its own JSON shape and cannot emit {:?}; \
                 use format Json or a provider that supports it",
                request.format
            )));
        }
        if request.prompt.is_some() {
            return Err(TranscriptionError::InvalidRequest(
                "deepgram has no free-form prompt parameter; use `keyterm` style query \
                 parameters through the profile instead"
                    .to_string(),
            ));
        }
        let mut outgoing = self
            .client
            .post(&self.config.base_url)
            .header(reqwest::header::CONTENT_TYPE, request.audio.media_type())
            .query(&self.query_params(request));
        // Large local files stream straight from disk; small/inline audio keeps
        // the original fully-read-then-send path.
        if let Some(streaming) =
            llm_suite_common::media::StreamingRawAudio::new(&request.audio).await?
        {
            outgoing = outgoing
                .header(reqwest::header::CONTENT_LENGTH, streaming.content_length())
                .body(streaming.into_body());
        } else {
            let audio = llm_suite_common::media::read_audio(&request.audio).await?;
            outgoing = outgoing.body(audio);
        }
        if let Some(api_key) = self.config.api_key.as_deref() {
            // Deepgram's scheme is `Token`, not `Bearer`. Sending the wrong
            // one answers 401 with no hint about why.
            outgoing = outgoing.header(reqwest::header::AUTHORIZATION, format!("Token {api_key}"));
        }
        for (name, value) in &self.config.headers {
            outgoing = outgoing.header(name, value);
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
        "deepgram"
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

/// Groups timed words into speaker turns.
///
/// Deepgram attributes speakers per word; the caller usually wants turns. The
/// helper is public because a host may want to build segments without
/// re-parsing the response.
pub fn speaker_turns(words: &[TranscriptionWord]) -> Vec<TranscriptionSegment> {
    let mut segments: Vec<TranscriptionSegment> = Vec::new();
    for word in words {
        let speaker = word.speaker.clone();
        match segments.last_mut() {
            Some(last) if last.speaker == speaker => {
                last.end = word.end;
                if !last.text.is_empty() {
                    last.text.push(' ');
                }
                last.text.push_str(&word.word);
            }
            _ => segments.push(TranscriptionSegment {
                id: Some(segments.len() as u32),
                start: word.start,
                end: word.end,
                text: word.word.clone(),
                avg_logprob: None,
                no_speech_prob: None,
                speaker,
            }),
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::{AudioFormat, AudioInput};

    fn provider() -> DeepgramTranscriptionProvider {
        DeepgramTranscriptionProvider::new(TranscriptionConfig::deepgram("dg-test", "nova-2"))
            .expect("valid config")
    }

    fn request() -> TranscriptionRequest {
        TranscriptionRequest::new(AudioInput::bytes(
            b"RIFF\0\0\0\0WAVE".to_vec(),
            AudioFormat::Wav,
        ))
    }

    #[test]
    fn query_carries_the_model_and_structured_flags() {
        let provider = provider();
        let params = provider.query_params(&request().with_language("zh").with_diarization());
        assert!(params.contains(&("model".to_string(), "nova-2".to_string())));
        assert!(params.contains(&("language".to_string(), "zh".to_string())));
        assert!(params.contains(&("diarize".to_string(), "true".to_string())));
        assert!(params.contains(&("smart_format".to_string(), "true".to_string())));

        // A profile-level parameter is kept unless a structured one overrides it.
        let mut config = TranscriptionConfig::deepgram("dg-test", "nova-2");
        config
            .query_params
            .insert("model".to_string(), "nova-3".to_string());
        config
            .query_params
            .insert("keyterm".to_string(), "llm".to_string());
        let provider = DeepgramTranscriptionProvider::new(config).expect("valid");
        let params = provider.query_params(&request());
        assert!(params.contains(&("model".to_string(), "nova-2".to_string())));
        assert!(params.contains(&("keyterm".to_string(), "llm".to_string())));
    }

    #[test]
    fn parses_channels_into_transcript_words_and_duration() {
        let provider = provider();
        let body = serde_json::json!({
            "metadata": {"duration": 7.5},
            "results": {"channels": [{"alternatives": [{
                "transcript": "hello there",
                "words": [
                    {"word": "hello", "punctuated_word": "Hello", "start": 0.0, "end": 0.5, "speaker": 0},
                    {"word": "there", "punctuated_word": "there", "start": 0.5, "end": 1.0, "speaker": 1}
                ]
            }]}]}
        });
        let result = provider
            .parse_body(serde_json::to_vec(&body).expect("encode").as_slice())
            .expect("parse");
        assert_eq!(result.text, "hello there");
        assert_eq!(result.duration_secs, Some(7.5));
        assert_eq!(result.words.len(), 2);
        assert_eq!(result.words[0].word, "Hello", "punctuated form wins");
        assert_eq!(result.words[1].speaker.as_deref(), Some("1"));
        assert_eq!(
            result.usage.and_then(AudioUsage::duration_secs),
            Some(7.5),
            "deepgram bills by audio duration"
        );
    }

    #[test]
    fn a_body_without_alternatives_is_a_decode_error() {
        let provider = provider();
        let error = provider
            .parse_body(br#"{"results":{"channels":[]}}"#)
            .expect_err("must fail");
        assert!(matches!(error, TranscriptionError::Decode(_)));
        assert!(error.to_string().contains("alternatives"), "{error}");
    }

    #[test]
    fn speaker_turns_group_consecutive_words() {
        let words = vec![
            TranscriptionWord {
                word: "hi".to_string(),
                start: 0.0,
                end: 0.2,
                speaker: Some("0".to_string()),
            },
            TranscriptionWord {
                word: "there".to_string(),
                start: 0.2,
                end: 0.4,
                speaker: Some("0".to_string()),
            },
            TranscriptionWord {
                word: "yes".to_string(),
                start: 0.6,
                end: 0.8,
                speaker: Some("1".to_string()),
            },
        ];
        let turns = speaker_turns(&words);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].text, "hi there");
        assert_eq!(turns[0].end, 0.4);
        assert_eq!(turns[1].speaker.as_deref(), Some("1"));
    }

    #[tokio::test]
    async fn unsupported_shapes_fail_before_the_wire() {
        let provider = provider();
        assert!(provider
            .transcribe(&request().with_format(TranscriptFormat::Srt))
            .await
            .is_err());
        assert!(provider
            .transcribe(&request().with_prompt("hint"))
            .await
            .is_err());
    }
}
