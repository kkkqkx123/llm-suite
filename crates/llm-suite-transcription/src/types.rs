//! Request and result types for speech-to-text.
//!
//! One request type and one result type for every `response_format`: the
//! result carries the parsed fields *and* the raw body of a non-JSON answer,
//! so a caller asking for SRT gets its subtitles without losing the parts a
//! parser might have dropped.

use serde::{Deserialize, Serialize};

use llm_suite_types::{AudioInput, AudioUsage};

/// Shape of the transcript the endpoint should return.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptFormat {
    /// `{"text": "..."}`.
    #[default]
    Json,
    /// Plain text.
    Text,
    /// SubRip subtitles.
    Srt,
    /// WebVTT subtitles.
    Vtt,
    /// JSON with `language`, `duration`, `segments[]` and `words[]`.
    VerboseJson,
}

impl TranscriptFormat {
    /// The `response_format` value on the wire.
    pub const fn wire_name(self) -> &'static str {
        match self {
            TranscriptFormat::Json => "json",
            TranscriptFormat::Text => "text",
            TranscriptFormat::Srt => "srt",
            TranscriptFormat::Vtt => "vtt",
            TranscriptFormat::VerboseJson => "verbose_json",
        }
    }

    /// Whether the body is JSON (as opposed to text/subtitles).
    pub const fn is_json(self) -> bool {
        matches!(self, TranscriptFormat::Json | TranscriptFormat::VerboseJson)
    }
}

/// Which timestamps the transcript should carry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestampGranularity {
    /// Text only.
    #[default]
    None,
    /// `words[]` with start/end times.
    Word,
    /// `segments[]` with start/end times.
    Segment,
}

/// One transcription request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionRequest {
    /// Audio to transcribe.
    pub audio: AudioInput,
    /// Model override; `None` uses the configured model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// ISO-639-1 language hint; absent lets the endpoint detect it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Vocabulary/context hint (proper nouns, expected spellings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Sampling temperature where the endpoint supports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Requested timestamp granularity.
    #[serde(default)]
    pub timestamps: TimestampGranularity,
    /// Ask for speaker separation.
    #[serde(default)]
    pub diarization: bool,
    /// Requested response shape.
    #[serde(default)]
    pub format: TranscriptFormat,
}

impl TranscriptionRequest {
    /// Request transcribing `audio` as plain JSON.
    pub fn new(audio: AudioInput) -> Self {
        Self {
            audio,
            model: None,
            language: None,
            prompt: None,
            temperature: None,
            timestamps: TimestampGranularity::None,
            diarization: false,
            format: TranscriptFormat::Json,
        }
    }

    /// Overrides the model.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the language hint.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Sets the prompt hint.
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Requests timestamps at the given granularity.
    pub fn with_timestamps(mut self, timestamps: TimestampGranularity) -> Self {
        self.timestamps = timestamps;
        self
    }

    /// Requests speaker separation.
    pub fn with_diarization(mut self) -> Self {
        self.diarization = true;
        self
    }

    /// Sets the response shape.
    pub fn with_format(mut self, format: TranscriptFormat) -> Self {
        self.format = format;
        self
    }
}

/// One timed segment of the transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    /// Provider segment id, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u32>,
    pub start: f32,
    pub end: f32,
    pub text: String,
    /// Average log probability of the segment; very low values mark a
    /// hallucinated segment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_logprob: Option<f32>,
    /// Probability that the segment contains no speech at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_speech_prob: Option<f32>,
    /// Speaker label when the endpoint diarized the segment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// One timed word of the transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionWord {
    pub word: String,
    pub start: f32,
    pub end: f32,
    /// Speaker label when the endpoint attributed the word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// One speaker turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerSegment {
    pub speaker: String,
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// Result of a transcription call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// Full transcript text.
    pub text: String,
    /// Detected or requested language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Input audio duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<f32>,
    /// Timed segments, when requested and supported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<TranscriptionSegment>,
    /// Timed words, when requested and supported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<TranscriptionWord>,
    /// Speaker turns, when requested and supported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<SpeakerSegment>,
    /// Billing unit the endpoint reported. Absent when it reported none, which
    /// is different from "zero tokens".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<AudioUsage>,
    /// Raw body of a non-JSON response (text/SRT/VTT), kept verbatim so a
    /// caller that wants the subtitles as delivered still has them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
}

impl TranscriptionResult {
    /// Result carrying only the transcript text.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// Whether the endpoint returned no text at all.
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// Subtitle text, or `None` when the response was JSON.
    pub fn subtitles(&self) -> Option<&str> {
        self.raw.as_deref()
    }
}

/// Parses a provider `usage` object into the shared audio unit.
///
/// OpenAI tags the object with `type`; `duration` is billed per second of
/// audio and `tokens` per token (with the audio/text split under
/// `input_token_details`). An unrecognized shape yields `None` rather than a
/// zeroed usage: "the provider reported nothing" and "the request was free"
/// must not look the same in a ledger.
pub(crate) fn parse_usage(value: &serde_json::Value) -> Option<AudioUsage> {
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("duration") => value
            .get("seconds")
            .and_then(serde_json::Value::as_f64)
            .map(|seconds| AudioUsage::Duration {
                seconds: seconds as f32,
            }),
        Some("tokens") => {
            let field = |name: &str| {
                value
                    .get(name)
                    .and_then(serde_json::Value::as_u64)
                    .map(|count| count.min(u64::from(u32::MAX)) as u32)
                    .unwrap_or(0)
            };
            let details = value.get("input_token_details");
            let detail = |name: &str| {
                details
                    .and_then(|details| details.get(name))
                    .and_then(serde_json::Value::as_u64)
                    .map(|count| count.min(u64::from(u32::MAX)) as u32)
            };
            Some(AudioUsage::Tokens {
                input_tokens: field("input_tokens"),
                output_tokens: field("output_tokens"),
                total_tokens: field("total_tokens"),
                audio_tokens: detail("audio_tokens"),
                text_tokens: detail("text_tokens"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::AudioFormat;

    #[test]
    fn formats_use_the_wire_names() {
        assert_eq!(TranscriptFormat::Json.wire_name(), "json");
        assert_eq!(TranscriptFormat::VerboseJson.wire_name(), "verbose_json");
        assert_eq!(TranscriptFormat::Srt.wire_name(), "srt");
        assert!(TranscriptFormat::VerboseJson.is_json());
        assert!(!TranscriptFormat::Vtt.is_json());
    }

    #[test]
    fn request_defaults_are_the_openai_defaults() {
        let request = TranscriptionRequest::new(AudioInput::bytes(
            b"RIFF\0\0\0\0WAVE".to_vec(),
            AudioFormat::Wav,
        ));
        assert_eq!(request.format, TranscriptFormat::Json);
        assert_eq!(request.timestamps, TimestampGranularity::None);
        assert!(!request.diarization);
        assert!(request.model.is_none());
    }

    #[test]
    fn builders_set_the_optional_fields() {
        let request = TranscriptionRequest::new(AudioInput::path("/tmp/a.mp3", AudioFormat::Mp3))
            .with_model("whisper-1")
            .with_language("zh")
            .with_prompt("llm-suite")
            .with_temperature(0.2)
            .with_timestamps(TimestampGranularity::Word)
            .with_diarization()
            .with_format(TranscriptFormat::Vtt);
        assert_eq!(request.model.as_deref(), Some("whisper-1"));
        assert_eq!(request.language.as_deref(), Some("zh"));
        assert_eq!(request.timestamps, TimestampGranularity::Word);
        assert!(request.diarization);
        assert_eq!(request.format, TranscriptFormat::Vtt);
    }

    #[test]
    fn result_keeps_raw_subtitles() {
        let mut result = TranscriptionResult::text("hello");
        result.raw = Some("WEBVTT\n\n00:00.000 --> 00:01.000\nhello".to_string());
        assert_eq!(result.subtitles(), result.raw.as_deref());
        assert!(!result.is_empty());
    }

    #[test]
    fn usage_parses_both_billing_units() {
        let duration = parse_usage(&serde_json::json!({
            "type": "duration",
            "seconds": 12.5
        }))
        .expect("duration usage");
        assert_eq!(duration.duration_secs(), Some(12.5));
        assert_eq!(duration.total_tokens(), None);

        let tokens = parse_usage(&serde_json::json!({
            "type": "tokens",
            "input_tokens": 120,
            "output_tokens": 8,
            "total_tokens": 128,
            "input_token_details": {"audio_tokens": 110, "text_tokens": 10}
        }))
        .expect("token usage");
        assert_eq!(tokens.total_tokens(), Some(128));
        match tokens {
            AudioUsage::Tokens {
                audio_tokens,
                text_tokens,
                ..
            } => {
                assert_eq!(audio_tokens, Some(110));
                assert_eq!(text_tokens, Some(10));
            }
            other => panic!("unexpected usage: {other:?}"),
        }

        // Unknown shapes stay unknown instead of becoming a zero bill.
        assert!(parse_usage(&serde_json::json!({"type": "credits", "amount": 3})).is_none());
        assert!(parse_usage(&serde_json::json!({})).is_none());
    }
}
