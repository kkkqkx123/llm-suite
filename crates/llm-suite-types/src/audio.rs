//! Audio assets shared by the transcription, speech and message layers.
//!
//! Audio is the one thing the two audio capabilities (speech-to-text and
//! text-to-speech) genuinely share: a container format, a payload source, a
//! result buffer and a usage unit. Everything that touches the network stays
//! in `llm-suite-transcription` / `llm-suite-speech`; everything that reads a
//! local file stays in `llm-suite-common`, because this crate is a
//! dependency-free protocol leaf.
//!
//! Usage is deliberately a discriminated union instead of a single number.
//! Providers bill audio in three incompatible units — per token
//! (`gpt-4o-transcribe`), per second of audio (`whisper-1`) and per character
//! synthesized (most TTS services). Converting one into another invents a
//! number no invoice will ever show, so the union keeps the provider's own
//! unit and the reporting layer decides what to do with it.

use serde::{Deserialize, Serialize};

/// Container (and, for raw streams, codec) of an audio payload.
///
/// The set is the union of what OpenAI accepts for transcription
/// (`flac`, `mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `ogg`, `wav`, `webm`) and
/// what it emits for synthesis (`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`),
/// so one enum describes both directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioFormat {
    Wav,
    Mp3,
    Mp4,
    M4a,
    Mpeg,
    Mpga,
    Flac,
    Ogg,
    Webm,
    Aac,
    Opus,
    /// Headerless 16-bit little-endian PCM (`response_format = "pcm"`).
    Pcm,
}

impl AudioFormat {
    /// Every format, in declaration order.
    pub const ALL: [AudioFormat; 12] = [
        AudioFormat::Wav,
        AudioFormat::Mp3,
        AudioFormat::Mp4,
        AudioFormat::M4a,
        AudioFormat::Mpeg,
        AudioFormat::Mpga,
        AudioFormat::Flac,
        AudioFormat::Ogg,
        AudioFormat::Webm,
        AudioFormat::Aac,
        AudioFormat::Opus,
        AudioFormat::Pcm,
    ];

    /// Lowercase extension without the dot, as the providers spell it.
    pub const fn extension(self) -> &'static str {
        match self {
            AudioFormat::Wav => "wav",
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Mp4 => "mp4",
            AudioFormat::M4a => "m4a",
            AudioFormat::Mpeg => "mpeg",
            AudioFormat::Mpga => "mpga",
            AudioFormat::Flac => "flac",
            AudioFormat::Ogg => "ogg",
            AudioFormat::Webm => "webm",
            AudioFormat::Aac => "aac",
            AudioFormat::Opus => "opus",
            AudioFormat::Pcm => "pcm",
        }
    }

    /// IANA media type used for multipart uploads and `Content-Type` checks.
    ///
    /// Several containers share a media type (`mp3` / `mpeg` / `mpga` are all
    /// `audio/mpeg`, `mp4` / `m4a` are both `audio/mp4`); the reverse lookup
    /// picks the audio-only member of each family.
    pub const fn media_type(self) -> &'static str {
        match self {
            AudioFormat::Wav => "audio/wav",
            AudioFormat::Mp3 | AudioFormat::Mpeg | AudioFormat::Mpga => "audio/mpeg",
            AudioFormat::Mp4 | AudioFormat::M4a => "audio/mp4",
            AudioFormat::Flac => "audio/flac",
            AudioFormat::Ogg => "audio/ogg",
            AudioFormat::Webm => "audio/webm",
            AudioFormat::Aac => "audio/aac",
            AudioFormat::Opus => "audio/opus",
            AudioFormat::Pcm => "audio/pcm",
        }
    }

    /// Format of a filename extension (case-insensitive, `jpeg`-style aliases
    /// included). Unknown extensions yield `None`: the caller must state the
    /// format rather than receive a guess.
    pub fn from_extension(extension: &str) -> Option<Self> {
        let extension = extension
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase();
        let format = match extension.as_str() {
            "wav" | "wave" => AudioFormat::Wav,
            "mp3" => AudioFormat::Mp3,
            "mp4" => AudioFormat::Mp4,
            "m4a" => AudioFormat::M4a,
            "mpeg" => AudioFormat::Mpeg,
            "mpga" => AudioFormat::Mpga,
            "flac" => AudioFormat::Flac,
            "ogg" | "oga" => AudioFormat::Ogg,
            "webm" => AudioFormat::Webm,
            "aac" => AudioFormat::Aac,
            "opus" => AudioFormat::Opus,
            "pcm" | "raw" => AudioFormat::Pcm,
            _ => return None,
        };
        Some(format)
    }

    /// Format of an IANA media type. Parameters (`; codecs=…`) are ignored.
    pub fn from_media_type(media_type: &str) -> Option<Self> {
        let media_type = media_type
            .split(';')
            .next()
            .unwrap_or(media_type)
            .trim()
            .to_ascii_lowercase();
        let format = match media_type.as_str() {
            "audio/wav" | "audio/wave" | "audio/x-wav" => AudioFormat::Wav,
            "audio/mpeg" | "audio/mp3" | "audio/x-mp3" => AudioFormat::Mp3,
            "audio/mp4" | "audio/x-m4a" | "audio/m4a" => AudioFormat::M4a,
            "audio/flac" | "audio/x-flac" => AudioFormat::Flac,
            "audio/ogg" | "application/ogg" => AudioFormat::Ogg,
            "audio/webm" => AudioFormat::Webm,
            "audio/aac" | "audio/x-aac" => AudioFormat::Aac,
            "audio/opus" => AudioFormat::Opus,
            "audio/pcm" | "audio/l16" | "audio/raw" => AudioFormat::Pcm,
            _ => return None,
        };
        Some(format)
    }

    /// Format of a name that may be a filename or a media type, the way
    /// `MessageContent::InputAudio.format` is written.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::from_media_type(name).or_else(|| {
            let extension = name.rsplit('.').next().unwrap_or(name);
            Self::from_extension(extension)
        })
    }

    /// Format detected from the leading bytes of a payload.
    ///
    /// Only the container header is inspected. `None` means "not recognized",
    /// never "assume mp3": a caller that cannot identify the payload has to
    /// ask for an explicit format, because uploading a mislabeled container
    /// makes the provider answer 400 far from the actual mistake.
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some(AudioFormat::Wav);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
            return Some(AudioFormat::Flac);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
            // Ogg carries both Vorbis and Opus; the codec id sits in the first
            // page's payload, right after the 27-byte header plus segment table.
            return Some(if bytes.windows(8).any(|window| window == b"OpusHead") {
                AudioFormat::Opus
            } else {
                AudioFormat::Ogg
            });
        }
        if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
            // ISO base media files (`mp4` / `m4a`) are told apart by the brand
            // that follows the box length.
            let brand = &bytes[8..bytes.len().min(11)];
            return Some(if brand == b"M4A" {
                AudioFormat::M4a
            } else {
                AudioFormat::Mp4
            });
        }
        if bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
            // EBML head; Matroska shares it, but a webm upload is the only
            // audio container of this family a provider accepts.
            return Some(AudioFormat::Webm);
        }
        if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
            return Some(AudioFormat::Mp3);
        }
        if bytes.len() >= 2 {
            // ADTS AAC and MPEG audio frames both start with a 0xFF sync word,
            // so the AAC layer bits are matched first.
            if bytes[0] == 0xFF && (bytes[1] & 0xF6) == 0xF0 {
                return Some(AudioFormat::Aac);
            }
            if bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
                return Some(AudioFormat::Mp3);
            }
        }
        None
    }
}

/// Where the bytes of an [`AudioInput`] come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AudioSource {
    /// Inline payload, already in memory.
    Bytes { data: Vec<u8> },
    /// Local filesystem path, read at send time.
    Path { path: String },
    /// Remote URL; a provider that accepts URL uploads forwards it, everyone
    /// else fails before sending.
    Url { url: String },
    /// Provider-side file id (OpenAI Files API).
    FileId { file_id: String },
}

/// An audio payload to be sent to a provider.
///
/// Constructing one never reads the file: this crate has no I/O, and a caller
/// that builds a request should not pay for a disk read it may never send.
/// [`llm_suite_common::media::read_audio`] resolves the bytes and validates
/// them against `format` at send time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInput {
    pub source: AudioSource,
    /// Declared container. Multipart uploads carry it as the part media type;
    /// raw uploads use it for the `Content-Type` header.
    pub format: AudioFormat,
    /// Filename for the multipart part. Defaults to `audio.{extension}`,
    /// which is what most transcription endpoints key their format probing on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
}

impl AudioInput {
    /// In-memory payload.
    pub fn bytes(bytes: impl Into<Vec<u8>>, format: AudioFormat) -> Self {
        Self {
            source: AudioSource::Bytes { data: bytes.into() },
            format,
            filename: None,
        }
    }

    /// Payload read from a local path at send time.
    pub fn path(path: impl Into<String>, format: AudioFormat) -> Self {
        Self {
            source: AudioSource::Path { path: path.into() },
            format,
            filename: None,
        }
    }

    /// Remote payload reference.
    pub fn url(url: impl Into<String>, format: AudioFormat) -> Self {
        Self {
            source: AudioSource::Url { url: url.into() },
            format,
            filename: None,
        }
    }

    /// Provider-side file reference.
    pub fn file_id(file_id: impl Into<String>, format: AudioFormat) -> Self {
        Self {
            source: AudioSource::FileId {
                file_id: file_id.into(),
            },
            format,
            filename: None,
        }
    }

    /// Sets the multipart filename.
    pub fn with_filename(mut self, filename: impl Into<String>) -> Self {
        self.filename = Some(filename.into());
        self
    }

    /// The multipart filename, falling back to `audio.{extension}`.
    pub fn filename_or_default(&self) -> String {
        self.filename
            .clone()
            .unwrap_or_else(|| format!("audio.{}", self.format.extension()))
    }

    /// The IANA media type implied by `format`.
    pub fn media_type(&self) -> &'static str {
        self.format.media_type()
    }
}

/// One character or word with its position in the audio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedUnit {
    pub text: String,
    pub start_secs: f32,
    pub end_secs: f32,
}

/// Timing metadata that maps synthesized audio back onto the input text.
///
/// Character/word alignment is what karaoke highlighting, lip sync and
/// subtitle timing are built on, so it is a first-class result rather than a
/// provider-specific extra.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioAlignment {
    pub units: Vec<AlignedUnit>,
}

impl AudioAlignment {
    /// Alignment from ordered units.
    pub fn new(units: Vec<AlignedUnit>) -> Self {
        Self { units }
    }

    /// Whether the alignment carries no unit at all.
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }
}

/// Audio returned by a provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioOutput {
    pub bytes: Vec<u8>,
    pub format: AudioFormat,
    /// Duration in seconds, when the provider reports it or the container
    /// header carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<f32>,
    /// Timing metadata, when requested and supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment: Option<AudioAlignment>,
}

impl AudioOutput {
    /// Output carrying just bytes and their container.
    pub fn new(bytes: impl Into<Vec<u8>>, format: AudioFormat) -> Self {
        Self {
            bytes: bytes.into(),
            format,
            duration_secs: None,
            alignment: None,
        }
    }

    /// Whether the provider sent no audio at all.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Writes the payload to `path` (host-side convenience).
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        std::fs::write(path, &self.bytes)
    }
}

/// How a provider billed an audio request.
///
/// Kept as a union on purpose: see the module docs. The reporting layer maps
/// each variant onto its own ledger field instead of folding them together.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AudioUsage {
    /// Token-billed audio (`gpt-4o-transcribe`, `gpt-4o-mini-tts`).
    Tokens {
        input_tokens: u32,
        output_tokens: u32,
        total_tokens: u32,
        /// Prompt tokens that were audio (OpenAI `input_token_details`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        audio_tokens: Option<u32>,
        /// Prompt tokens that were text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text_tokens: Option<u32>,
    },
    /// Second-billed audio (`whisper-1`, Deepgram, ElevenLabs STT).
    Duration { seconds: f32 },
    /// Character-billed synthesis (most TTS services).
    Characters { count: u32 },
}

impl AudioUsage {
    /// Total tokens for a token-billed request; `None` for other units.
    pub fn total_tokens(self) -> Option<u32> {
        match self {
            AudioUsage::Tokens { total_tokens, .. } => Some(total_tokens),
            _ => None,
        }
    }

    /// Audio duration in seconds, when billed by duration.
    pub fn duration_secs(self) -> Option<f32> {
        match self {
            AudioUsage::Duration { seconds } => Some(seconds),
            _ => None,
        }
    }

    /// Character count, when billed per character.
    pub fn characters(self) -> Option<u32> {
        match self {
            AudioUsage::Characters { count } => Some(count),
            _ => None,
        }
    }
}

/// Sample-level audio format for realtime streams.
///
/// [`AudioFormat`] names a *container* (`wav`/`mp3`), which is all an HTTP
/// upload needs. A realtime socket moves raw PCM frames and needs the sample
/// rate, bit depth and channel count to avoid the "wrong pitch" class of bugs.
/// The library never resamples: a protocol's `required_format()` is checked at
/// session start and a mismatch is reported to the host.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioStreamFormat {
    /// Sample rate in Hz (e.g. 24000 for OpenAI Realtime, 16000 for Gemini).
    pub sample_rate: u32,
    /// Bits per sample (16 for PCM16).
    pub bits_per_sample: u16,
    /// Channel count (1 for the mono streams every provider expects).
    pub channels: u16,
    /// Codec/encoding name (`pcm_s16le`, `opus`, `mulaw`, …).
    pub encoding: String,
}

impl AudioStreamFormat {
    /// PCM16 little-endian, mono, at `sample_rate`.
    pub fn pcm16(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            bits_per_sample: 16,
            channels,
            encoding: "pcm_s16le".to_string(),
        }
    }

    /// OpenAI Realtime's required input/output format.
    pub fn openai_realtime() -> Self {
        Self::pcm16(24_000, 1)
    }

    /// Gemini Live's required input format.
    pub fn gemini_input() -> Self {
        Self::pcm16(16_000, 1)
    }

    /// True when `other` matches this format exactly.
    pub fn matches(&self, other: &Self) -> bool {
        self.sample_rate == other.sample_rate
            && self.bits_per_sample == other.bits_per_sample
            && self.channels == other.channels
            && self.encoding.eq_ignore_ascii_case(&other.encoding)
    }

    /// Bytes per sample frame (one sample across all channels).
    pub fn bytes_per_frame(&self) -> u16 {
        (self.bits_per_sample / 8) * self.channels
    }
}

impl Default for AudioStreamFormat {
    fn default() -> Self {
        Self::openai_realtime()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_and_media_type_round_trip() {
        for format in AudioFormat::ALL {
            assert_eq!(
                AudioFormat::from_extension(format.extension()),
                Some(format),
                "{} must round-trip through its extension",
                format.extension()
            );
        }
        // Families with one shared media type resolve to the audio-only member.
        assert_eq!(
            AudioFormat::from_media_type("audio/mpeg"),
            Some(AudioFormat::Mp3)
        );
        assert_eq!(
            AudioFormat::from_media_type("audio/mp4"),
            Some(AudioFormat::M4a)
        );
        assert_eq!(
            AudioFormat::from_media_type("audio/wav; codecs=1"),
            Some(AudioFormat::Wav)
        );
    }

    #[test]
    fn unknown_formats_are_not_guessed() {
        assert_eq!(AudioFormat::from_extension("exe"), None);
        assert_eq!(AudioFormat::from_media_type("video/mp4"), None);
        assert_eq!(AudioFormat::from_name("payload.bin"), None);
        assert_eq!(AudioFormat::sniff(b"not audio at all"), None);
        assert_eq!(AudioFormat::sniff(&[]), None);
    }

    #[test]
    fn from_name_accepts_either_spelling() {
        assert_eq!(AudioFormat::from_name("clip.mp3"), Some(AudioFormat::Mp3));
        assert_eq!(
            AudioFormat::from_name("audio/flac"),
            Some(AudioFormat::Flac)
        );
        assert_eq!(AudioFormat::from_name("wav"), Some(AudioFormat::Wav));
    }

    #[test]
    fn sniff_identifies_containers() {
        let mut riff = b"RIFF\0\0\0\0WAVE".to_vec();
        riff.extend_from_slice(&[0u8; 8]);
        assert_eq!(AudioFormat::sniff(&riff), Some(AudioFormat::Wav));

        assert_eq!(AudioFormat::sniff(b"fLaC\0\0\0\0"), Some(AudioFormat::Flac));
        assert_eq!(
            AudioFormat::sniff(b"OggS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0OpusHead"),
            Some(AudioFormat::Opus)
        );
        assert_eq!(
            AudioFormat::sniff(
                b"OggS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x01vorbis"
            ),
            Some(AudioFormat::Ogg)
        );

        let mut mp4 = vec![0u8, 0, 0, 0x20, b'f', b't', b'y', b'p', b'i', b's', b'o'];
        mp4.extend_from_slice(&[0u8; 8]);
        assert_eq!(AudioFormat::sniff(&mp4), Some(AudioFormat::Mp4));

        let mut m4a = vec![
            0u8, 0, 0, 0x20, b'f', b't', b'y', b'p', b'M', b'4', b'A', b' ',
        ];
        m4a.extend_from_slice(&[0u8; 8]);
        assert_eq!(AudioFormat::sniff(&m4a), Some(AudioFormat::M4a));

        assert_eq!(
            AudioFormat::sniff(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0]),
            Some(AudioFormat::Webm)
        );
        assert_eq!(
            AudioFormat::sniff(b"ID3\x04\0\0\0\0"),
            Some(AudioFormat::Mp3)
        );
        // ADTS sync word before the plain MPEG frame sync.
        assert_eq!(
            AudioFormat::sniff(&[0xFF, 0xF1, 0x50, 0x80]),
            Some(AudioFormat::Aac)
        );
        assert_eq!(
            AudioFormat::sniff(&[0xFF, 0xFB, 0x90, 0x64]),
            Some(AudioFormat::Mp3)
        );
    }

    #[test]
    fn input_defaults_its_filename_from_the_format() {
        let input = AudioInput::bytes(b"x".to_vec(), AudioFormat::Wav);
        assert_eq!(input.filename_or_default(), "audio.wav");
        assert_eq!(input.media_type(), "audio/wav");
        assert_eq!(
            input.with_filename("meeting.wav").filename_or_default(),
            "meeting.wav"
        );
    }

    #[test]
    fn output_saves_its_bytes() {
        let dir = std::env::temp_dir().join(format!("llm-suite-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("out.mp3");
        AudioOutput::new(b"ID3".to_vec(), AudioFormat::Mp3)
            .save(&path)
            .expect("save");
        assert_eq!(std::fs::read(&path).expect("read back"), b"ID3");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn usage_units_stay_apart() {
        let tokens = AudioUsage::Tokens {
            input_tokens: 10,
            output_tokens: 5,
            total_tokens: 15,
            audio_tokens: Some(8),
            text_tokens: Some(2),
        };
        assert_eq!(tokens.total_tokens(), Some(15));
        assert_eq!(tokens.duration_secs(), None);
        assert_eq!(tokens.characters(), None);

        let duration = AudioUsage::Duration { seconds: 12.5 };
        assert_eq!(duration.duration_secs(), Some(12.5));
        assert_eq!(duration.total_tokens(), None);

        let characters = AudioUsage::Characters { count: 42 };
        assert_eq!(characters.characters(), Some(42));
        assert_eq!(characters.total_tokens(), None);
    }

    #[test]
    fn usage_serializes_with_its_discriminator() {
        let json = serde_json::to_value(AudioUsage::Duration { seconds: 3.0 }).expect("serialize");
        assert_eq!(json["type"], "duration");
        assert_eq!(json["seconds"], 3.0);
        let back: AudioUsage = serde_json::from_value(json).expect("deserialize");
        assert_eq!(back.duration_secs(), Some(3.0));
    }

    #[test]
    fn source_variants_round_trip() {
        let input = AudioInput::url("https://example.test/a.mp3", AudioFormat::Mp3);
        let json = serde_json::to_string(&input).expect("serialize");
        assert!(json.contains("\"type\":\"url\""), "{json}");
        let back: AudioInput = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, input);
    }
}
