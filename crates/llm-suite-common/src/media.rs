//! Audio payload resolution and `multipart/form-data` encoding.
//!
//! Two things the audio capability crates need and that stay out of the
//! capacity-agnostic HTTP layer:
//!
//! * [`read_audio`] turns an [`AudioInput`] into validated bytes. The types
//!   crate cannot do this itself (it has no I/O and must stay a leaf), and a
//!   provider must not read a file it is about to reject.
//! * [`build_multipart`] encodes the ASR upload body. The encoding is done
//!   here, byte for byte, instead of through `reqwest`'s `multipart` feature:
//!   the workspace reqwest resolves one feature set for every crate, so
//!   enabling `multipart` there would compile a form encoder into every
//!   consumer of the library, and a byte-exact body is what lets the mock
//!   server assert the field names and their order.

use std::sync::atomic::{AtomicU64, Ordering};

use llm_suite_types::{AudioFormat, AudioInput, AudioSource};

/// Why an [`AudioInput`] could not be turned into bytes.
#[derive(Debug, thiserror::Error)]
pub enum AudioIoError {
    /// The source names something only the provider can resolve.
    #[error("audio source '{kind}' cannot be read locally; use bytes or a path")]
    UnresolvableSource { kind: &'static str },
    /// The file could not be read.
    #[error("failed to read audio file '{path}': {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    /// The payload is empty, which every provider rejects.
    #[error("audio payload is empty")]
    Empty,
    /// The declared format contradicts the bytes.
    #[error("audio payload is {detected:?} but was declared as {declared:?}")]
    FormatMismatch {
        declared: AudioFormat,
        detected: AudioFormat,
    },
}

impl From<AudioIoError> for crate::provider_error::ProviderError {
    fn from(error: AudioIoError) -> Self {
        crate::provider_error::ProviderError::InvalidRequest(error.to_string())
    }
}

/// Resolves an [`AudioInput`] into its bytes and validates them.
///
/// A `url` or `file_id` source is rejected: those describe something the
/// provider has to fetch, and pretending to have read them would upload an
/// empty body with a 200-shaped log line.
pub async fn read_audio(input: &AudioInput) -> Result<Vec<u8>, AudioIoError> {
    let bytes = match &input.source {
        AudioSource::Bytes { data } => data.clone(),
        AudioSource::Path { path } => {
            tokio::fs::read(path)
                .await
                .map_err(|source| AudioIoError::Read {
                    path: path.clone(),
                    source,
                })?
        }
        AudioSource::Url { .. } => {
            return Err(AudioIoError::UnresolvableSource { kind: "url" });
        }
        AudioSource::FileId { .. } => {
            return Err(AudioIoError::UnresolvableSource { kind: "file_id" });
        }
    };
    verify_audio(input.format, &bytes)?;
    Ok(bytes)
}

/// Validates that `bytes` are non-empty and agree with `declared`.
///
/// An unrecognizable header is accepted: `pcm` and provider-specific
/// containers have no magic bytes, and refusing them would reject formats the
/// enum explicitly supports. A *recognized* header that contradicts the
/// declaration is an error — uploading a WAV labelled `mp3` makes the
/// provider answer 400 without naming the real mistake.
pub fn verify_audio(declared: AudioFormat, bytes: &[u8]) -> Result<(), AudioIoError> {
    if bytes.is_empty() {
        return Err(AudioIoError::Empty);
    }
    match AudioFormat::sniff(bytes) {
        // Same media type means the same family (`mp4`/`m4a`, `mp3`/`mpeg`),
        // which no provider distinguishes at the header level.
        Some(detected)
            if detected != declared && detected.media_type() != declared.media_type() =>
        {
            Err(AudioIoError::FormatMismatch { declared, detected })
        }
        _ => Ok(()),
    }
}

/// One `multipart/form-data` part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartPart {
    /// Form field name (`file`, `model`, `timestamp_granularities[]`).
    pub name: String,
    /// Filename for file parts; `None` for plain text fields.
    pub filename: Option<String>,
    /// Part `Content-Type`; `None` lets the provider sniff the field.
    pub content_type: Option<String>,
    /// Part payload.
    pub body: Vec<u8>,
}

impl MultipartPart {
    /// A plain text field.
    pub fn text(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            filename: None,
            content_type: None,
            body: value.into().into_bytes(),
        }
    }

    /// A file field.
    pub fn file(
        name: impl Into<String>,
        filename: impl Into<String>,
        content_type: impl Into<String>,
        body: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            filename: Some(filename.into()),
            content_type: Some(content_type.into()),
            body,
        }
    }
}

/// An encoded `multipart/form-data` body plus its `Content-Type` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartBody {
    /// Header value carrying the boundary.
    pub content_type: String,
    /// Wire body: `--boundary` delimited parts, CRLF terminated.
    pub body: Vec<u8>,
}

/// Encodes `parts` as `multipart/form-data` with the given boundary.
///
/// Field order is preserved exactly as given: every OpenAI-compatible
/// transcription endpoint reads `file` first, and the tests assert it.
pub fn build_multipart(boundary: &str, parts: &[MultipartPart]) -> MultipartBody {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(b"--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(b"Content-Disposition: form-data; name=\"");
        body.extend_from_slice(sanitize_header_value(&part.name).as_bytes());
        body.extend_from_slice(b"\"");
        if let Some(filename) = part.filename.as_deref() {
            body.extend_from_slice(b"; filename=\"");
            body.extend_from_slice(sanitize_header_value(filename).as_bytes());
            body.extend_from_slice(b"\"");
        }
        body.extend_from_slice(b"\r\n");
        if let Some(content_type) = part.content_type.as_deref() {
            body.extend_from_slice(b"Content-Type: ");
            body.extend_from_slice(sanitize_header_value(content_type).as_bytes());
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(&part.body);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");
    MultipartBody {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        body,
    }
}

/// A boundary that will not appear inside the payload.
///
/// Derived from the clock plus a process-local counter: unique per call
/// without pulling a random-number dependency into this crate.
pub fn new_boundary() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("llm-suite-{nanos:x}-{sequence:x}")
}

/// Strips quotes and line breaks so a value cannot split the header.
fn sanitize_header_value(value: &str) -> String {
    value
        .chars()
        .filter(|ch| *ch != '"' && *ch != '\r' && *ch != '\n')
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_encodes_parts_in_order() {
        let encoded = build_multipart(
            "boundary123",
            &[
                MultipartPart::file("file", "clip.wav", "audio/wav", b"RIFF".to_vec()),
                MultipartPart::text("model", "whisper-1"),
                MultipartPart::text("timestamp_granularities[]", "word"),
                MultipartPart::text("timestamp_granularities[]", "segment"),
            ],
        );
        assert_eq!(
            encoded.content_type,
            "multipart/form-data; boundary=boundary123"
        );
        let text = String::from_utf8_lossy(&encoded.body).to_string();
        let expected = concat!(
            "--boundary123\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n",
            "Content-Type: audio/wav\r\n",
            "\r\n",
            "RIFF\r\n",
            "--boundary123\r\n",
            "Content-Disposition: form-data; name=\"model\"\r\n",
            "\r\n",
            "whisper-1\r\n",
            "--boundary123\r\n",
            "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n",
            "\r\n",
            "word\r\n",
            "--boundary123\r\n",
            "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n",
            "\r\n",
            "segment\r\n",
            "--boundary123--\r\n"
        );
        assert_eq!(text, expected);

        let file_at = text.find("name=\"file\"").expect("file part");
        let model_at = text.find("name=\"model\"").expect("model part");
        assert!(file_at < model_at, "file must stay the first field");
    }

    #[test]
    fn multipart_keeps_binary_payload_intact() {
        let payload: Vec<u8> = (0u8..=255).collect();
        let encoded = build_multipart(
            "b",
            &[MultipartPart::file(
                "file",
                "a.mp3",
                "audio/mpeg",
                payload.clone(),
            )],
        );
        let body = &encoded.body;
        let start = body
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("header terminator")
            + 4;
        assert_eq!(&body[start..start + payload.len()], payload.as_slice());
    }

    #[test]
    fn header_values_cannot_inject_a_part() {
        let encoded = build_multipart(
            "b",
            &[MultipartPart::file(
                "file",
                "a\"\r\nContent-Type: text/evil",
                "audio/mpeg",
                b"x".to_vec(),
            )],
        );
        let text = String::from_utf8_lossy(&encoded.body);
        // The payload stays in the filename position: no extra header line was
        // created, and the part still has exactly one header terminator.
        let disposition = text
            .lines()
            .find(|line| line.starts_with("Content-Disposition:"))
            .expect("disposition line");
        assert_eq!(
            disposition,
            "Content-Disposition: form-data; name=\"file\"; filename=\"aContent-Type: text/evil\""
        );
        assert_eq!(text.matches("\r\n\r\n").count(), 1, "{text}");
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("Content-Type:"))
                .count(),
            1,
            "{text}"
        );
    }

    #[test]
    fn boundaries_are_unique_per_call() {
        assert_ne!(new_boundary(), new_boundary());
    }

    #[tokio::test]
    async fn read_audio_returns_inline_bytes() {
        let input = AudioInput::bytes(b"RIFF\0\0\0\0WAVE".to_vec(), AudioFormat::Wav);
        let bytes = read_audio(&input).await.expect("inline bytes");
        assert_eq!(bytes.len(), 12);
    }

    #[tokio::test]
    async fn read_audio_reports_empty_and_mismatched_payloads() {
        let empty = AudioInput::bytes(Vec::new(), AudioFormat::Wav);
        assert!(matches!(read_audio(&empty).await, Err(AudioIoError::Empty)));

        let mismatched = AudioInput::bytes(b"fLaC\0\0\0\0".to_vec(), AudioFormat::Mp3);
        assert!(matches!(
            read_audio(&mismatched).await,
            Err(AudioIoError::FormatMismatch {
                declared: AudioFormat::Mp3,
                detected: AudioFormat::Flac,
            })
        ));

        // Same media type is not a contradiction.
        let same_family = AudioInput::bytes(b"ID3\x04\0\0".to_vec(), AudioFormat::Mpeg);
        assert!(read_audio(&same_family).await.is_ok());
    }

    #[tokio::test]
    async fn read_audio_reads_paths_and_rejects_unresolvable_sources() {
        let dir = std::env::temp_dir().join(format!("llm-suite-media-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("clip.wav");
        std::fs::write(&path, b"RIFF\0\0\0\0WAVE").expect("write");

        let input = AudioInput::path(path.to_string_lossy(), AudioFormat::Wav);
        assert_eq!(read_audio(&input).await.expect("read").len(), 12);

        let missing = AudioInput::path(dir.join("absent.wav").to_string_lossy(), AudioFormat::Wav);
        assert!(matches!(
            read_audio(&missing).await,
            Err(AudioIoError::Read { .. })
        ));

        let url = AudioInput::url("https://example.test/a.mp3", AudioFormat::Mp3);
        assert!(matches!(
            read_audio(&url).await,
            Err(AudioIoError::UnresolvableSource { kind: "url" })
        ));
        let file_id = AudioInput::file_id("file-1", AudioFormat::Mp3);
        assert!(matches!(
            read_audio(&file_id).await,
            Err(AudioIoError::UnresolvableSource { kind: "file_id" })
        ));

        std::fs::remove_dir_all(&dir).ok();
    }
}
