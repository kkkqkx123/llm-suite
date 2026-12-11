//! Error type for the transcription crate.

pub use llm_suite_common::ProviderError as TranscriptionError;

/// Result alias for transcription operations.
pub type Result<T> = std::result::Result<T, TranscriptionError>;
