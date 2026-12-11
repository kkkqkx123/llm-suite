//! Error type for the speech crate.

pub use llm_suite_common::ProviderError as SpeechError;

/// Result alias for speech synthesis operations.
pub type Result<T> = std::result::Result<T, SpeechError>;
