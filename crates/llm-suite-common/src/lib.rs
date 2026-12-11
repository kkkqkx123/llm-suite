//! Shared runtime helpers for the llm-suite crates.
//!
//! Leaf utilities that the provider crates need but that are independent of
//! any host project: poisoned-lock recovery, wall-clock time, id generation,
//! retry execution and timeout wrapping.

pub mod exec;
pub mod http;
pub mod id;
pub mod lock;
pub mod media;
pub mod provider_error;
pub mod ratelimit;
pub mod retry;
pub mod time;

pub use http::{base_content_type, parse_retry_after_ms, provider_error_from_response};
pub use id::generate_id;
pub use lock::lock_ok;
pub use media::{build_multipart, read_audio, MultipartBody, MultipartPart};
pub use provider_error::{ProviderError, ResilienceError};
pub use time::now;
