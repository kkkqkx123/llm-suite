//! Local tokenizer backends and resolution.
//!
//! A [`TokenizerSpec`] selected on a profile or request is resolved lazily to
//! a shared [`Tokenizer`]. Resolution never performs network I/O and never
//! fails the caller: an unavailable backend falls back to the coefficient
//! estimator, matching the historical behavior. Backends are compiled behind
//! the `tokenizer-tiktoken` and `tokenizer-hf` features so hosts that do not
//! need exact local counting keep a lean dependency graph.

#[cfg(any(feature = "tokenizer-tiktoken", feature = "tokenizer-hf"))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use llm_suite_types::llm::{TiktokenEncoding, TokenizerKind, TokenizerSpec};

/// Maximum accepted size of a local `tokenizer.json` file.
///
/// The limit bounds startup memory when a profile points at an accidental
/// large artifact; real tokenizer files are far smaller.
#[cfg(feature = "tokenizer-hf")]
const MAX_TOKENIZER_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// Error returned by checked tokenizer resolution.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    #[error("tokenizer spec is invalid: {0}")]
    InvalidSpec(String),
    #[error("tiktoken backend is not enabled in this build")]
    TiktokenUnsupported,
    #[error("huggingface tokenizer backend is not enabled in this build")]
    HfUnsupported,
    #[error("tokenizer path does not exist or is not a regular file: {0}")]
    InvalidPath(String),
    #[error("tokenizer file is too large: {0}")]
    FileTooLarge(String),
    #[error("failed to inspect tokenizer file {path}: {reason}")]
    FileInspect { path: String, reason: String },
    #[error("failed to load tokenizer {path}: {reason}")]
    Load { path: String, reason: String },
}

/// A synchronous text tokenizer.
///
/// Implementations must be safe to share across threads and must not block on
/// network or external processes. `id` is a stable diagnostic label such as
/// `tiktoken:o200k_base` or `hf:/opt/tokenizers/qwen/tokenizer.json`.
pub trait Tokenizer: Send + Sync + fmt::Debug {
    fn encode_len(&self, text: &str) -> usize;
    /// Byte offset just past each token, in encoding order.
    ///
    /// The default returns `None`; callers that need a prefix cost table
    /// treat `None` as unavailable and fall back to coefficient weights.
    /// Implementations return `None` (never a partial list) when offsets
    /// cannot be produced faithfully, and every returned end is a
    /// strictly increasing byte offset not past `text.len()`.
    fn encode_token_ends(&self, _text: &str) -> Option<Vec<usize>> {
        None
    }
    fn id(&self) -> &str;
}

#[cfg(any(feature = "tokenizer-tiktoken", feature = "tokenizer-hf"))]
fn cache() -> &'static Mutex<HashMap<String, Arc<dyn Tokenizer>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<dyn Tokenizer>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(any(feature = "tokenizer-tiktoken", feature = "tokenizer-hf"))]
fn cached(key: &str) -> Option<Arc<dyn Tokenizer>> {
    cache()
        .lock()
        .expect("tokenizer cache lock")
        .get(key)
        .cloned()
}

#[cfg(any(feature = "tokenizer-tiktoken", feature = "tokenizer-hf"))]
fn remember(key: String, tokenizer: Arc<dyn Tokenizer>) -> Arc<dyn Tokenizer> {
    // Insert-if-absent so concurrent resolutions of the same spec all
    // share the first built instance instead of racing overwrites.
    cache()
        .lock()
        .expect("tokenizer cache lock")
        .entry(key)
        .or_insert(tokenizer)
        .clone()
}

/// Resolve a tokenizer spec, reporting unavailable or malformed backends.
///
/// `None`, `auto` and `heuristic` resolve to `None`, which means the caller
/// keeps using the coefficient estimator. Hosts resolve `auto` to a concrete
/// spec before request assembly because a request carries no model name.
pub fn resolve_tokenizer_checked(
    spec: Option<&TokenizerSpec>,
) -> Result<Option<Arc<dyn Tokenizer>>, TokenizerError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    spec.validate().map_err(TokenizerError::InvalidSpec)?;
    match spec.kind {
        TokenizerKind::Auto | TokenizerKind::Heuristic => Ok(None),
        TokenizerKind::Tiktoken => {
            let encoding = spec.encoding.ok_or_else(|| {
                TokenizerError::InvalidSpec("tiktoken requires an explicit encoding".to_string())
            })?;
            tiktoken_tokenizer(encoding).map(Some)
        }
        TokenizerKind::Hf => {
            let path = spec
                .path
                .clone()
                .ok_or_else(|| TokenizerError::InvalidSpec("hf requires a path".to_string()))?;
            hf_tokenizer(path, spec.add_special_tokens.unwrap_or(false)).map(Some)
        }
    }
}

/// Resolve a tokenizer for the estimation hot path.
///
/// Failures are logged once per distinct error and degrade to `None` so the
/// coefficient estimator keeps working. Callers that need to surface the
/// failure (startup checks, diagnostics) use [`resolve_tokenizer_checked`].
pub fn resolve_tokenizer(spec: Option<&TokenizerSpec>) -> Option<Arc<dyn Tokenizer>> {
    match resolve_tokenizer_checked(spec) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            warn_once(&error);
            None
        }
    }
}

/// Whether the build compiled the backend named by `spec`.
pub const fn backend_available(spec: &TokenizerSpec) -> bool {
    match spec.kind {
        TokenizerKind::Auto | TokenizerKind::Heuristic => true,
        TokenizerKind::Tiktoken => cfg!(feature = "tokenizer-tiktoken"),
        TokenizerKind::Hf => cfg!(feature = "tokenizer-hf"),
    }
}

fn warn_once(error: &TokenizerError) {
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let warned = WARNED.get_or_init(|| Mutex::new(HashSet::new()));
    let key = error.to_string();
    let first = warned
        .lock()
        .expect("tokenizer warning lock")
        .insert(key.clone());
    if first {
        tracing::warn!(error = %key, "local tokenizer unavailable; falling back to heuristic");
    }
}

#[cfg(feature = "tokenizer-tiktoken")]
fn tiktoken_tokenizer(encoding: TiktokenEncoding) -> Result<Arc<dyn Tokenizer>, TokenizerError> {
    let key = format!("tiktoken:{}", encoding.as_str());
    if let Some(existing) = cached(&key) {
        return Ok(existing);
    }
    let bpe: &'static tiktoken_rs::CoreBPE = match encoding {
        TiktokenEncoding::O200kBase => tiktoken_rs::o200k_base_singleton(),
        TiktokenEncoding::Cl100kBase => tiktoken_rs::cl100k_base_singleton(),
        TiktokenEncoding::P50kBase => tiktoken_rs::p50k_base_singleton(),
        TiktokenEncoding::P50kEdit => tiktoken_rs::p50k_edit_singleton(),
        TiktokenEncoding::R50kBase => tiktoken_rs::r50k_base_singleton(),
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(TiktokenTokenizer {
        bpe,
        id: key.clone(),
    });
    Ok(remember(key, tokenizer))
}

#[cfg(not(feature = "tokenizer-tiktoken"))]
fn tiktoken_tokenizer(_encoding: TiktokenEncoding) -> Result<Arc<dyn Tokenizer>, TokenizerError> {
    Err(TokenizerError::TiktokenUnsupported)
}

#[cfg(feature = "tokenizer-tiktoken")]
struct TiktokenTokenizer {
    bpe: &'static tiktoken_rs::CoreBPE,
    id: String,
}

#[cfg(feature = "tokenizer-tiktoken")]
impl fmt::Debug for TiktokenTokenizer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TiktokenTokenizer")
            .field("id", &self.id)
            .finish()
    }
}

#[cfg(feature = "tokenizer-tiktoken")]
impl Tokenizer for TiktokenTokenizer {
    fn encode_len(&self, text: &str) -> usize {
        self.bpe.encode_with_special_tokens(text).len()
    }

    fn encode_token_ends(&self, text: &str) -> Option<Vec<usize>> {
        // This backend exposes no offset API, so recover ends from the
        // decoded byte length of each rank. Byte-level ranks can split a
        // multi-byte character; the cumulative ends then fall inside a
        // character and callers floor them to char boundaries.
        let ranks = self.bpe.encode_with_special_tokens(text);
        let mut ends = Vec::with_capacity(ranks.len());
        let mut offset = 0usize;
        for rank in &ranks {
            offset += self
                .bpe
                .decode_bytes(std::slice::from_ref(rank))
                .ok()?
                .len();
            ends.push(offset);
        }
        if offset == text.len() {
            Some(ends)
        } else {
            None
        }
    }

    fn id(&self) -> &str {
        &self.id
    }
}

#[cfg(feature = "tokenizer-hf")]
fn hf_tokenizer(
    path: PathBuf,
    add_special_tokens: bool,
) -> Result<Arc<dyn Tokenizer>, TokenizerError> {
    let key = hf_cache_key(&path)?;
    if let Some(existing) = cached(&key) {
        return Ok(existing);
    }
    let tokenizer =
        tokenizers::Tokenizer::from_file(&path).map_err(|error| TokenizerError::Load {
            path: path.display().to_string(),
            reason: error.to_string(),
        })?;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(HfTokenizer {
        tokenizer,
        add_special_tokens,
        id: key.clone(),
    });
    Ok(remember(key, tokenizer))
}

#[cfg(not(feature = "tokenizer-hf"))]
fn hf_tokenizer(
    _path: PathBuf,
    _add_special_tokens: bool,
) -> Result<Arc<dyn Tokenizer>, TokenizerError> {
    Err(TokenizerError::HfUnsupported)
}

#[cfg(feature = "tokenizer-hf")]
fn hf_cache_key(path: &PathBuf) -> Result<String, TokenizerError> {
    let metadata = std::fs::metadata(path).map_err(|error| TokenizerError::FileInspect {
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    if !metadata.is_file() {
        return Err(TokenizerError::InvalidPath(path.display().to_string()));
    }
    if metadata.len() > MAX_TOKENIZER_FILE_BYTES {
        return Err(TokenizerError::FileTooLarge(path.display().to_string()));
    }
    let modified = metadata
        .modified()
        .ok()
        .and_then(|value| value.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|value| value.as_nanos())
        .unwrap_or_default();
    Ok(format!(
        "hf:{}:{}:{}",
        path.display(),
        metadata.len(),
        modified
    ))
}

#[cfg(feature = "tokenizer-hf")]
#[derive(Debug)]
struct HfTokenizer {
    tokenizer: tokenizers::Tokenizer,
    add_special_tokens: bool,
    id: String,
}

#[cfg(feature = "tokenizer-hf")]
impl Tokenizer for HfTokenizer {
    fn encode_len(&self, text: &str) -> usize {
        match self.tokenizer.encode(text, self.add_special_tokens) {
            Ok(encoding) => encoding.get_ids().len(),
            // An encoding failure must never read as zero cost, which
            // would pass every budget check. Fall back to the default
            // coefficient heuristic for this call.
            Err(_) => crate::estimation::TokenEstimator::default().estimate_heuristic(text),
        }
    }

    fn encode_token_ends(&self, text: &str) -> Option<Vec<usize>> {
        let encoding = self.tokenizer.encode(text, self.add_special_tokens).ok()?;
        // Special tokens added by post-processing carry empty ranges at
        // the edges; only real spans contribute an end offset.
        let mut ends = Vec::new();
        for &(start, end) in encoding.get_offsets() {
            if end <= start || end > text.len() {
                continue;
            }
            if ends.last().is_some_and(|&last| end <= last) {
                continue;
            }
            ends.push(end);
        }
        if ends.is_empty() && !text.is_empty() {
            None
        } else {
            Some(ends)
        }
    }

    fn id(&self) -> &str {
        &self.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: TokenizerKind) -> TokenizerSpec {
        TokenizerSpec {
            kind,
            ..Default::default()
        }
    }

    #[test]
    fn auto_and_heuristic_resolve_to_none() {
        assert!(resolve_tokenizer_checked(None).expect("none").is_none());
        assert!(resolve_tokenizer_checked(Some(&spec(TokenizerKind::Auto)))
            .expect("auto")
            .is_none());
        assert!(
            resolve_tokenizer_checked(Some(&spec(TokenizerKind::Heuristic)))
                .expect("heuristic")
                .is_none()
        );
    }

    #[test]
    fn invalid_spec_is_reported() {
        let invalid = TokenizerSpec {
            kind: TokenizerKind::Tiktoken,
            encoding: None,
            ..Default::default()
        };
        let error = resolve_tokenizer_checked(Some(&invalid)).expect_err("missing encoding");
        assert!(error.to_string().contains("encoding"));
    }

    #[cfg(feature = "tokenizer-tiktoken")]
    #[test]
    fn tiktoken_counts_known_text() {
        let spec = TokenizerSpec {
            kind: TokenizerKind::Tiktoken,
            encoding: Some(TiktokenEncoding::O200kBase),
            ..Default::default()
        };
        let tokenizer = resolve_tokenizer_checked(Some(&spec))
            .expect("resolve")
            .expect("tokenizer");
        assert!(tokenizer.id().starts_with("tiktoken:"));
        assert!(tokenizer.encode_len("Hello, world!") > 0);
        // Cache returns the same shared instance.
        let again = resolve_tokenizer_checked(Some(&spec))
            .expect("resolve")
            .expect("tokenizer");
        assert!(Arc::ptr_eq(&tokenizer, &again));
    }

    #[cfg(feature = "tokenizer-tiktoken")]
    #[test]
    fn tiktoken_token_ends_reconstruct_text() {
        let spec = TokenizerSpec {
            kind: TokenizerKind::Tiktoken,
            encoding: Some(TiktokenEncoding::O200kBase),
            ..Default::default()
        };
        let tokenizer = resolve_tokenizer_checked(Some(&spec))
            .expect("resolve")
            .expect("tokenizer");
        for text in [
            "Hello, world!",
            "fn foo() -> u32 { 42 }",
            "媒体服务器 parse",
        ] {
            let ends = tokenizer
                .encode_token_ends(text)
                .expect("token ends for fixture text");
            assert_eq!(
                ends.len(),
                tokenizer.encode_len(text),
                "one end per token: {text:?}"
            );
            assert_eq!(*ends.last().expect("ends"), text.len());
            assert!(
                ends.windows(2).all(|pair| pair[0] < pair[1]),
                "ends strictly increase: {text:?}"
            );
        }
    }

    #[cfg(feature = "tokenizer-hf")]
    #[test]
    fn hf_rejects_missing_file() {
        let spec = TokenizerSpec {
            kind: TokenizerKind::Hf,
            path: Some(PathBuf::from("/definitely/not/a/tokenizer.json")),
            ..Default::default()
        };
        let error = resolve_tokenizer_checked(Some(&spec)).expect_err("missing file");
        assert!(matches!(
            error,
            TokenizerError::FileInspect { .. } | TokenizerError::InvalidPath(_)
        ));
    }

    #[test]
    fn backend_availability_matches_features() {
        assert!(backend_available(&spec(TokenizerKind::Auto)));
        assert_eq!(
            backend_available(&spec(TokenizerKind::Tiktoken)),
            cfg!(feature = "tokenizer-tiktoken")
        );
        assert_eq!(
            backend_available(&spec(TokenizerKind::Hf)),
            cfg!(feature = "tokenizer-hf")
        );
    }
}
