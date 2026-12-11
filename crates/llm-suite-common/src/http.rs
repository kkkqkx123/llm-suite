//! Shared HTTP header helpers for the llm-suite crates.
//!
//! Only pure parsing lives here; the `reqwest` types stay in the calling
//! crates so this module keeps zero HTTP-client dependencies.

/// Parses a `Retry-After` header value into milliseconds: a plain number of
/// seconds, or an HTTP date (RFC 2822 / IMF-fixdate) measured against now.
/// Unparseable or past dates yield `None` (bare rate limit, still retryable).
pub fn parse_retry_after_ms(value: Option<&str>) -> Option<u64> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    if let Ok(secs) = value.parse::<u64>() {
        return secs.checked_mul(1000);
    }
    let deadline = chrono::DateTime::parse_from_rfc2822(value)
        .ok()
        .map(|dated| dated.with_timezone(&chrono::Utc))
        .or_else(|| {
            chrono::NaiveDateTime::parse_from_str(value, "%a, %d %b %Y %H:%M:%S GMT")
                .ok()
                .map(|naive| naive.and_utc())
        })?;
    Some(
        deadline
            .signed_duration_since(chrono::Utc::now())
            .num_milliseconds()
            .max(0) as u64,
    )
}

/// The bare media type of a `Content-Type` header value.
///
/// Parameters (`charset`, `codecs`, `boundary`) are dropped and the value is
/// lowercased, so a header can be compared against an expected media type
/// without each provider crate re-implementing the split.
pub fn base_content_type(value: &str) -> String {
    value
        .split(';')
        .next()
        .unwrap_or(value)
        .trim()
        .to_ascii_lowercase()
}

/// Turns a non-success response into a [`ProviderError::Provider`].
///
/// Capability crates all need the same three things from a failed call (the
/// status, the body the provider explained itself with, and the `Retry-After`
/// window), so the reading happens once here instead of in every transport.
pub async fn provider_error_from_response(response: reqwest::Response) -> crate::ProviderError {
    let status = response.status();
    let retry_after = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = response.text().await.unwrap_or_default();
    crate::ProviderError::Provider {
        status: status.as_u16(),
        message: body,
        retry_after_ms: parse_retry_after_ms(retry_after.as_deref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_seconds_and_rejects_garbage() {
        assert_eq!(parse_retry_after_ms(None), None);
        assert_eq!(parse_retry_after_ms(Some("")), None);
        assert_eq!(parse_retry_after_ms(Some("2")), Some(2000));
        assert_eq!(parse_retry_after_ms(Some("not-a-date")), None);
    }

    #[test]
    fn strips_content_type_parameters() {
        assert_eq!(base_content_type("audio/mpeg"), "audio/mpeg");
        assert_eq!(
            base_content_type("Audio/MPEG; charset=binary"),
            "audio/mpeg"
        );
        assert_eq!(
            base_content_type("multipart/form-data; boundary=abc"),
            "multipart/form-data"
        );
        assert_eq!(base_content_type("  audio/wav  "), "audio/wav");
    }

    #[test]
    fn parses_future_http_date() {
        let future = (chrono::Utc::now() + chrono::Duration::seconds(120)).to_rfc2822();
        let parsed = parse_retry_after_ms(Some(&future)).expect("http date must parse");
        assert!((110_000..=130_000).contains(&parsed));
    }
}
