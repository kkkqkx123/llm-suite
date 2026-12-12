//! Small shared helpers for the protocol modules: scheme switching, query
//! serialization, JSON text extraction and base64 framing.

use std::collections::HashMap;

use llm_suite_common::ProviderError;
use llm_suite_socket::Inbound;

use crate::error::Result;

/// `http(s)://…` → `ws(s)://…`. Anything else is a config error so a bad base
/// URL fails at session open rather than as an opaque handshake error.
pub(crate) fn ws_endpoint(http_url: &str) -> Result<String> {
    if let Some(rest) = http_url.strip_prefix("https://") {
        Ok(format!("wss://{rest}"))
    } else if let Some(rest) = http_url.strip_prefix("http://") {
        Ok(format!("ws://{rest}"))
    } else {
        Err(ProviderError::Config(format!(
            "realtime base_url must be http(s): '{http_url}'"
        )))
    }
}

/// Append query parameters to a URL, preserving any that are already present.
/// Values are percent-encoded with a small, dependency-free encoder sufficient
/// for the ASCII query values these protocols use.
pub(crate) fn append_query(url: &str, params: &HashMap<String, String>) -> String {
    if params.is_empty() {
        return url.to_string();
    }
    let mut out = url.to_string();
    let mut keys: Vec<_> = params.keys().collect();
    keys.sort(); // deterministic order for tests and cache keys
    for (i, key) in keys.iter().enumerate() {
        out.push(if i == 0 && !url.contains('?') {
            '?'
        } else {
            '&'
        });
        out.push_str(&percent_encode(key));
        out.push('=');
        out.push_str(&percent_encode(
            params.get(*key).map(String::as_str).unwrap_or(""),
        ));
    }
    out
}

fn percent_encode(value: &str) -> String {
    let mut out = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Extract a JSON object from a frame regardless of whether the peer used a
/// text or binary frame. Some gateways put JSON in binary frames; treating a
/// binary frame as opaque would silently drop the event.
pub(crate) fn json_from_frame(frame: &Inbound) -> Option<serde_json::Value> {
    let text = match frame {
        Inbound::Text(text) => Some(text.as_str()),
        Inbound::Binary(bytes) => std::str::from_utf8(bytes).ok(),
        _ => None,
    }?;
    serde_json::from_str(text).ok()
}

/// Decode a base64 field, returning `None` for an invalid or empty payload
/// instead of failing the session (a malformed fragment is skipped).
pub(crate) fn decode_base64(value: &str) -> Option<bytes::Bytes> {
    use base64::Engine;
    if value.is_empty() {
        return None;
    }
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .ok()
        .map(bytes::Bytes::from)
}

/// Encode bytes as a base64 string for a JSON audio frame.
pub(crate) fn encode_base64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheme_switching() {
        assert_eq!(
            ws_endpoint("https://api.test/v1").unwrap(),
            "wss://api.test/v1"
        );
        assert_eq!(
            ws_endpoint("http://localhost:8080").unwrap(),
            "ws://localhost:8080"
        );
        assert!(ws_endpoint("ftp://x").is_err());
    }

    #[test]
    fn query_is_sorted_and_encoded() {
        let mut params = HashMap::new();
        params.insert("model".to_string(), "whisper-1".to_string());
        params.insert("q".to_string(), "a b&c".to_string());
        let url = append_query("wss://x/v1?existing=1", &params);
        assert!(url.starts_with("wss://x/v1?existing=1&"));
        assert!(url.contains("model=whisper-1"));
        assert!(url.contains("q=a%20b%26c"));
    }

    #[test]
    fn binary_json_frames_are_visible() {
        let frame = Inbound::Binary(bytes::Bytes::from_static(br#"{"type":"x"}"#));
        assert_eq!(json_from_frame(&frame).unwrap()["type"], "x");
    }

    #[test]
    fn base64_round_trip() {
        let encoded = encode_base64(b"hello");
        assert_eq!(decode_base64(&encoded).unwrap().as_ref(), b"hello");
        assert!(decode_base64("").is_none());
    }
}
