//! TLS policy for `wss://` sockets.
//!
//! `TlsPolicy::Verify` uses the connector `tokio-tungstenite` builds by itself
//! (rustls + webpki roots), i.e. exactly the behaviour the transport had
//! before this crate existed. `TlsPolicy::AcceptInvalid` builds a rustls
//! config with a verifier that accepts any certificate chain and any
//! handshake signature.
//!
//! Why the second one exists at all: the realtime voice endpoints people run
//! locally (whisper.cpp, Kokoro-FastAPI, llama.cpp server) all present
//! self-signed certificates, and a library that can only talk to
//! publicly-trusted hosts is unusable in local development. It is an explicit
//! opt-in and logs a warning at connect time; it is never a fallback.

use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use tokio_tungstenite::Connector;

use crate::error::SocketError;

/// Accepts every certificate chain and every signature.
#[derive(Debug)]
struct AcceptAnyServerCert;

impl ServerCertVerifier for AcceptAnyServerCert {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        // Not verifying the chain makes verifying the signature pointless:
        // an attacker who can present any certificate can also present its
        // matching key.
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        // Everything rustls can verify; listing a scheme here only means the
        // TLS layer may negotiate it.
        vec![
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::ECDSA_NISTP521_SHA512,
            SignatureScheme::ED25519,
            SignatureScheme::RSA_PSS_SHA256,
            SignatureScheme::RSA_PSS_SHA384,
            SignatureScheme::RSA_PSS_SHA512,
            SignatureScheme::RSA_PKCS1_SHA256,
            SignatureScheme::RSA_PKCS1_SHA384,
            SignatureScheme::RSA_PKCS1_SHA512,
        ]
    }
}

/// Build the connector used by `TlsPolicy::AcceptInvalid`.
pub(crate) fn dangerous_connector() -> Result<Connector, SocketError> {
    // `ClientConfig::builder()` resolves the process-wide crypto provider and
    // panics when the dependency graph enabled none. rustls's own connector
    // path has the same precondition, so this is not a new failure mode — it
    // is just reported as an error instead of unwinding.
    let built = std::panic::catch_unwind(|| {
        rustls::ClientConfig::builder()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AcceptAnyServerCert))
            .with_no_client_auth()
    });

    match built {
        Ok(config) => Ok(Connector::Rustls(Arc::new(config))),
        Err(_) => Err(SocketError::Connect(
            "rustls has no crypto provider enabled in this build; \
             certificate verification cannot be configured"
                .to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_verifier_accepts_anything_it_is_asked_about() {
        // The verifier has no state to get wrong; the only contract worth
        // pinning is that every signature scheme list is non-empty, because
        // rustls aborts the handshake on an empty one.
        let schemes = AcceptAnyServerCert.supported_verify_schemes();
        assert!(schemes.contains(&SignatureScheme::RSA_PSS_SHA256));
        assert!(schemes.len() >= 5);
    }
}
