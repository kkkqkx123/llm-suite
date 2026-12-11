//! A protocol-agnostic WebSocket transport.
//!
//! This crate knows about **frames**, not about meaning: it can open a socket
//! (through a proxy, with either TLS policy), keep one reader and one writer
//! alive, reply to pings, apply a backpressure policy and close cleanly. What
//! a `Text` frame *is* — a `response.create`, a `session.update`, a Deepgram
//! `KeepAlive` — is decided one layer above.
//!
//! ## Why it is a crate of its own
//!
//! The Responses socket implementation lives in `llm-suite-client`, which
//! depends on the codec, the token counter, the message model and the tool-call
//! machinery. A realtime audio crate that only needs a socket would pull that
//! whole stack in. Keeping the socket here keeps the dependency graph honest:
//!
//! ```text
//! llm-suite-socket   (this crate: tokio, rustls through tungstenite, no llm types)
//!        ^
//!        ├── llm-suite-client   (Responses: lanes, codec parsing, streams)
//!        └── llm-suite-realtime (voice sessions, per-protocol codecs)
//! ```
//!
//! The error type is [`SocketError`] for the same reason: a capability crate
//! whose error type is `ProviderError` must be able to use the socket without
//! learning about `LlmError`.
//!
//! ## What a caller has to decide
//!
//! Three policies, all defaulting to "the way the event-stream transport
//! already behaved":
//!
//! | knob | event stream | realtime media |
//! |---|---|---|
//! | [`OverflowPolicy`] | `FailTurn` — a dropped frame corrupts the snapshot | `DropOldest` — a late audio frame is worthless |
//! | [`AgingPolicy`] | `RotateAfter(56 min)` | `Never` — the session *is* the connection |
//! | [`TlsPolicy`] | `Verify` | `Verify`, or `AcceptInvalid` for local endpoints |
//!
//! ## Minimal use
//!
//! ```no_run
//! use llm_suite_socket::{Inbound, Outbound, Socket, SocketConfig};
//!
//! # async fn run() -> Result<(), llm_suite_socket::SocketError> {
//! let mut socket = Socket::connect(&SocketConfig::new("wss://example.test/v1/ws")).await?;
//! socket.send(Outbound::text(r#"{"type":"session.update"}"#)).await?;
//! while let Some(frame) = socket.recv().await {
//!     match frame? {
//!         Inbound::Text(text) => println!("{text}"),
//!         Inbound::Binary(bytes) => println!("{} bytes", bytes.len()),
//!         Inbound::Closed(info) => break,
//!         _ => {}
//!     }
//! }
//! # Ok(())
//! # }
//! ```

#![deny(missing_docs)]

pub mod config;
pub mod error;
pub mod frame;
pub mod proxy;
pub mod socket;

mod queue;
mod tls;

pub use config::{AgingPolicy, OverflowPolicy, SocketConfig, TlsPolicy};
pub use error::{CloseInfo, SocketError, SocketResult};
pub use frame::{Inbound, Outbound};
pub use socket::{Socket, SocketHandle};
