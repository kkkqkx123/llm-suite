//! Provider-neutral realtime events.
//!
//! Every protocol's `decode` maps its wire events into this one vocabulary so
//! a host's event loop does not grow a branch per provider. The vocabulary is
//! deliberately small and additive: unknown provider events are ignored by the
//! protocol decoder (and counted), never forwarded as an error, so a provider
//! adding a bookkeeping event cannot break an otherwise healthy session.

use bytes::Bytes;
use llm_suite_types::{AudioStreamFormat, AudioUsage};

use crate::error::RealtimeError;

/// One event surfaced by a realtime session.
#[derive(Debug, Clone)]
pub enum RealtimeEvent {
    /// The provider accepted the session and reported its identity.
    SessionReady {
        session_id: Option<String>,
        model: Option<String>,
    },
    /// The detector (server- or client-side) believes the user started speaking.
    SpeechStarted,
    /// The user stopped speaking.
    SpeechStopped,
    /// A transcription fragment for the user's audio.
    InputTranscript {
        text: String,
        is_final: bool,
        item_id: Option<String>,
    },
    /// An audio fragment produced by the model.
    OutputAudio {
        bytes: Bytes,
        format: AudioStreamFormat,
        response_id: Option<String>,
    },
    /// The current model audio reply is complete.
    OutputAudioDone,
    /// Transcript of the model's speech.
    OutputTranscript { text: String, done: bool },
    /// The model requested a tool call.
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
    /// A full response/turn completed.
    TurnDone {
        response_id: Option<String>,
        usage: Option<AudioUsage>,
    },
    /// Rate-limit information the provider chose to push.
    RateLimits(serde_json::Value),
    /// A provider-reported error that did not tear down the socket.
    ProviderError(RealtimeError),
}
