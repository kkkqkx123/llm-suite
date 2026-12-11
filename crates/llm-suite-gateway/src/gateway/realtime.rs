//! Gateway entry points for realtime voice sessions.
//!
//! Profile → endpoint resolution is shared with the other media capabilities
//! ([`super::media::resolve_media_endpoint`]); this module only chooses the
//! protocol from the profile's `Custom` format hint and builds the session.
//! Sessions are **not** pooled: a voice session owns its socket for its whole
//! life, so reusing one would leak another conversation's state.

use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_realtime::config::RealtimeConfig;
use llm_suite_realtime::protocol::deepgram_live::DeepgramLive;
use llm_suite_realtime::protocol::elevenlabs_ws::ElevenLabsStreamInput;
use llm_suite_realtime::protocol::openai_realtime::OpenAiRealtime;
use llm_suite_realtime::{
    LiveSynthesizer, LiveTranscriber, RealtimeProtocolKind, Session, TurnDetection, VoiceAgent,
};
use llm_suite_types::AudioStreamFormat;

use super::media::MediaKind;
use super::LlmGateway;

/// Resolve the protocol kind from a profile's `Custom` format hint.
fn protocol_kind(hint: Option<&str>) -> LlmResult<RealtimeProtocolKind> {
    match hint.map(str::to_ascii_lowercase).as_deref() {
        Some("deepgram") => Ok(RealtimeProtocolKind::DeepgramLive),
        Some("elevenlabs") => Ok(RealtimeProtocolKind::ElevenLabs),
        Some("openai-realtime") | Some("openai_realtime") => Ok(RealtimeProtocolKind::OpenAiRealtime),
        Some("openai-transcription") | Some("openai_transcription") => {
            Ok(RealtimeProtocolKind::OpenAiTranscription)
        }
        Some("gemini") | Some("gemini-live") => Ok(RealtimeProtocolKind::GeminiLive),
        // Deepgram is the default live-ASR choice, mirroring how the
        // transcription gateway defaults an unhinted profile to OpenAI shape.
        None => Ok(RealtimeProtocolKind::DeepgramLive),
        Some(other) => Err(LlmError::ConfigError(format!(
            "unknown realtime protocol hint '{other}'"
        ))),
    }
}

impl LlmGateway {
    /// Open a live transcription session for a profile.
    ///
    /// The returned transcriber streams the same `TranscriptEvent` shape as the
    /// HTTP streaming path, so host consumption code does not change.
    pub async fn open_live_transcriber(
        &self,
        profile_id: &str,
        turn_detection: TurnDetection,
        host_format: Option<AudioStreamFormat>,
    ) -> LlmResult<LiveTranscriber<DeepgramLive>> {
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Realtime)
            .await?;
        let kind = protocol_kind(endpoint.protocol_hint.as_deref())?;
        if kind != RealtimeProtocolKind::DeepgramLive {
            return Err(LlmError::ConfigError(format!(
                "profile '{profile_id}' realtime protocol {kind:?} is not a live transcriber on this entry point"
            )));
        }
        let config: RealtimeConfig = endpoint.into_realtime_config(kind, turn_detection);
        let session = Session::open(DeepgramLive, config, host_format)
            .await
            .map_err(|err| LlmError::ConfigError(err.to_string()))?;
        Ok(LiveTranscriber::new(session))
    }

    /// Open a live synthesis session for an ElevenLabs stream-input profile.
    pub async fn open_live_synthesizer(
        &self,
        profile_id: &str,
    ) -> LlmResult<LiveSynthesizer> {
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Realtime)
            .await?;
        let kind = protocol_kind(endpoint.protocol_hint.as_deref())?;
        if kind != RealtimeProtocolKind::ElevenLabs {
            return Err(LlmError::ConfigError(format!(
                "profile '{profile_id}' realtime protocol {kind:?} is not a stream-input synthesizer"
            )));
        }
        let config: RealtimeConfig = endpoint.into_realtime_config(kind, TurnDetection::Client);
        let session = Session::open(ElevenLabsStreamInput, config, None)
            .await
            .map_err(|err| LlmError::ConfigError(err.to_string()))?;
        Ok(LiveSynthesizer::new(session))
    }

    /// Open a full-duplex voice agent for an OpenAI Realtime profile.
    pub async fn open_voice_agent(
        &self,
        profile_id: &str,
        turn_detection: TurnDetection,
    ) -> LlmResult<VoiceAgent<OpenAiRealtime>> {
        let endpoint = self
            .resolve_media_endpoint(profile_id, MediaKind::Realtime)
            .await?;
        let kind = protocol_kind(endpoint.protocol_hint.as_deref())?;
        if kind != RealtimeProtocolKind::OpenAiRealtime {
            return Err(LlmError::ConfigError(format!(
                "profile '{profile_id}' realtime protocol {kind:?} is not a full-duplex voice agent"
            )));
        }
        let config: RealtimeConfig = endpoint.into_realtime_config(kind, turn_detection);
        let session = Session::open(OpenAiRealtime, config, None)
            .await
            .map_err(|err| LlmError::ConfigError(err.to_string()))?;
        Ok(VoiceAgent::new(session))
    }
}
