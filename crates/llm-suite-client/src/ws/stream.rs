//! `MessageStream` over a WebSocket lane.
//!
//! Structurally a 1:1 sibling of `SseMessageStream`: pull an item, parse it,
//! push it through the accumulator, map `Accumulated` onto the public stream
//! contract. The differences are all about what the socket does *not*
//! guarantee:
//!
//! - **Terminal reconciliation.** The socket may omit the setup events the SSE
//!   stream sends, and `ToolCallState::assemble` drops any call whose name was
//!   never announced. Left alone that turns "the model called a tool" into an
//!   empty `tool_calls` array downstream — silent corruption, worse than an
//!   error. On the terminal frame this stream therefore compares the
//!   accumulated view against the authoritative `response` object and appends
//!   the missing calls as snapshot deltas. It only ever *adds*: deltas already
//!   forwarded are never retracted.
//! - **No replay.** A close after the first delta surfaces as an error instead
//!   of a reconnect, because the server cannot restore the response.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use async_trait::async_trait;
use llm_suite_codec::error::LlmError;
use llm_suite_codec::LlmCodec;
use llm_suite_types::llm::{
    LlmRequest, MessageStreamEvent, MessageStreamText, MessageStreamToolCallDelta, WS_REPLAYED_KEY,
    WS_WARMUP_KEY,
};
use tokio_util::sync::CancellationToken;

use super::connection::{WsConnection, WsLane};
use crate::stream::accumulator::{Accumulated, MessageAccumulator};
use crate::stream::MessageStream;

pub struct WsMessageStream {
    lane: WsLane,
    codec: Arc<dyn LlmCodec>,
    cancel: Option<CancellationToken>,
    accumulator: MessageAccumulator,
    pending_end: bool,
    done: bool,
    /// Events decoded from one frame that have not been routed yet (a frame
    /// can carry a usage event and a terminal event together).
    pending_raw: VecDeque<MessageStreamEvent>,
    /// Response id of this turn, needed for server-side cancellation.
    response_id: Option<String>,
    /// True once a text delta reached the accumulator.
    saw_text: bool,
    /// Tool-call indexes whose name was announced by the stream.
    named_calls: HashSet<usize>,
    /// Kept for reconciliation: text-mode tool calls are extracted from the
    /// answer, which needs the request.
    request: Arc<LlmRequest>,
    /// Connection kept alive for the cancel path.
    connection: Arc<WsConnection>,
    /// The turn reached its terminal frame.
    finished: bool,
    /// This turn only warmed request state (`generate: false`). Recorded on the
    /// final message so hosts can account for the otherwise invisible tokens.
    warmup: bool,
    /// The stream recovered part of its answer from the terminal snapshot
    /// instead of receiving it as deltas. See the module-level note.
    replayed: bool,
}

impl WsMessageStream {
    pub fn new(
        lane: WsLane,
        connection: Arc<WsConnection>,
        codec: Arc<dyn LlmCodec>,
        cancel: Option<CancellationToken>,
        dead_loop_config: Option<&llm_suite_types::llm::DeadLoopDetectionConfig>,
        request: Arc<LlmRequest>,
    ) -> Self {
        let warmup = request.conversation.as_ref().is_some_and(|c| c.is_warmup());
        Self {
            lane,
            codec,
            cancel,
            accumulator: MessageAccumulator::new(dead_loop_config),
            pending_end: false,
            done: false,
            pending_raw: VecDeque::new(),
            response_id: None,
            saw_text: false,
            named_calls: HashSet::new(),
            request,
            connection,
            finished: false,
            warmup,
            replayed: false,
        }
    }

    /// The response id of this turn, available once `response.created` (or the
    /// terminal frame) arrived. Hosts use it as the next turn's
    /// `previous_response_id`.
    pub fn response_id(&self) -> Option<&str> {
        self.response_id.as_deref()
    }

    /// Compare the accumulated view with the authoritative terminal snapshot
    /// and return the events needed to close the gap.
    ///
    /// Only additive: a call whose name was announced is left untouched, and
    /// text is only injected when the stream delivered none at all.
    fn reconcile(&mut self, snapshot: &serde_json::Value) -> Vec<MessageStreamEvent> {
        let mut extra = Vec::new();

        if let Some(output) = snapshot.get("output").and_then(|v| v.as_array()) {
            for (index, item) in output.iter().enumerate() {
                if item.get("type").and_then(|v| v.as_str()) != Some("function_call") {
                    continue;
                }
                if self.named_calls.contains(&index) {
                    continue;
                }
                let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                    // Even the authoritative view has no name: nothing usable
                    // to synthesize, and inventing one would be worse.
                    continue;
                };
                tracing::warn!(
                    index,
                    name,
                    "websocket stream never announced a tool call; recovering it from the terminal snapshot"
                );
                self.replayed = true;
                extra.push(MessageStreamEvent::ToolCallDelta(
                    MessageStreamToolCallDelta {
                        index,
                        id: item.get("id").and_then(|v| v.as_str()).map(String::from),
                        call_id: item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                        name: Some(name.to_string()),
                        arguments: item
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                        thought_signature: None,
                        is_snapshot: true,
                    },
                ));
                self.named_calls.insert(index);
            }
        }

        if !self.saw_text {
            if let Ok(Some(parsed)) = self.codec.parse_terminal_snapshot(snapshot, &self.request) {
                if let Some(content) = parsed.content.filter(|content| !content.is_empty()) {
                    tracing::warn!(
                        chars = content.len(),
                        "websocket stream delivered no text delta; recovering it from the terminal snapshot"
                    );
                    self.replayed = true;
                    self.saw_text = true;
                    extra.push(MessageStreamEvent::Text(MessageStreamText {
                        text: content,
                        snapshot: String::new(),
                    }));
                }
            }
        }

        extra
    }

    /// Consume one frame into the pending queue, reconciling on a terminal
    /// frame first.
    fn ingest(&mut self, mut frame: llm_suite_codec::codecs::WsFrame) {
        if let Some(id) = frame.response_id.take() {
            self.response_id = Some(id);
        }

        let mut events = Vec::new();
        if let Some(snapshot) = frame.snapshot.as_ref() {
            events.extend(self.reconcile(snapshot));
        }
        events.extend(frame.events);
        self.pending_raw.extend(events);
    }

    /// Attach the transport-visibility flags to a turn's final message.
    ///
    /// Both flags account for tokens the caller cannot otherwise see:
    /// warm-up emits no output, and a snapshot replay means intermediate
    /// deltas were never delivered. Existing turns set neither, so their
    /// message metadata is byte-for-byte unchanged.
    fn decorate_final(&self, event: MessageStreamEvent) -> MessageStreamEvent {
        if !self.warmup && !self.replayed {
            return event;
        }
        let MessageStreamEvent::FinalMessage(mut final_message) = event else {
            return event;
        };
        let metadata = final_message
            .message
            .metadata
            .get_or_insert_with(Default::default);
        if self.warmup {
            metadata.insert(WS_WARMUP_KEY.to_string(), serde_json::json!(true));
        }
        if self.replayed {
            metadata.insert(WS_REPLAYED_KEY.to_string(), serde_json::json!(true));
        }
        MessageStreamEvent::FinalMessage(final_message)
    }

    /// Cancel the lane and, when configured, the server-side generation.
    fn detach(&mut self) {
        let abandoned = !self.finished;
        let cancelled = self
            .cancel
            .as_ref()
            .map(|token| token.is_cancelled())
            .unwrap_or(false);
        if !(abandoned || cancelled) {
            return;
        }
        let Some(response_id) = self.response_id.clone() else {
            return;
        };
        // The socket has no `response.cancel` client event, so the remote stop
        // is an HTTP call. Fire and forget: the caller already moved on, and a
        // failure here only means the server keeps generating (and billing),
        // which the profile's `cancel_remote` flag opted into anyway.
        let connection = Arc::clone(&self.connection);
        tokio::spawn(async move {
            if let Err(err) = connection.cancel_remote(&response_id).await {
                tracing::warn!(
                    response_id,
                    error = %err,
                    "websocket remote cancel failed; the server may still be generating"
                );
            }
        });
    }
}

impl Drop for WsMessageStream {
    fn drop(&mut self) {
        // Releasing the lane first keeps the connection's capacity honest even
        // if the cancel call below never completes.
        self.lane.guard.release();
        self.detach();
    }
}

#[async_trait]
impl MessageStream for WsMessageStream {
    async fn next(&mut self) -> Option<Result<MessageStreamEvent, LlmError>> {
        if self.done {
            return None;
        }

        if self.pending_end {
            self.pending_end = false;
            self.done = true;
            self.finished = true;
            return Some(Ok(MessageStreamEvent::End(
                llm_suite_types::llm::MessageStreamEnd {},
            )));
        }

        if let Some(ref cancel) = self.cancel {
            if cancel.is_cancelled() {
                self.done = true;
                return Some(Err(LlmError::Cancelled));
            }
        }

        loop {
            let raw_event = if let Some(event) = self.pending_raw.pop_front() {
                event
            } else {
                match self.lane.rx.recv().await {
                    Some(Ok(mut frame)) => {
                        // A lost chain is the one error the caller must see as
                        // an `Err`: only they can decide to re-send the full
                        // input. Every other error keeps the SSE event shape,
                        // so an existing consumer sees no difference.
                        if let Some(LlmError::PreviousResponseNotFound(message)) =
                            frame.error.take()
                        {
                            self.done = true;
                            return Some(Err(LlmError::PreviousResponseNotFound(message)));
                        }
                        self.ingest(frame);
                        if self.pending_raw.is_empty() {
                            continue;
                        }
                        self.pending_raw
                            .pop_front()
                            .expect("non-empty checked above")
                    }
                    Some(Err(error)) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                    None => {
                        // The reader fails every lane on shutdown, so a closed
                        // channel without a queued error means the lane ended
                        // without a terminal frame.
                        self.done = true;
                        return Some(Err(LlmError::WsClosed {
                            code: None,
                            reason: "lane closed before the response completed".to_string(),
                        }));
                    }
                }
            };

            match &raw_event {
                MessageStreamEvent::Text(_) => self.saw_text = true,
                MessageStreamEvent::ToolCallDelta(delta) if delta.name.is_some() => {
                    self.named_calls.insert(delta.index);
                }
                _ => {}
            }

            match self.accumulator.push(raw_event) {
                Accumulated::Consumed => continue,
                Accumulated::Forwarded(event) => return Some(Ok(event)),
                Accumulated::Finalized(event) => {
                    self.pending_end = true;
                    return Some(Ok(self.decorate_final(event)));
                }
                Accumulated::Aborted(event) => {
                    self.done = true;
                    self.finished = true;
                    return Some(Ok(event));
                }
            }
        }
    }
}
