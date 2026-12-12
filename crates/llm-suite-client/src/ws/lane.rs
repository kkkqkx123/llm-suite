//! Lane registry: which `stream_id` a turn runs on, and which lanes are busy.
//!
//! A lane is one FIFO channel on a single socket. The server serializes
//! requests that share a `stream_id` and runs different ones concurrently, so
//! the client must never let two turns share a lane at the same time — the
//! second one would silently queue behind the first and look "sent but
//! stalled" to its caller.
//!
//! Admission is therefore explicit: a busy lane fails with
//! [`LlmError::WsLaneBusy`] instead of queueing, and an exhausted budget fails
//! with [`LlmError::WsLaneLimitReached`] (retryable on another connection)
//! instead of growing past the server's 16 in-flight / 32 named-lane caps.

use std::sync::Arc;

use llm_suite_codec::codecs::WsFrame;
use llm_suite_codec::error::{LlmError, LlmResult};
use tokio::sync::mpsc;

/// Capacity of one lane's frame buffer.
///
/// Deep enough that a slow consumer never drops frames during a normal turn,
/// shallow enough that a stuck consumer surfaces as an error instead of
/// growing memory without bound.
const LANE_BUFFER: usize = 512;

/// One item handed to a lane consumer.
pub type FrameItem = Result<WsFrame, LlmError>;

/// Receiving end owned by the stream adapter for the duration of a turn.
pub type FrameRx = mpsc::Receiver<FrameItem>;
/// Sending end owned by the lane table and used by the reader task.
pub type FrameTx = mpsc::Sender<FrameItem>;

/// Limits enforced per connection, mirroring the server's documented caps.
#[derive(Debug, Clone, Copy)]
pub struct LaneLimit {
    /// Named lanes (server cap: 32).
    pub named: u16,
    /// Concurrent in-flight responses (server cap: 16).
    pub in_flight: u16,
}

impl Default for LaneLimit {
    fn default() -> Self {
        Self {
            named: 16,
            in_flight: 16,
        }
    }
}

impl LaneLimit {
    /// Clamp a configured budget to what the server will actually accept.
    pub fn clamped(named: u16, in_flight: u16) -> Self {
        Self {
            named: named.clamp(1, 32),
            in_flight: in_flight.clamp(1, 16),
        }
    }
}

#[derive(Debug)]
struct LaneEntry {
    /// `None` for the implicit default channel (the payload omits `stream_id`).
    stream_id: Option<String>,
    /// Receiver is `Some` exactly while a turn owns the lane.
    tx: Option<FrameTx>,
    active: bool,
}

impl LaneEntry {
    fn is_free(&self) -> bool {
        !self.active && self.tx.is_none()
    }
}

/// The lanes of one connection.
#[derive(Debug)]
pub struct LaneTable {
    limit: LaneLimit,
    lanes: Vec<LaneEntry>,
    /// Monotonic counter used to name automatically allocated lanes.
    next_auto: u64,
}

impl LaneTable {
    pub fn new(limit: LaneLimit) -> Self {
        Self {
            limit,
            lanes: Vec::new(),
            next_auto: 0,
        }
    }

    /// Lanes currently holding a turn.
    pub fn in_flight(&self) -> usize {
        self.lanes.iter().filter(|lane| lane.active).count()
    }

    /// Lanes that have ever been named (including recycled ones).
    pub fn named(&self) -> usize {
        self.lanes
            .iter()
            .filter(|lane| lane.stream_id.is_some())
            .count()
    }

    /// Free named lanes, for metrics and for the pool's capacity planning.
    pub fn idle(&self) -> usize {
        self.lanes.iter().filter(|lane| lane.is_free()).count()
    }

    /// Reserve a lane for one turn.
    ///
    /// `preferred` is the caller's `conversation.stream_id`: a specific lane
    /// when set, "any lane" when absent. Returns the lane index, the receiving
    /// end, and the `stream_id` the request must be stamped with — an
    /// auto-allocated lane gets a generated name so parallel unpinned turns do
    /// not serialize on the implicit channel.
    pub fn acquire(
        &mut self,
        preferred: Option<&str>,
    ) -> Result<(usize, FrameRx, Option<String>), LlmError> {
        if self.in_flight() >= self.limit.in_flight as usize {
            return Err(LlmError::WsLaneLimitReached);
        }

        match preferred {
            Some(stream_id) => {
                validate_stream_id(stream_id)?;
                if let Some(index) = self
                    .lanes
                    .iter()
                    .position(|lane| lane.stream_id.as_deref() == Some(stream_id))
                {
                    if !self.lanes[index].is_free() {
                        return Err(LlmError::WsLaneBusy(stream_id.to_string()));
                    }
                    return self.activate(index, Some(stream_id.to_string()));
                }
                if self.named() >= self.limit.named as usize {
                    return Err(LlmError::WsLaneLimitReached);
                }
                let index = self.push_entry(Some(stream_id.to_string()));
                self.activate(index, Some(stream_id.to_string()))
            }
            None => {
                // The implicit channel is free: use it, and keep the payload
                // byte-identical to what a caller who pinned nothing expects.
                if let Some(index) = self
                    .lanes
                    .iter()
                    .position(|lane| lane.stream_id.is_none() && lane.is_free())
                {
                    return self.activate(index, None);
                }
                // No implicit channel yet: create it rather than a named one.
                if !self.lanes.iter().any(|lane| lane.stream_id.is_none()) {
                    let index = self.push_entry(None);
                    return self.activate(index, None);
                }
                // The implicit channel is taken, so this turn needs its own
                // lane: sharing it would serialize the two server-side.
                if self.named() >= self.limit.named as usize {
                    return Err(LlmError::WsLaneLimitReached);
                }
                self.next_auto += 1;
                let stream_id = format!("auto-{}", self.next_auto);
                let index = self.push_entry(Some(stream_id.clone()));
                self.activate(index, Some(stream_id))
            }
        }
    }

    fn push_entry(&mut self, stream_id: Option<String>) -> usize {
        self.lanes.push(LaneEntry {
            stream_id,
            tx: None,
            active: false,
        });
        self.lanes.len() - 1
    }

    fn activate(
        &mut self,
        index: usize,
        stream_id: Option<String>,
    ) -> Result<(usize, FrameRx, Option<String>), LlmError> {
        let (tx, rx) = mpsc::channel(LANE_BUFFER);
        let lane = &mut self.lanes[index];
        lane.tx = Some(tx);
        lane.active = true;
        Ok((index, rx, stream_id))
    }

    /// Release a lane once its turn is over. The receiver is dropped by the
    /// caller, so the entry becomes free and reusable.
    pub fn release(&mut self, index: usize) {
        if let Some(lane) = self.lanes.get_mut(index) {
            lane.active = false;
            lane.tx = None;
        }
    }

    /// Deliver one frame to the lane its `stream_id` belongs to.
    ///
    /// Frames whose `stream_id` is unknown (or that carry none) go to the
    /// implicit lane when it is active: they stay visible without changing any
    /// lane's state. Dropping them silently would hide server-side errors.
    ///
    /// Returns `false` when no active lane could take the frame.
    pub fn dispatch(&mut self, stream_id: Option<&str>, item: FrameItem) -> bool {
        let target = match stream_id {
            Some(id) => self
                .lanes
                .iter()
                .position(|lane| lane.active && lane.stream_id.as_deref() == Some(id))
                .or_else(|| {
                    self.lanes
                        .iter()
                        .position(|lane| lane.active && lane.stream_id.is_none())
                }),
            None => self
                .lanes
                .iter()
                .position(|lane| lane.active && lane.stream_id.is_none())
                .or_else(|| self.lanes.iter().position(|lane| lane.active)),
        };

        let Some(index) = target else {
            return false;
        };
        let Some(tx) = self.lanes[index].tx.as_ref() else {
            return false;
        };

        match tx.try_send(item) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(item)) => {
                // A full lane means the consumer stopped draining. Failing the
                // turn is honest; dropping frames would corrupt the snapshot.
                let _ = tx.try_send(Err(LlmError::StreamError(
                    "websocket lane buffer overflow".to_string(),
                )));
                tracing::warn!(
                    stream_id = self.lanes[index]
                        .stream_id
                        .as_deref()
                        .unwrap_or("(default)"),
                    "websocket lane buffer full"
                );
                drop(item);
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }

    /// Fail every active lane: the connection is going away and any pending
    /// `next()` must return an error instead of hanging forever.
    pub fn fail_all(&mut self, error: &LlmError) {
        for lane in self.lanes.iter_mut() {
            if let Some(tx) = lane.tx.as_ref() {
                // One slot is enough: each receiver is already waiting.
                let _ = tx.try_send(Err(clone_error(error)));
            }
            lane.active = false;
        }
    }
}

/// `LlmError` is not `Clone` (it wraps `reqwest::Error` and `serde_json::Error`),
/// so the variants this transport needs to fan out to several lanes are
/// rebuilt by value.
fn clone_error(error: &LlmError) -> LlmError {
    match error {
        LlmError::WsClosed { code, reason } => LlmError::WsClosed {
            code: *code,
            reason: reason.clone(),
        },
        LlmError::WsConnect(message) => LlmError::WsConnect(message.clone()),
        LlmError::WsLaneBusy(message) => LlmError::WsLaneBusy(message.clone()),
        LlmError::WsLaneLimitReached => LlmError::WsLaneLimitReached,
        LlmError::PreviousResponseNotFound(message) => {
            LlmError::PreviousResponseNotFound(message.clone())
        }
        LlmError::StreamError(message) => LlmError::StreamError(message.clone()),
        LlmError::ConfigError(message) => LlmError::ConfigError(message.clone()),
        LlmError::ProviderError {
            status,
            message,
            retry_after_ms,
        } => LlmError::ProviderError {
            status: *status,
            message: message.clone(),
            retry_after_ms: *retry_after_ms,
        },
        LlmError::ProxyError(message) => LlmError::ProxyError(message.clone()),
        LlmError::Cancelled => LlmError::Cancelled,
        LlmError::Timeout(ms) => LlmError::Timeout(*ms),
        other => LlmError::StreamError(other.to_string()),
    }
}

/// `stream_id` must be 1..=256 characters of `[A-Za-z0-9_\-.]`; the server
/// rejects anything else with `invalid_stream_id`. Validating locally turns a
/// round trip into an immediate, actionable error.
pub fn validate_stream_id(stream_id: &str) -> LlmResult<()> {
    if stream_id.is_empty() || stream_id.len() > 256 {
        return Err(LlmError::ConfigError(format!(
            "stream_id must be 1..=256 characters, got {}",
            stream_id.len()
        )));
    }
    if !stream_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(LlmError::ConfigError(
            "stream_id may only contain letters, digits, '_', '-' and '.'".to_string(),
        ));
    }
    Ok(())
}

/// Keeps a lane reserved for exactly as long as one turn's stream lives.
///
/// The guard is the only way to release a lane, so an early return, a dropped
/// stream or a cancelled future all free it — a leaked reservation would
/// shrink the connection's capacity until the socket rotated.
#[derive(Debug)]
pub struct LaneGuard {
    table: Arc<std::sync::Mutex<LaneTable>>,
    index: usize,
    stream_id: Option<String>,
    released: bool,
}

impl LaneGuard {
    pub fn new(
        table: Arc<std::sync::Mutex<LaneTable>>,
        index: usize,
        stream_id: Option<String>,
    ) -> Self {
        Self {
            table,
            index,
            stream_id,
            released: false,
        }
    }

    /// The `stream_id` this turn was stamped with (`None` for the implicit
    /// channel).
    pub fn stream_id(&self) -> Option<&str> {
        self.stream_id.as_deref()
    }

    /// Release the lane early; dropping the guard does the same.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let Ok(mut table) = self.table.lock() {
            table.release(self.index);
        }
    }
}

impl Drop for LaneGuard {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(named: u16, in_flight: u16) -> LaneTable {
        LaneTable::new(LaneLimit::clamped(named, in_flight))
    }

    #[test]
    fn an_unpinned_turn_uses_the_implicit_channel() {
        let mut table = table(4, 4);
        let (_index, _rx, stream_id) = table.acquire(None).expect("lane must be granted");
        assert_eq!(stream_id, None, "the implicit channel needs no stream_id");
        assert_eq!(table.in_flight(), 1);
    }

    #[test]
    fn a_second_unpinned_turn_gets_its_own_named_lane() {
        // Two turns without a pinned lane must still run in parallel; sharing
        // the implicit channel would serialize them server-side.
        let mut table = table(4, 4);
        let (first, _rx1, first_id) = table.acquire(None).expect("first lane");
        let (_second, _rx2, second_id) = table.acquire(None).expect("second lane");
        assert_eq!(first_id, None);
        assert_eq!(second_id.as_deref(), Some("auto-1"));
        table.release(first);
        // The implicit channel is free again and is preferred over a new lane.
        let (_third, _rx3, third_id) = table.acquire(None).expect("third lane");
        assert_eq!(third_id, None);
    }

    #[test]
    fn a_pinned_lane_is_reused_and_refuses_concurrent_use() {
        let mut table = table(4, 4);
        let (index, _rx, stream_id) = table.acquire(Some("planner")).expect("lane");
        assert_eq!(stream_id.as_deref(), Some("planner"));

        let busy = table
            .acquire(Some("planner"))
            .expect_err("lane must be busy");
        assert!(matches!(&busy, LlmError::WsLaneBusy(id) if id == "planner"));
        assert!(!busy.is_retryable(), "a busy lane is a caller bug");

        table.release(index);
        let (_again, _rx2, again) = table.acquire(Some("planner")).expect("lane is free again");
        assert_eq!(again.as_deref(), Some("planner"));
    }

    #[test]
    fn the_in_flight_cap_is_enforced() {
        let mut table = table(8, 2);
        let _a = table.acquire(None).expect("first");
        let _b = table.acquire(None).expect("second");
        let denied = table.acquire(None).expect_err("third must be denied");
        assert!(matches!(denied, LlmError::WsLaneLimitReached));
        assert!(
            denied.is_retryable(),
            "another connection can take the turn"
        );
    }

    #[test]
    fn the_named_lane_cap_is_enforced() {
        let mut table = table(2, 16);
        let _a = table.acquire(Some("a")).expect("a");
        let _b = table.acquire(Some("b")).expect("b");
        let denied = table
            .acquire(Some("c"))
            .expect_err("third name must be denied");
        assert!(matches!(denied, LlmError::WsLaneLimitReached));
    }

    #[test]
    fn an_invalid_stream_id_fails_before_the_server_sees_it() {
        let mut table = table(4, 4);
        for bad in ["", "with space", "na/me", "emoji🙂"] {
            let error = table.acquire(Some(bad)).expect_err("must be rejected");
            assert!(matches!(error, LlmError::ConfigError(_)), "{bad}");
        }
        assert!(table.acquire(Some(&"a".repeat(257))).is_err());
        assert!(table.acquire(Some(&"a".repeat(256))).is_ok());
    }

    #[test]
    fn frames_route_to_their_lane_and_unknown_ids_fall_back_to_the_implicit_one() {
        let mut table = table(4, 4);
        let (_a_index, mut a_rx, _) = table.acquire(Some("lane-a")).expect("a");
        let (_b_index, mut b_rx, _) = table.acquire(Some("lane-b")).expect("b");

        assert!(table.dispatch(Some("lane-b"), Ok(WsFrame::default())));
        assert!(b_rx.try_recv().is_ok());
        assert!(
            a_rx.try_recv().is_err(),
            "the other lane must stay untouched"
        );

        // An unknown id is delivered to the implicit lane when one is active.
        let (_implicit, mut implicit_rx, _) = table.acquire(None).expect("implicit");
        assert!(table.dispatch(Some("ghost"), Ok(WsFrame::default())));
        assert!(implicit_rx.try_recv().is_ok());
    }

    #[test]
    fn failing_all_wakes_every_pending_consumer() {
        let mut table = table(4, 4);
        let (_a, mut a_rx, _) = table.acquire(Some("a")).expect("a");
        let (_b, mut b_rx, _) = table.acquire(Some("b")).expect("b");

        table.fail_all(&LlmError::WsClosed {
            code: Some(1006),
            reason: "gone".to_string(),
        });

        for rx in [&mut a_rx, &mut b_rx] {
            match rx.try_recv() {
                Ok(Err(LlmError::WsClosed { code, .. })) => assert_eq!(code, Some(1006)),
                other => panic!("expected a close error, got {other:?}"),
            }
        }
        assert_eq!(table.in_flight(), 0, "a dead connection holds no turns");
    }

    #[test]
    fn a_dropped_guard_frees_the_lane() {
        let table = Arc::new(std::sync::Mutex::new(table(4, 4)));
        let (index, rx, stream_id) = table.lock().unwrap().acquire(Some("planner")).unwrap();
        {
            let _guard = LaneGuard::new(table.clone(), index, stream_id);
            assert!(table.lock().unwrap().acquire(Some("planner")).is_err());
        }
        drop(rx);
        assert!(
            table.lock().unwrap().acquire(Some("planner")).is_ok(),
            "dropping the guard must release the lane"
        );
    }
}
