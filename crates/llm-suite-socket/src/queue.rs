//! The inbound queue: the one place a full buffer has a *policy*.
//!
//! `tokio::mpsc` gives one behaviour — fail the send — which is right for an
//! event stream and wrong for media. Rather than bend it, the socket owns a
//! small queue that can also drop the oldest data frame and count the loss.
//!
//! Ordering rule: every frame that was queued before the terminal
//! [`Inbound::Closed`] is delivered before it, so a consumer that iterates to
//! `None` has still seen the whole tail of the conversation.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};

use tokio::sync::Notify;

use crate::config::OverflowPolicy;
use crate::error::{CloseInfo, SocketError};
use crate::frame::Inbound;

/// One slot of the queue.
type Item = Result<Inbound, SocketError>;

struct State {
    items: VecDeque<Item>,
    closed: bool,
    dropped: u64,
}

/// Bounded queue with an overflow policy.
pub(crate) struct InboundQueue {
    state: Mutex<State>,
    notify: Notify,
    capacity: usize,
    overflow: OverflowPolicy,
}

impl std::fmt::Debug for InboundQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock();
        f.debug_struct("InboundQueue")
            .field("len", &state.items.len())
            .field("capacity", &self.capacity)
            .field("closed", &state.closed)
            .field("dropped", &state.dropped)
            .finish()
    }
}

impl InboundQueue {
    pub(crate) fn new(capacity: usize, overflow: OverflowPolicy) -> Self {
        Self {
            state: Mutex::new(State {
                items: VecDeque::with_capacity(capacity.min(64)),
                closed: false,
                dropped: 0,
            }),
            notify: Notify::new(),
            capacity: capacity.max(1),
            overflow,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        match self.state.lock() {
            Ok(guard) => guard,
            // A poisoned lock means a consumer panicked mid-recv; the queue
            // itself is still consistent (all mutations are single-step).
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Frames dropped so far because of `OverflowPolicy::DropOldest`.
    pub(crate) fn dropped(&self) -> u64 {
        self.lock().dropped
    }

    /// Queue one frame, applying the overflow policy.
    ///
    /// Returns the error the caller must propagate to its own loop: for
    /// `FailTurn` the queue closes and the reader stops; `DropOldest` returns
    /// `Ok(())` because the frame was accepted after evicting an older one.
    pub(crate) fn push(&self, item: Item) -> Result<(), SocketError> {
        let mut state = self.lock();
        if state.closed {
            return Err(SocketError::Closed(CloseInfo::local("socket closed")));
        }

        if state.items.len() >= self.capacity {
            match self.overflow {
                OverflowPolicy::FailTurn => {
                    // Every frame matters on this socket, so a consumer that
                    // stopped draining is a turn-level failure, not a reason to
                    // silently reinterpret the stream. Clear what is queued so
                    // memory stops growing and surface the error first.
                    state.items.clear();
                    let error = SocketError::Backpressure { queue: "inbound" };
                    state.items.push_back(Err(error.clone()));
                    state.closed = true;
                    drop(state);
                    self.notify.notify_waiters();
                    return Err(error);
                }
                OverflowPolicy::DropOldest => {
                    if let Some(index) = state
                        .items
                        .iter()
                        .position(|slot| matches!(slot, Ok(frame) if frame.is_data()))
                    {
                        state.items.remove(index);
                        state.dropped += 1;
                    } else if state.items.pop_front().is_some() {
                        // Only control frames queued: still make room, but this
                        // should never happen — control frames are tiny.
                        state.dropped += 1;
                    }
                }
            }
        }

        state.items.push_back(item);
        drop(state);
        self.notify.notify_one();
        Ok(())
    }

    /// Append the terminal slot and stop accepting frames.
    fn finish(&self, terminal: Item) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        state.items.push_back(terminal);
        state.closed = true;
        drop(state);
        self.notify.notify_waiters();
    }

    /// Report a close and refuse anything further.
    pub(crate) fn close(&self, info: CloseInfo) {
        self.finish(Ok(Inbound::Closed(info)));
    }

    /// Report a terminal error and refuse anything further.
    pub(crate) fn fail(&self, error: SocketError) {
        self.finish(Err(error));
    }

    /// True once no further frames will be accepted.
    pub(crate) fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Next frame, waiting while the queue is empty and open.
    ///
    /// `None` means the queue is closed *and* drained.
    pub(crate) async fn recv(&self) -> Option<Item> {
        loop {
            // `enable()` before the emptiness check is what makes this
            // wakeup-safe: a push that lands between the check and the await
            // would otherwise be lost.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            {
                let mut state = self.lock();
                if let Some(item) = state.items.pop_front() {
                    return Some(item);
                }
                if state.closed {
                    return None;
                }
            }

            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    fn text(value: &str) -> Item {
        Ok(Inbound::Text(value.to_string()))
    }

    #[tokio::test]
    async fn frames_keep_their_order_and_the_terminal_frame_is_last() {
        let queue = InboundQueue::new(8, OverflowPolicy::FailTurn);
        queue.push(text("a")).unwrap();
        queue
            .push(Ok(Inbound::Binary(Bytes::from_static(b"\xff"))))
            .unwrap();
        queue.close(CloseInfo::remote(Some(1000), "done"));

        let mut seen = Vec::new();
        while let Some(item) = queue.recv().await {
            seen.push(item.unwrap());
        }
        assert_eq!(seen.len(), 3);
        assert!(matches!(seen[0], Inbound::Text(ref t) if t == "a"));
        assert!(matches!(seen[1], Inbound::Binary(_)));
        assert!(seen[2].is_closed(), "the close notification comes last");
        assert!(queue.recv().await.is_none(), "a drained closed queue ends");
    }

    #[tokio::test]
    async fn fail_turn_reports_backpressure_and_stops_accepting_frames() {
        let queue = InboundQueue::new(2, OverflowPolicy::FailTurn);
        queue.push(text("a")).unwrap();
        queue.push(text("b")).unwrap();

        let error = queue.push(text("c")).expect_err("the queue is full");
        assert!(matches!(
            error,
            SocketError::Backpressure { queue: "inbound" }
        ));

        // The error is what the consumer sees first; nothing pretends the
        // dropped frames were delivered.
        match queue.recv().await {
            Some(Err(SocketError::Backpressure { .. })) => {}
            other => panic!("expected backpressure, got {other:?}"),
        }
        assert!(queue.recv().await.is_none());
        assert!(queue.is_closed());
    }

    #[tokio::test]
    async fn drop_oldest_evicts_media_and_keeps_control_frames() {
        let queue = InboundQueue::new(3, OverflowPolicy::DropOldest);
        queue.push(Ok(Inbound::Ping(vec![1]))).unwrap();
        queue.push(text("audio-1")).unwrap();
        queue.push(text("audio-2")).unwrap();

        // The ping is a control frame: it survives, the oldest data frame goes.
        queue.push(text("audio-3")).unwrap();
        assert_eq!(queue.dropped(), 1);
        queue.close(CloseInfo::local("done"));

        let mut seen = Vec::new();
        while let Some(item) = queue.recv().await {
            seen.push(item.unwrap());
        }
        assert!(matches!(seen[0], Inbound::Ping(_)), "{seen:?}");
        assert!(matches!(seen[1], Inbound::Text(ref t) if t == "audio-2"));
        assert!(matches!(seen[2], Inbound::Text(ref t) if t == "audio-3"));
    }

    #[tokio::test]
    async fn a_failure_reaches_a_waiting_consumer() {
        let queue = std::sync::Arc::new(InboundQueue::new(4, OverflowPolicy::FailTurn));
        let consumer = std::sync::Arc::clone(&queue);
        let task = tokio::spawn(async move { consumer.recv().await });
        tokio::task::yield_now().await;
        queue.fail(SocketError::Io("broken pipe".to_string()));
        match task.await.unwrap() {
            Some(Err(SocketError::Io(message))) => assert!(message.contains("broken pipe")),
            other => panic!("expected an io error, got {other:?}"),
        }
    }
}
