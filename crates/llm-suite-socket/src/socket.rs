//! One socket: handshake, one reader task, one writer task, backpressure.
//!
//! Shape of the thing, and why:
//!
//! - **One reader task per socket.** Frames are interleaved on the wire by
//!   definition, so there can only be one consumer of the source; it pushes
//!   [`Inbound`] values into a queue that the owner drains through
//!   [`Socket::recv`].
//! - **One writer task per socket.** A `Sink` is not `Sync`, and several
//!   logical conversations may share one socket. Data frames arrive through a
//!   bounded queue, control frames (pong, close) through an unbounded one so a
//!   saturated audio uplink can never delay a keepalive reply.
//! - **Explicit pong forwarding.** The reader answers `Ping` through the
//!   writer instead of relying on tungstenite's internal queue, which only
//!   flushes on the next write — and an idle socket may not write for minutes
//!   while the server keeps pinging.
//! - **Errors are terminal.** A read or write failure closes the queue with
//!   the error, so a waiting consumer wakes up instead of hanging.
//!
//! Nothing here knows what a frame means. `response.create`, `session.update`
//! and a Deepgram audio upload are all just bytes on this layer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::{CloseFrame, WebSocketConfig};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{client_async_tls_with_config, MaybeTlsStream, WebSocketStream};

use crate::config::{SocketConfig, TlsPolicy};
use crate::error::{CloseInfo, SocketError, SocketResult};
use crate::frame::{Inbound, Outbound};
use crate::proxy::connect_tcp;
use crate::queue::InboundQueue;

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;
type WsSink = futures::stream::SplitSink<WsStream, Message>;
type WsSource = futures::stream::SplitStream<WsStream>;

/// State shared by the socket, its handle and both tasks.
struct Shared {
    closed: AtomicBool,
    info: Mutex<Option<CloseInfo>>,
    created: Instant,
    aging: crate::config::AgingPolicy,
}

impl Shared {
    fn new(aging: crate::config::AgingPolicy) -> Self {
        Self {
            closed: AtomicBool::new(false),
            info: Mutex::new(None),
            created: Instant::now(),
            aging,
        }
    }

    fn is_open(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
    }

    fn age(&self) -> Duration {
        self.created.elapsed()
    }

    fn info(&self) -> Option<CloseInfo> {
        match self.info.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Mark closed; the first caller wins so the original reason survives.
    fn close(&self, info: CloseInfo) -> bool {
        if self.closed.swap(true, Ordering::SeqCst) {
            return false;
        }
        if let Ok(mut slot) = self.info.lock() {
            *slot = Some(info);
        }
        true
    }

    fn closed_error(&self) -> SocketError {
        SocketError::Closed(
            self.info()
                .unwrap_or_else(|| CloseInfo::local("socket is closed")),
        )
    }
}

/// A cheap, cloneable sending/observation handle.
///
/// The receiving half stays on [`Socket`], which is what expresses "one read
/// loop per socket" in the type system: a caller cannot end up with two
/// consumers by cloning, because cloning only yields a handle.
#[derive(Clone)]
pub struct SocketHandle {
    data: mpsc::Sender<Outbound>,
    ctrl: mpsc::UnboundedSender<Outbound>,
    shared: Arc<Shared>,
    queue: Arc<InboundQueue>,
    max_frame: Option<usize>,
}

impl std::fmt::Debug for SocketHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SocketHandle")
            .field("open", &self.is_open())
            .field("age_secs", &self.age().as_secs())
            .field("dropped", &self.dropped_frames())
            .finish()
    }
}

impl SocketHandle {
    /// Send one frame and wait for it to be queued.
    ///
    /// Control and terminal frames belong here: they must reach the writer.
    pub async fn send(&self, frame: Outbound) -> SocketResult<()> {
        self.check_size(&frame)?;
        if !self.shared.is_open() {
            return Err(self.shared.closed_error());
        }
        if frame.is_close() {
            return self.send_ctrl(frame);
        }
        self.data
            .send(frame)
            .await
            .map_err(|_| SocketError::Closed(CloseInfo::local("writer task is gone")))
    }

    /// Queue one frame without waiting.
    ///
    /// Media frames belong here: blocking an audio capture loop on socket
    /// backpressure turns a hiccup into a dropout for the whole call.
    pub fn try_send(&self, frame: Outbound) -> SocketResult<()> {
        self.check_size(&frame)?;
        if !self.shared.is_open() {
            return Err(self.shared.closed_error());
        }
        if frame.is_close() {
            return self.send_ctrl(frame);
        }
        match self.data.try_send(frame) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                Err(SocketError::Backpressure { queue: "outbound" })
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(SocketError::Closed(CloseInfo::local("writer task is gone")))
            }
        }
    }

    fn send_ctrl(&self, frame: Outbound) -> SocketResult<()> {
        self.ctrl
            .send(frame)
            .map_err(|_| SocketError::Closed(CloseInfo::local("writer task is gone")))
    }

    fn check_size(&self, frame: &Outbound) -> SocketResult<()> {
        if let Some(max) = self.max_frame {
            let size = frame.len();
            if size > max {
                return Err(SocketError::FrameTooLarge { size, max });
            }
        }
        Ok(())
    }

    /// True while frames can still be sent and received.
    pub fn is_open(&self) -> bool {
        self.shared.is_open() && !self.queue.is_closed()
    }

    /// True once the socket passed its rotation age (never with
    /// `AgingPolicy::Never`).
    pub fn is_expired(&self) -> bool {
        self.shared.aging.expired(self.shared.age())
    }

    /// Time since the handshake completed.
    pub fn age(&self) -> Duration {
        self.shared.age()
    }

    /// Frames dropped so far because of `OverflowPolicy::DropOldest`.
    pub fn dropped_frames(&self) -> u64 {
        self.queue.dropped()
    }

    /// Why the socket closed, when it did.
    pub fn close_info(&self) -> Option<CloseInfo> {
        self.shared.info()
    }

    /// Start the close handshake and wake any waiting consumer.
    ///
    /// Idempotent: a second call is a no-op, which keeps `Drop` paths simple.
    pub fn close(&self) {
        let info = CloseInfo::local("closed locally");
        if self.shared.close(info.clone()) {
            let _ = self.ctrl.send(Outbound::Close(None));
            self.queue.close(info);
        }
    }
}

/// One live socket.
pub struct Socket {
    handle: SocketHandle,
    queue: Arc<InboundQueue>,
    reader: JoinHandle<()>,
    writer: JoinHandle<()>,
}

impl std::fmt::Debug for Socket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Socket")
            .field("open", &self.handle.is_open())
            .field("age_secs", &self.handle.age().as_secs())
            .finish()
    }
}

impl Socket {
    /// Open the socket: resolve the route, run the handshake, start both
    /// tasks.
    pub async fn connect(config: &SocketConfig) -> SocketResult<Self> {
        let uri = config
            .url
            .parse::<tokio_tungstenite::tungstenite::http::Uri>()
            .map_err(|err| SocketError::Connect(format!("invalid websocket endpoint: {err}")))?;
        let host = uri
            .host()
            .ok_or_else(|| SocketError::Connect("websocket endpoint has no host".to_string()))?
            .to_string();
        let default_port = match uri.scheme_str() {
            Some("wss") | Some("https") => 443,
            Some("ws") | Some("http") => 80,
            Some(other) => {
                return Err(SocketError::Connect(format!(
                    "scheme '{other}' is not a websocket scheme"
                )))
            }
            None => {
                return Err(SocketError::Connect(
                    "websocket endpoint has no scheme".to_string(),
                ))
            }
        };
        let port = uri.port_u16().unwrap_or(default_port);

        let stream = connect_tcp(
            host.as_str(),
            port,
            config.proxy.as_deref(),
            &config.no_proxy,
            config.connect_timeout,
        )
        .await?;

        let mut request =
            config.url.clone().into_client_request().map_err(|err| {
                SocketError::Connect(format!("invalid websocket handshake: {err}"))
            })?;
        for (name, value) in &config.headers {
            let lower = name.to_ascii_lowercase();
            // Reserved handshake headers are produced by the client; setting
            // them twice makes the server reject the upgrade.
            if matches!(
                lower.as_str(),
                "host"
                    | "connection"
                    | "upgrade"
                    | "sec-websocket-key"
                    | "sec-websocket-version"
                    | "sec-websocket-extensions"
                    | "content-length"
                    | "content-type"
            ) {
                continue;
            }
            match (
                tokio_tungstenite::tungstenite::http::HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) {
                (Ok(header_name), Ok(header_value)) => {
                    request.headers_mut().insert(header_name, header_value);
                }
                _ => {
                    // Never log the value: it is commonly a bearer token.
                    tracing::warn!(
                        header_name = name.as_str(),
                        "dropping invalid websocket header"
                    );
                }
            }
        }

        let ws_config = {
            // `WebSocketConfig` is `#[non_exhaustive]`: start from the default
            // and override, which also keeps future fields on their defaults.
            let mut ws_config = WebSocketConfig::default();
            if let Some(max) = config.max_frame_bytes {
                ws_config.max_message_size = Some(max);
                ws_config.max_frame_size = Some(max);
            }
            ws_config
        };

        let connector = match config.tls {
            TlsPolicy::Verify => None,
            TlsPolicy::AcceptInvalid => {
                tracing::warn!(
                    host = host.as_str(),
                    "websocket TLS verification is disabled for this socket"
                );
                Some(crate::tls::dangerous_connector()?)
            }
        };

        let upgrade = client_async_tls_with_config(request, stream, Some(ws_config), connector);
        let (socket, response) = match config.connect_timeout {
            Some(timeout) => match tokio::time::timeout(timeout, upgrade).await {
                Ok(result) => result,
                Err(_) => {
                    return Err(SocketError::Timeout {
                        phase: "upgrade",
                        ms: timeout.as_millis() as u64,
                    })
                }
            },
            None => upgrade.await,
        }
        .map_err(|err| {
            // Handshake failures carry the HTTP status when the server
            // answered at all; the body is not read, so nothing sensitive
            // leaks into the message.
            SocketError::Connect(format!("websocket upgrade failed: {err}"))
        })?;

        tracing::debug!(
            host = host.as_str(),
            status = response.status().as_u16(),
            "websocket connected"
        );

        let queue = Arc::new(InboundQueue::new(
            config.inbound_capacity(),
            config.overflow,
        ));
        let shared = Arc::new(Shared::new(config.aging));
        let (data_tx, data_rx) = mpsc::channel(config.outbound_capacity());
        let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();

        let handle = SocketHandle {
            data: data_tx,
            ctrl: ctrl_tx,
            shared: Arc::clone(&shared),
            queue: Arc::clone(&queue),
            max_frame: config.max_frame_bytes,
        };

        let (sink, source) = socket.split();
        let writer = spawn_writer(
            sink,
            data_rx,
            ctrl_rx,
            Arc::clone(&shared),
            Arc::clone(&queue),
        );
        let reader = spawn_reader(
            source,
            handle.clone(),
            Arc::clone(&shared),
            Arc::clone(&queue),
        );

        Ok(Self {
            handle,
            queue,
            reader,
            writer,
        })
    }

    /// A cloneable handle for sending and observing.
    pub fn handle(&self) -> SocketHandle {
        self.handle.clone()
    }

    /// Send through the handle (see [`SocketHandle::send`]).
    pub async fn send(&self, frame: Outbound) -> SocketResult<()> {
        self.handle.send(frame).await
    }

    /// Queue without waiting (see [`SocketHandle::try_send`]).
    pub fn try_send(&self, frame: Outbound) -> SocketResult<()> {
        self.handle.try_send(frame)
    }

    /// Next frame. `None` once the queue is closed **and** drained.
    pub async fn recv(&mut self) -> Option<SocketResult<Inbound>> {
        self.queue.recv().await
    }

    /// Begin the close handshake.
    pub fn close(&self) {
        self.handle.close();
    }

    /// True while frames can still travel.
    pub fn is_open(&self) -> bool {
        self.handle.is_open()
    }

    /// Time since the handshake completed.
    pub fn age(&self) -> Duration {
        self.handle.age()
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        // The tasks own their half of the stream; without this they would keep
        // the TCP connection alive until the peer closed it.
        self.reader.abort();
        self.writer.abort();
    }
}

fn spawn_writer(
    mut sink: WsSink,
    mut data: mpsc::Receiver<Outbound>,
    mut ctrl: mpsc::UnboundedReceiver<Outbound>,
    shared: Arc<Shared>,
    queue: Arc<InboundQueue>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            // Control frames first, always: a pong that waits behind a full
            // audio queue is a dead connection.
            let frame = tokio::select! {
                biased;
                ctrl_frame = ctrl.recv() => ctrl_frame,
                data_frame = data.recv() => data_frame,
            };
            let Some(frame) = frame else {
                break;
            };

            let closing = frame.is_close();
            if let Err(err) = sink.send(to_message(frame)).await {
                let info = CloseInfo::local(format!("write failed: {err}"));
                if shared.close(info.clone()) {
                    queue.fail(SocketError::Closed(info));
                }
                break;
            }
            if closing {
                let _ = sink.close().await;
                break;
            }
        }
    })
}

fn spawn_reader(
    mut source: WsSource,
    handle: SocketHandle,
    shared: Arc<Shared>,
    queue: Arc<InboundQueue>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let terminal = loop {
            match source.next().await {
                Some(Ok(Message::Text(text))) => {
                    if queue.push(Ok(Inbound::Text(text.to_string()))).is_err() {
                        break None;
                    }
                }
                Some(Ok(Message::Binary(bytes))) => {
                    // Never assume UTF-8 here: the payload may be audio, and
                    // the protocol layer decides what it is.
                    if queue.push(Ok(Inbound::Binary(bytes))).is_err() {
                        break None;
                    }
                }
                Some(Ok(Message::Ping(payload))) => {
                    // Answer explicitly: the writer may otherwise stay idle
                    // long enough for the server to drop us.
                    let _ = handle.ctrl.send(Outbound::Pong(payload.to_vec()));
                    if queue.push(Ok(Inbound::Ping(payload.to_vec()))).is_err() {
                        break None;
                    }
                }
                Some(Ok(Message::Pong(payload))) => {
                    if queue.push(Ok(Inbound::Pong(payload.to_vec()))).is_err() {
                        break None;
                    }
                }
                Some(Ok(Message::Close(frame))) => {
                    break Some(CloseInfo::remote(
                        frame.as_ref().map(|frame| u16::from(frame.code)),
                        frame
                            .as_ref()
                            .map(|frame| frame.reason.to_string())
                            .unwrap_or_else(|| "closed by server".to_string()),
                    ))
                }
                // Raw frames are an artefact of the streaming API; tungstenite
                // reassembles them before yielding a `Message`.
                Some(Ok(Message::Frame(_))) => {}
                Some(Err(err)) => {
                    break Some(CloseInfo::remote(close_code_of(&err), err.to_string()))
                }
                None => break Some(CloseInfo::remote(None, "stream ended")),
            }
        };

        let Some(info) = terminal else {
            // The queue itself refused a frame (overflow or local close); it
            // has already published the reason.
            shared.close(CloseInfo::local("reader stopped"));
            return;
        };

        tracing::debug!(reason = %info, "websocket reader finished");
        if shared.close(info.clone()) {
            queue.close(info);
        }
    })
}

fn to_message(frame: Outbound) -> Message {
    match frame {
        Outbound::Text(text) => Message::Text(text.into()),
        Outbound::Binary(bytes) => Message::Binary(bytes),
        Outbound::Ping(payload) => Message::Ping(payload.into()),
        Outbound::Pong(payload) => Message::Pong(payload.into()),
        Outbound::Close(None) => Message::Close(None),
        Outbound::Close(Some((code, reason))) => Message::Close(Some(CloseFrame {
            code: CloseCode::from(code),
            reason: reason.into(),
        })),
    }
}

/// Map a tungstenite error onto the RFC 6455 close code it implies, so
/// retryability follows the code table instead of the error text.
fn close_code_of(error: &tokio_tungstenite::tungstenite::Error) -> Option<u16> {
    use tokio_tungstenite::tungstenite::Error as WsError;
    match error {
        WsError::ConnectionClosed => Some(1000),
        WsError::AlreadyClosed => Some(1000),
        WsError::Protocol(_) => Some(1002),
        WsError::Capacity(_) => Some(1009),
        WsError::Io(_) | WsError::Tls(_) => None,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_codes_follow_the_error_kind() {
        use tokio_tungstenite::tungstenite::Error as WsError;
        assert_eq!(close_code_of(&WsError::ConnectionClosed), Some(1000));
        assert_eq!(close_code_of(&WsError::AlreadyClosed), Some(1000));
        assert_eq!(
            close_code_of(&WsError::Capacity(
                tokio_tungstenite::tungstenite::error::CapacityError::MessageTooLong {
                    size: 10,
                    max_size: 1
                }
            )),
            Some(1009)
        );
    }

    #[test]
    fn a_ticks_the_frame_size_guard() {
        let shared = Arc::new(Shared::new(crate::config::AgingPolicy::Never));
        let (data, _data_rx) = mpsc::channel(4);
        let (ctrl, _ctrl_rx) = mpsc::unbounded_channel();
        let handle = SocketHandle {
            data,
            ctrl,
            shared,
            queue: Arc::new(InboundQueue::new(
                4,
                crate::config::OverflowPolicy::FailTurn,
            )),
            max_frame: Some(4),
        };
        let error = handle
            .try_send(Outbound::Text("12345".to_string()))
            .expect_err("the frame is too large");
        assert!(matches!(
            error,
            SocketError::FrameTooLarge { size: 5, max: 4 }
        ));
        assert!(handle.try_send(Outbound::Text("1234".to_string())).is_ok());
    }
}
