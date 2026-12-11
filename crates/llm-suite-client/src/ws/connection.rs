//! One Responses socket: handshake, lane routing, ageing.
//!
//! The transport itself (TCP, proxy, TLS, one reader, one writer, ping/pong,
//! backpressure) now lives in `llm-suite-socket`; what stays here is everything
//! that is specific to the Responses protocol:
//!
//! - **Lane routing.** Frames from different lanes are interleaved on the wire,
//!   so a single hub task owns the socket and dispatches each frame by
//!   `stream_id` into the lane that asked for it.
//! - **Codec parsing.** `parse_ws_frame` turns a text frame into events, a
//!   terminal snapshot and a classified error. A frame the codec cannot parse
//!   means the wire and the parser disagree, which closes the socket instead of
//!   corrupting every lane.
//! - **`response.create` stamping.** `type` and `stream_id` are written here
//!   because only the connection knows which lane was actually granted.
//! - **Ageing.** The server drops a socket at 60 minutes regardless of traffic;
//!   rotating earlier moves that failure out of a live turn.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_codec::LlmCodec;
use llm_suite_socket::{
    AgingPolicy, Inbound, Outbound, OverflowPolicy, Socket, SocketConfig, SocketError, SocketHandle,
    TlsPolicy,
};

use super::lane::{FrameRx, LaneGuard, LaneLimit, LaneTable};

/// Socket-level knobs that are not part of a profile's request shape.
///
/// Kept out of [`WsConnectConfig`] on purpose: that struct is built by the
/// gateway and embedded in tests, and adding a field to it would break every
/// caller for a knob that only the local-endpoint case needs.
#[derive(Debug, Clone, Copy, Default)]
pub struct WsOptions {
    /// Certificate policy for `wss://` endpoints.
    pub tls: TlsPolicy,
}

/// Everything needed to open a socket for one profile.
#[derive(Clone)]
pub struct WsConnectConfig {
    /// `ws(s)://…/responses`, derived by the codec.
    pub endpoint: String,
    /// Plain-HTTP twin of `endpoint`, used for the cancel and compact calls.
    pub http_endpoint: String,
    /// Auth, identity and profile headers copied from a codec-built request.
    /// `Upgrade` / `Connection` / `Sec-WebSocket-*` are added by the
    /// handshake and must not be duplicated here.
    pub headers: Vec<(String, String)>,
    pub proxy: Option<String>,
    pub no_proxy: Vec<String>,
    pub connect_timeout: Option<Duration>,
    /// Proactive rotation age, always below the server's 60-minute cap.
    pub rotate_after: Duration,
    pub limit: LaneLimit,
    /// Issue `POST /responses/{id}/cancel` when a turn is cancelled.
    pub cancel_remote: bool,
    /// Bound for the auxiliary HTTP calls (cancel, compact).
    pub http_timeout: Duration,
}

impl std::fmt::Debug for WsConnectConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `headers` carries credentials; keep them out of Debug output.
        f.debug_struct("WsConnectConfig")
            .field("endpoint", &self.endpoint)
            .field("header_count", &self.headers.len())
            .field("proxy", &self.proxy.is_some())
            .field("rotate_after", &self.rotate_after)
            .field("limit", &self.limit)
            .field("cancel_remote", &self.cancel_remote)
            .finish()
    }
}

impl WsConnectConfig {
    /// Translate into the protocol-agnostic socket config.
    ///
    /// Every choice here preserves the behaviour the transport had before the
    /// socket layer was extracted: a deep inbound queue, fail-the-turn on
    /// overflow, and rotation at `rotate_after`.
    fn socket_config(&self, options: &WsOptions) -> SocketConfig {
        SocketConfig {
            url: self.endpoint.clone(),
            headers: self.headers.clone(),
            proxy: self.proxy.clone(),
            no_proxy: self.no_proxy.clone(),
            connect_timeout: self.connect_timeout,
            tls: options.tls,
            max_frame_bytes: None,
            outbound_capacity: llm_suite_socket::config::DEFAULT_OUTBOUND_CAPACITY,
            inbound_capacity: LANE_BUFFER_DEPTH,
            overflow: OverflowPolicy::FailTurn,
            aging: AgingPolicy::RotateAfter(self.rotate_after),
        }
    }
}

/// Inbound depth of the socket queue.
///
/// One lane already buffers 512 frames, so the socket queue mainly absorbs the
/// burst between two hub iterations; keeping it at the same depth avoids a
/// second, invisible loss point.
const LANE_BUFFER_DEPTH: usize = 512;

/// A lane reserved for one turn: the frame receiver plus the release guard.
#[derive(Debug)]
pub struct WsLane {
    pub guard: LaneGuard,
    pub rx: FrameRx,
}

/// State shared by the connection and its hub task.
struct ConnectionShared {
    lanes: Arc<Mutex<LaneTable>>,
    closed: AtomicBool,
    close_reason: Mutex<Option<String>>,
}

impl ConnectionShared {
    fn new(lanes: Arc<Mutex<LaneTable>>) -> Self {
        Self {
            lanes,
            closed: AtomicBool::new(false),
            close_reason: Mutex::new(None),
        }
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    fn reason(&self) -> Option<String> {
        match self.close_reason.lock() {
            Ok(reason) => reason.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Mark the socket dead and wake every waiting lane exactly once.
    fn shutdown(&self, error: LlmError) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        let rendered = error.to_string();
        {
            let mut table = match self.lanes.lock() {
                Ok(table) => table,
                Err(poisoned) => poisoned.into_inner(),
            };
            table.fail_all(&error);
        }
        if let Ok(mut reason) = self.close_reason.lock() {
            *reason = Some(rendered);
        }
    }
}

/// A live socket with its lane table.
pub struct WsConnection {
    endpoint: String,
    http_endpoint: String,
    headers: Vec<(String, String)>,
    socket: SocketHandle,
    shared: Arc<ConnectionShared>,
    created: Instant,
    rotate_after: Duration,
    cancel_remote: bool,
    http: reqwest::Client,
}

impl std::fmt::Debug for WsConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WsConnection")
            .field("endpoint", &self.endpoint)
            .field("age_secs", &self.created.elapsed().as_secs())
            .field("closed", &self.shared.is_closed())
            .finish()
    }
}

impl WsConnection {
    /// Open a socket and start its hub task with the default socket options.
    pub async fn connect(
        config: &WsConnectConfig,
        codec: Arc<dyn LlmCodec>,
    ) -> LlmResult<Arc<Self>> {
        Self::connect_with(config, codec, WsOptions::default()).await
    }

    /// Open a socket with explicit socket-level options.
    pub async fn connect_with(
        config: &WsConnectConfig,
        codec: Arc<dyn LlmCodec>,
        options: WsOptions,
    ) -> LlmResult<Arc<Self>> {
        let socket = Socket::connect(&config.socket_config(&options))
            .await
            .map_err(map_socket_error)?;

        let lanes = Arc::new(Mutex::new(LaneTable::new(config.limit)));
        let shared = Arc::new(ConnectionShared::new(Arc::clone(&lanes)));
        let connection = Arc::new(Self {
            endpoint: config.endpoint.clone(),
            http_endpoint: config.http_endpoint.clone(),
            headers: config.headers.clone(),
            socket: socket.handle(),
            shared,
            created: Instant::now(),
            rotate_after: config.rotate_after,
            cancel_remote: config.cancel_remote,
            http: reqwest::Client::builder()
                .timeout(config.http_timeout)
                .build()
                .map_err(|err| LlmError::WsConnect(format!("cannot build HTTP client: {err}")))?,
        });

        tokio::spawn(run_hub(socket, codec, Arc::clone(&connection)));
        Ok(connection)
    }

    /// True while the socket can still carry a turn and has not aged out.
    pub fn is_usable(&self) -> bool {
        self.socket.is_open()
            && !self.shared.is_closed()
            && self.created.elapsed() < self.rotate_after
    }

    /// Time since the handshake completed.
    pub fn age(&self) -> Duration {
        self.created.elapsed()
    }

    pub fn endpoint(&self) -> &str {
        self.endpoint.as_str()
    }

    /// Reserve a lane for one turn.
    pub fn acquire(&self, preferred: Option<&str>) -> LlmResult<WsLane> {
        if self.shared.is_closed() {
            let reason = self
                .shared
                .reason()
                .unwrap_or_else(|| "connection closed".to_string());
            return Err(LlmError::WsClosed {
                code: None,
                reason,
            });
        }

        let table = Arc::clone(&self.shared.lanes);
        let (index, rx, stream_id) = {
            let mut guard = match table.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.acquire(preferred)?
        };
        Ok(WsLane {
            guard: LaneGuard::new(table, index, stream_id),
            rx,
        })
    }

    /// Send one `response.create` on `stream_id`.
    ///
    /// `type` and `stream_id` are stamped here because only the connection
    /// knows which lane was actually granted. Sending is non-blocking: one turn
    /// writes exactly one control frame, so a full outbound queue means the
    /// writer task is wedged and reporting that beats hanging.
    pub fn send_create(
        &self,
        stream_id: Option<&str>,
        mut body: serde_json::Value,
    ) -> LlmResult<()> {
        if self.shared.is_closed() {
            return Err(LlmError::WsClosed {
                code: None,
                reason: "connection closed before send".to_string(),
            });
        }
        let Some(object) = body.as_object_mut() else {
            return Err(LlmError::ConfigError(
                "websocket payload must be a JSON object".to_string(),
            ));
        };
        object.insert(
            "type".to_string(),
            serde_json::Value::String("response.create".to_string()),
        );
        match stream_id {
            Some(id) => {
                object.insert(
                    "stream_id".to_string(),
                    serde_json::Value::String(id.to_string()),
                );
            }
            None => {
                object.remove("stream_id");
            }
        }

        let text = serde_json::to_string(&body)?;
        self.socket.try_send(Outbound::Text(text)).map_err(|err| match err {
            // The writer stopped draining: report instead of waiting forever.
            SocketError::Backpressure { .. } => LlmError::StreamError(
                "websocket outbound queue is full; the writer task is not draining".to_string(),
            ),
            other => map_socket_error(other),
        })
    }

    /// Warm the request state (`generate: false`) and return the response id
    /// the server prepared, so the next turn can chain from it.
    ///
    /// The lane is reserved and released around the call, so a warm-up never
    /// blocks a real turn beyond the time the server needs to answer.
    pub async fn warmup(
        &self,
        mut body: serde_json::Value,
        timeout: Duration,
    ) -> LlmResult<Option<String>> {
        if let Some(object) = body.as_object_mut() {
            object.insert("generate".to_string(), serde_json::Value::Bool(false));
        }
        let mut lane = self.acquire(None)?;
        let stream_id = lane.guard.stream_id().map(str::to_string);
        self.send_create(stream_id.as_deref(), body)?;

        let wait = async {
            while let Some(item) = lane.rx.recv().await {
                let frame = item?;
                if let Some(error) = frame.error {
                    return Err(error);
                }
                if frame.terminal {
                    return Ok(frame.response_id);
                }
            }
            Err(LlmError::WsClosed {
                code: None,
                reason: "connection closed during warm-up".to_string(),
            })
        };

        let result = tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| LlmError::Timeout(timeout.as_millis() as u64))?;
        lane.guard.release();
        result
    }

    /// Ask the server to stop generating, when the profile opted in.
    ///
    /// The protocol has no `response.cancel` client event, so this is a plain
    /// HTTP call. A failure is reported but never fails the caller: the local
    /// detach already happened.
    pub async fn cancel_remote(&self, response_id: &str) -> LlmResult<()> {
        if !self.cancel_remote {
            return Ok(());
        }
        let url = format!(
            "{}/{}/cancel",
            self.http_endpoint.trim_end_matches('/'),
            response_id
        );
        let mut request = self.http.post(&url);
        for (name, value) in &self.headers {
            request = request.header(name.as_str(), value.as_str());
        }
        let response = request.send().await.map_err(|err| {
            LlmError::WsClosed {
                code: None,
                reason: format!("cancel request failed: {err}"),
            }
        })?;
        if !response.status().is_success() {
            return Err(LlmError::ProviderError {
                status: Some(response.status().as_u16()),
                message: "cancel request was rejected".to_string(),
                retry_after_ms: None,
            });
        }
        Ok(())
    }

    /// `POST /responses/compact`: returns the compacted input window.
    ///
    /// The window replaces `input` on the next socket turn and starts a new
    /// chain (no `previous_response_id`), per the endpoint's contract.
    pub async fn compact(&self, body: serde_json::Value) -> LlmResult<serde_json::Value> {
        let url = format!(
            "{}/compact",
            self.http_endpoint.trim_end_matches('/')
        );
        let mut request = self.http.post(&url).json(&body);
        for (name, value) in &self.headers {
            request = request.header(name.as_str(), value.as_str());
        }
        let response = request.send().await.map_err(|err| LlmError::WsClosed {
            code: None,
            reason: format!("compact request failed: {err}"),
        })?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(LlmError::ProviderError {
                status: Some(status.as_u16()),
                message: text,
                retry_after_ms: None,
            });
        }
        serde_json::from_str(&text).map_err(LlmError::SerializationError)
    }

    /// Close the socket and fail any lane still waiting.
    pub fn close(&self) {
        self.socket.close();
        self.shared.shutdown(LlmError::WsClosed {
            code: Some(1000),
            reason: "closed locally".to_string(),
        });
    }

    /// Named-lane usage, for metrics: `(in_flight, idle)`.
    pub fn lane_usage(&self) -> (usize, usize) {
        match self.shared.lanes.lock() {
            Ok(table) => (table.in_flight(), table.idle()),
            Err(poisoned) => {
                let table = poisoned.into_inner();
                (table.in_flight(), table.idle())
            }
        }
    }
}

/// The single consumer of the socket: parse a frame, route it to its lane, and
/// publish the terminal reason exactly once.
async fn run_hub(mut socket: Socket, codec: Arc<dyn LlmCodec>, connection: Arc<WsConnection>) {
    let reason = loop {
        match socket.recv().await {
            Some(Ok(Inbound::Text(text))) => {
                if let Err(error) = route(&connection, &codec, text.as_str()) {
                    break error;
                }
            }
            // A binary frame is data, not an error. Some gateways wrap JSON in
            // binary frames, so a UTF-8 payload is routed like text; anything
            // else cannot belong to the Responses protocol and is dropped with
            // a warning instead of killing the socket (and its other lanes).
            Some(Ok(Inbound::Binary(bytes))) => match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    if let Err(error) = route(&connection, &codec, text) {
                        break error;
                    }
                }
                Err(_) => tracing::warn!(
                    endpoint = connection.endpoint.as_str(),
                    bytes = bytes.len(),
                    "dropping a binary websocket frame that is not UTF-8"
                ),
            },
            Some(Ok(Inbound::Closed(info))) => {
                break LlmError::WsClosed {
                    code: info.code,
                    reason: info.reason,
                }
            }
            // Ping/pong are already answered by the socket; they exist here to
            // keep the match exhaustive without a wildcard.
            Some(Ok(Inbound::Ping(_))) | Some(Ok(Inbound::Pong(_))) => {}
            Some(Err(error)) => break map_socket_error(error),
            None => {
                break LlmError::WsClosed {
                    code: None,
                    reason: "stream ended".to_string(),
                }
            }
        }
    };

    tracing::debug!(
        endpoint = connection.endpoint.as_str(),
        reason = %reason,
        "websocket hub finished"
    );
    connection.shared.shutdown(reason);
}

/// Parse one text frame and hand it to its lane.
fn route(
    connection: &Arc<WsConnection>,
    codec: &Arc<dyn LlmCodec>,
    text: &str,
) -> Result<(), LlmError> {
    let frame = match codec.parse_ws_frame(text) {
        Ok(Some(frame)) => frame,
        // No WS support in this codec (or an empty frame): nothing a lane could
        // use. Reported at debug level because a silent drop here is the
        // hardest kind of "connected but nothing happens" to diagnose.
        Ok(None) => {
            tracing::debug!(
                endpoint = connection.endpoint.as_str(),
                "codec produced no frame for a websocket message"
            );
            return Ok(());
        }
        Err(err) => {
            // A frame the codec cannot parse means the wire and the parser
            // disagree; keeping the socket would corrupt every lane.
            return Err(LlmError::WsClosed {
                code: Some(1002),
                reason: format!("unparseable frame: {err}"),
            });
        }
    };

    let stream_id = frame.stream_id.clone();
    let delivered = connection
        .shared
        .lanes
        .lock()
        .map(|mut table| table.dispatch(stream_id.as_deref(), Ok(frame)))
        .unwrap_or(false);
    if !delivered {
        tracing::debug!(
            stream_id = stream_id.as_deref().unwrap_or("(default)"),
            "dropping websocket frame with no active lane"
        );
    }
    Ok(())
}

/// Map the socket error surface onto the client's error type.
fn map_socket_error(error: SocketError) -> LlmError {
    match error {
        SocketError::Connect(message) => LlmError::WsConnect(message),
        SocketError::Proxy(message) => LlmError::ProxyError(message),
        SocketError::Closed(info) => LlmError::WsClosed {
            code: info.code,
            reason: info.reason,
        },
        SocketError::Backpressure { queue } => {
            LlmError::StreamError(format!("websocket {queue} queue overflow"))
        }
        SocketError::FrameTooLarge { size, max } => LlmError::StreamError(format!(
            "websocket frame of {size} bytes exceeds the {max}-byte limit"
        )),
        SocketError::Io(message) => LlmError::WsClosed {
            code: None,
            reason: message,
        },
        SocketError::Timeout { phase, ms } => {
            tracing::debug!(phase, ms, "websocket phase timed out");
            LlmError::Timeout(ms)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> WsConnectConfig {
        WsConnectConfig {
            endpoint: "wss://gw.test/v1/responses".to_string(),
            http_endpoint: "https://gw.test/v1/responses".to_string(),
            headers: vec![(
                "Authorization".to_string(),
                "Bearer sk-secret".to_string(),
            )],
            proxy: None,
            no_proxy: Vec::new(),
            connect_timeout: None,
            rotate_after: Duration::from_secs(60),
            limit: LaneLimit::default(),
            cancel_remote: false,
            http_timeout: Duration::from_secs(5),
        }
    }

    #[test]
    fn config_debug_hides_credentials() {
        let rendered = format!("{:?}", config());
        assert!(!rendered.contains("sk-secret"), "{rendered}");
        assert!(rendered.contains("header_count"));
    }

    #[test]
    fn the_socket_config_keeps_the_responses_behaviour() {
        let socket = config().socket_config(&WsOptions::default());
        assert_eq!(socket.url, "wss://gw.test/v1/responses");
        assert_eq!(socket.overflow, OverflowPolicy::FailTurn);
        assert_eq!(socket.tls, TlsPolicy::Verify);
        assert_eq!(socket.inbound_capacity, LANE_BUFFER_DEPTH);
        // Rotation stays on, at the profile's age.
        assert!(socket
            .aging
            .expired(Duration::from_secs(60)));
        assert!(!socket.aging.expired(Duration::from_secs(59)));
    }

    #[test]
    fn the_tls_policy_travels_without_touching_the_connect_config() {
        let options = WsOptions {
            tls: TlsPolicy::AcceptInvalid,
        };
        let socket = config().socket_config(&options);
        assert_eq!(socket.tls, TlsPolicy::AcceptInvalid);
    }

    #[test]
    fn socket_errors_map_onto_the_client_error_set() {
        assert!(matches!(
            map_socket_error(SocketError::Connect("x".to_string())),
            LlmError::WsConnect(_)
        ));
        assert!(matches!(
            map_socket_error(SocketError::Proxy("x".to_string())),
            LlmError::ProxyError(_)
        ));
        match map_socket_error(SocketError::Closed(
            llm_suite_socket::CloseInfo::remote(Some(1011), "boom"),
        )) {
            LlmError::WsClosed { code, reason } => {
                assert_eq!(code, Some(1011));
                assert_eq!(reason, "boom");
            }
            other => panic!("expected WsClosed, got {other:?}"),
        }
        assert!(matches!(
            map_socket_error(SocketError::Backpressure { queue: "inbound" }),
            LlmError::StreamError(_)
        ));
        assert!(matches!(
            map_socket_error(SocketError::Timeout {
                phase: "upgrade",
                ms: 42
            }),
            LlmError::Timeout(42)
        ));
        // Connect failures are retryable, a closed socket is not.
        assert!(map_socket_error(SocketError::Connect("x".to_string())).is_retryable());
    }
}
