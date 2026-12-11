//! One WebSocket connection: handshake, one reader, one writer, ageing.
//!
//! Shape of the thing, and why:
//!
//! - **One reader task per connection.** Frames from different lanes are
//!   interleaved on the wire, so a per-lane reader is impossible; the reader
//!   parses each frame once and routes it by `stream_id`.
//! - **One writer task per connection.** A `Sink` is not `Sync`, and two turns
//!   on different lanes must be able to write concurrently.
//! - **Explicit pong forwarding.** The reader replies to `Ping` through the
//!   writer instead of relying on tungstenite's internal queue, which only
//!   flushes on the next write — and an idle connection may not write for
//!   minutes while the server keeps pinging.
//! - **Ageing.** The server drops a socket at 60 minutes regardless of
//!   traffic; rotating earlier moves that failure out of a live turn.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_codec::LlmCodec;
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{client_async_tls_with_config, MaybeTlsStream, WebSocketStream};

use super::lane::{FrameRx, LaneGuard, LaneLimit, LaneTable};
use super::proxy::connect_tcp;

/// Outbound frames the writer task owns.
enum WriterMsg {
    Text(String),
    Pong(Vec<u8>),
    Close,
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

/// A lane reserved for one turn: the frame receiver plus the release guard.
#[derive(Debug)]
pub struct WsLane {
    pub guard: LaneGuard,
    pub rx: FrameRx,
}

/// A live socket with its lane table.
pub struct WsConnection {
    endpoint: String,
    http_endpoint: String,
    headers: Vec<(String, String)>,
    writer: mpsc::UnboundedSender<WriterMsg>,
    lanes: Arc<Mutex<LaneTable>>,
    closed: AtomicBool,
    close_reason: Mutex<Option<String>>,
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
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish()
    }
}

impl WsConnection {
    /// Open a socket and start its reader and writer tasks.
    pub async fn connect(
        config: &WsConnectConfig,
        codec: Arc<dyn LlmCodec>,
    ) -> LlmResult<Arc<Self>> {
        let uri = config
            .endpoint
            .parse::<tokio_tungstenite::tungstenite::http::Uri>()
            .map_err(|err| LlmError::WsConnect(format!("invalid websocket endpoint: {err}")))?;
        let host = uri
            .host()
            .ok_or_else(|| LlmError::WsConnect("websocket endpoint has no host".to_string()))?
            .to_string();
        let default_port = match uri.scheme_str() {
            Some("wss") => 443,
            _ => 80,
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

        let mut request = config
            .endpoint
            .clone()
            .into_client_request()
            .map_err(|err| LlmError::WsConnect(format!("invalid websocket handshake: {err}")))?;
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
                    tracing::warn!(header_name = name.as_str(), "dropping invalid websocket header");
                }
            }
        }

        let connect = client_async_tls_with_config(request, stream, None, None);
        let (socket, response) = match config.connect_timeout {
            Some(timeout) => match tokio::time::timeout(timeout, connect).await {
                Ok(result) => result,
                Err(_) => {
                    return Err(LlmError::WsConnect(format!(
                        "websocket upgrade to {host} timed out after {}ms",
                        timeout.as_millis()
                    )))
                }
            },
            None => connect.await,
        }
        .map_err(|err| {
            // Handshake failures carry the HTTP status when the server
            // answered at all; the body is not read, so nothing sensitive
            // leaks into the message.
            LlmError::WsConnect(format!("websocket upgrade failed: {err}"))
        })?;

        tracing::debug!(
            endpoint = config.endpoint.as_str(),
            status = response.status().as_u16(),
            "websocket connected"
        );

        let lanes = Arc::new(Mutex::new(LaneTable::new(config.limit)));
        let (writer, writer_rx) = mpsc::unbounded_channel();
        let connection = Arc::new(Self {
            endpoint: config.endpoint.clone(),
            http_endpoint: config.http_endpoint.clone(),
            headers: config.headers.clone(),
            writer,
            lanes: Arc::clone(&lanes),
            closed: AtomicBool::new(false),
            close_reason: Mutex::new(None),
            created: Instant::now(),
            rotate_after: config.rotate_after,
            cancel_remote: config.cancel_remote,
            http: reqwest::Client::builder()
                .timeout(config.http_timeout)
                .build()
                .map_err(|err| LlmError::WsConnect(format!("cannot build HTTP client: {err}")))?,
        });

        let (sink, source) = socket.split();
        Self::spawn_writer(Arc::clone(&connection), sink, writer_rx);
        Self::spawn_reader(Arc::clone(&connection), codec, lanes, source);

        Ok(connection)
    }

    fn spawn_writer(
        connection: Arc<Self>,
        mut sink: futures::stream::SplitSink<
            WebSocketStream<MaybeTlsStream<TcpStream>>,
            Message,
        >,
        mut rx: mpsc::UnboundedReceiver<WriterMsg>,
    ) {
        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                let frame = match msg {
                    WriterMsg::Text(text) => Message::Text(text.into()),
                    WriterMsg::Pong(payload) => Message::Pong(payload.into()),
                    WriterMsg::Close => {
                        let _ = sink.send(Message::Close(None)).await;
                        let _ = sink.close().await;
                        break;
                    }
                };
                if let Err(err) = sink.send(frame).await {
                    tracing::warn!(endpoint = connection.endpoint.as_str(), error = %err, "websocket write failed");
                    connection.shutdown(LlmError::WsClosed {
                        code: None,
                        reason: format!("write failed: {err}"),
                    });
                    break;
                }
            }
        });
    }

    fn spawn_reader(
        connection: Arc<Self>,
        codec: Arc<dyn LlmCodec>,
        lanes: Arc<Mutex<LaneTable>>,
        mut source: futures::stream::SplitStream<WebSocketStream<MaybeTlsStream<TcpStream>>>,
    ) {
        tokio::spawn(async move {
            let reason = loop {
                match source.next().await {
                    Some(Ok(Message::Text(text))) => {
                        Self::route(&connection, &codec, &lanes, text.as_str());
                    }
                    Some(Ok(Message::Binary(bytes))) => match std::str::from_utf8(&bytes) {
                        Ok(text) => Self::route(&connection, &codec, &lanes, text),
                        Err(_) => {
                            break LlmError::WsClosed {
                                code: Some(1007),
                                reason: "binary frame is not UTF-8".to_string(),
                            }
                        }
                    },
                    Some(Ok(Message::Ping(payload))) => {
                        // Answer explicitly: the writer may otherwise stay
                        // idle long enough for the server to drop us.
                        let _ = connection.writer.send(WriterMsg::Pong(payload.to_vec()));
                    }
                    Some(Ok(Message::Close(frame))) => {
                        break LlmError::WsClosed {
                            code: frame.as_ref().map(|f| u16::from(f.code)),
                            reason: frame
                                .as_ref()
                                .map(|f| f.reason.to_string())
                                .unwrap_or_else(|| "closed by server".to_string()),
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(err)) => {
                        break LlmError::WsClosed {
                            code: close_code_of(&err),
                            reason: err.to_string(),
                        }
                    }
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
                "websocket reader finished"
            );
            connection.shutdown(reason);
        });
    }

    /// Parse one text frame and hand it to its lane.
    fn route(
        connection: &Arc<Self>,
        codec: &Arc<dyn LlmCodec>,
        lanes: &Arc<Mutex<LaneTable>>,
        text: &str,
    ) {
        let frame = match codec.parse_ws_frame(text) {
            Ok(Some(frame)) => frame,
            // No WS support in this codec (or an empty frame): nothing a lane
            // could use.
            Ok(None) => return,
            Err(err) => {
                // A frame the codec cannot parse means the wire and the parser
                // disagree; keeping the socket would corrupt every lane.
                connection.shutdown(LlmError::WsClosed {
                    code: Some(1002),
                    reason: format!("unparseable frame: {err}"),
                });
                return;
            }
        };

        let stream_id = frame.stream_id.clone();
        let delivered = lanes
            .lock()
            .map(|mut table| table.dispatch(stream_id.as_deref(), Ok(frame)))
            .unwrap_or(false);
        if !delivered {
            tracing::debug!(
                stream_id = stream_id.as_deref().unwrap_or("(default)"),
                "dropping websocket frame with no active lane"
            );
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

    /// True while the socket can still carry a turn and has not aged out.
    pub fn is_usable(&self) -> bool {
        !self.closed.load(Ordering::Relaxed) && self.created.elapsed() < self.rotate_after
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
        if self.closed.load(Ordering::Relaxed) {
            let reason = self
                .close_reason
                .lock()
                .ok()
                .and_then(|reason| reason.clone())
                .unwrap_or_else(|| "connection closed".to_string());
            return Err(LlmError::WsClosed {
                code: None,
                reason,
            });
        }

        let table = Arc::clone(&self.lanes);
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
    /// knows which lane was actually granted.
    pub fn send_create(
        &self,
        stream_id: Option<&str>,
        mut body: serde_json::Value,
    ) -> LlmResult<()> {
        if self.closed.load(Ordering::Relaxed) {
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
        self.writer.send(WriterMsg::Text(text)).map_err(|_| {
            LlmError::WsClosed {
                code: None,
                reason: "writer task is gone".to_string(),
            }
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
        let _ = self.writer.send(WriterMsg::Close);
        self.shutdown(LlmError::WsClosed {
            code: Some(1000),
            reason: "closed locally".to_string(),
        });
    }

    /// Named-lane usage, for metrics: `(in_flight, idle)`.
    pub fn lane_usage(&self) -> (usize, usize) {
        match self.lanes.lock() {
            Ok(table) => (table.in_flight(), table.idle()),
            Err(poisoned) => {
                let table = poisoned.into_inner();
                (table.in_flight(), table.idle())
            }
        }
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
    fn config_debug_hides_credentials() {
        let config = WsConnectConfig {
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
        };
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("sk-secret"), "{rendered}");
        assert!(rendered.contains("header_count"));
    }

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
}
