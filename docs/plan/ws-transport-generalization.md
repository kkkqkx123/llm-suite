# WebSocket 传输泛化设计方案（R1）

## 1. 背景与目标

`openai-responses-ws.md` 把 Responses 的 socket 路径做完了，落地代码集中在
`crates/llm-suite-client/src/ws/`（2154 行）+ `crates/llm-suite-codec/src/codecs/openai_response/ws.rs`
+ `crates/llm-suite-gateway/src/gateway/ws.rs`。这套实现质量足够好，但它对"WS 上的应用协议长什么样"
做了四个硬编码假设：事件类型叫 `response.create`、分道键叫 `stream_id`、帧一定是 UTF-8 文本、
连接 56 分钟就该换一条。

下一批任务（实时语音）每一条都会撞上这四个假设。**如果直接在 `client/src/ws` 上加分支，
半年后这里会长成第二个 `codecs.rs`**：一个 trait 里塞十家协议。本文的主张是：把"WS 连接"与
"WS 上的应用协议"拆开，前者抽成协议无关的 socket 层，后者继续留在各自的领域层里。

目标：

- 抽出一个只认识"帧"的 socket 层（建连、代理、TLS、单读单写、ping/pong、背压、关闭、老化），
  与协议语义完全无关。
- Responses 路径改为该层的一个消费者，**公共 API 与现有 15 个集成测试一行不改**。
- 为实时语音准备好三件它独有、而当前实现没有的东西：二进制帧、`response.create` 之外的事件、
  不做分道/不做轮换的长会话。
- 顺手补掉 `openai-responses-ws.md` §8 里两个真实会咬人的缺口：本地自签 TLS、以及
  "重复计费不可见"。

非目标：

- 不改 `LlmCodec` 的必选面，不新增 `LlmFormat`。
- 不做自动重连（策略仍留在调用方：仅首 token 前、需显式配置）。
- 不做 WebRTC、不做跨进程共享连接。

## 2. 现状：一条 WS 回合的完整路径

| # | 环节 | 位置 | 职责 |
|---|---|---|---|
| 1 | 传输决策 | `gateway/ws.rs::attach_ws` | `profile.ws.enabled` 为真才装配 connector；建连失败在此处就报错 |
| 2 | 端点推导 | `codec/openai_response/ws.rs::ws_endpoint`（`codecs.rs:104` 是默认实现） | `http→ws`、path 补 `/responses` |
| 3 | 握手头 | `gateway/ws.rs::handshake_headers` | 复用一次 `build_request` 的头，剔除 `content-type` 与 Upgrade 保留头 |
| 4 | 建连 | `ws/connection.rs:112` `WsConnection::connect` | TCP（含代理）→ `client_async_tls_with_config` → 起读写任务 |
| 5 | 分道 | `ws/lane.rs:121` `LaneTable::acquire` | 按 `stream_id` 领道；忙则 `WsLaneBusy`，超限则 `WsLaneLimitReached`，**不排队** |
| 6 | 发送 | `ws/connection.rs:419` `send_create` | 打上 `type: "response.create"` 与 `stream_id` 后交 writer |
| 7 | 读循环 | `ws/connection.rs:258` `spawn_reader` | 单 reader；`codec.parse_ws_frame` 解析 → 按 `stream_id` 投递 |
| 8 | 解析 | `codec/openai_response/ws.rs:26` `WsFrame` | `events` / `terminal` / `snapshot` / `response_id` / `stream_id` / `error` |
| 9 | 流适配 | `ws/stream.rs:60` `WsMessageStream` | 对照 `SseMessageStream`，复用 `MessageAccumulator` 与终端对账 |
| 10 | 资源回收 | `ws/lane.rs:369` `LaneGuard::drop` + `connection.rs:355` `shutdown` | 释放 in-flight；连接死亡时 `fail_all` 唤醒所有挂起 lane |
| 11 | 池化 | `ws/pool.rs:57` `get_or_connect` | 按 key 复用；`is_usable()`（`connection.rs:373`）超龄则轮换 |

## 3. 复用边界

把上面 11 个环节按"与协议是否相关"切一遍：

| 环节 | 判定 | 说明 |
|---|---|---|
| 4 建连（含 `ws/proxy.rs` 443 行的 CONNECT / SOCKS 逻辑） | **完全复用** | 这是整个 WS 支持里最贵、最容易写错的部分（代理凭证不泄露的既有规则也在里面）。实时语音同样需要它 |
| 3 握手头装配 | 复用但要换来源 | 现在从一个 codec 造出来的 `reqwest::Request` 里抠头。realtime 没有 codec，需要能直接给一组头 |
| 7 单读单写 + 显式 pong（`connection.rs:279`） | 复用 | 空闲连接被服务端 ping 打死是所有长连接的共同问题 |
| 10 关闭与错误扇出 | 复用（形态要改） | 现在是 reader 直接 `shutdown()` → `fail_all`。分层后 reader 只把 `Closed` 交给上层，扇出由上层的 hub 做 |
| 11 池化 | 复用，但**老化策略要可关** | realtime 会话不能在中途被轮换 |
| 5 分道 | **不复用** | `stream_id` 是 Responses 的并发模型；realtime 一连接一会话 |
| 6 发送 | **不可用** | `send_create` 硬写 `type: response.create`（`connection.rs:419`），realtime 首帧必须是 `session.update`/`setup` |
| 8 解析 | **不可用** | `WsFrame` 的字段全是 Responses 词汇；对非 Responses 协议 `parse_ws_frame` 返回 `Ok(None)`，reader 会**静默丢弃**（`connection.rs:329`） |
| 9 流适配 | **不复用** | `MessageStream` 是单轮文本流，realtime 是双工会话 |

## 4. 七个阻塞点（逐条可验证）

| ID | 现象 | 位置 | 影响 |
|---|---|---|---|
| B1 | writer 只有 `Text`/`Pong`/`Close`，没有 `Binary` | `connection.rs:35` | Deepgram live 要求**二进制帧上行**（`/v1/listen` 收裸音频），当前实现无法发声 |
| B2 | reader 收到二进制帧先按 UTF-8 解，失败即以 1007 关闭整条连接 | `connection.rs:270-278` | 一旦某家服务端用二进制回帧，连接直接被打死；且错误归因错（像是"对端非法"） |
| B3 | 解析入口绑定 codec，`Ok(None)` 直接 return | `connection.rs:325-329` | 非 Responses 协议接进来后**所有帧被静默丢弃**，表现为"连上了但没反应"，最难查的一类故障 |
| B4 | 首帧由传输层写成 `response.create` | `connection.rs:419` | 任何非 Responses 协议的第一帧都是错的 |
| B5 | 分道表以 `stream_id` 为键，一个 lane 一轮，忙则报错 | `lane.rs:121`、`lane.rs:138` | realtime 没有 `stream_id`，也不该"一轮一个 lane"；强行套用会得到一个永远占用的 lane |
| B6 | 老化固定 `rotate_after`（默认 3360s，上限 3600s） | `connection.rs:373`、`types/llm/transport.rs` | 语音会话进行到 56 分钟被本地主动切断，比服务端上限更早，且没有恢复手段 |
| B7 | 写侧 `unbounded_channel`，读侧 lane 满即失败 | `connection.rs:202`、`lane.rs:213` `dispatch` 内的 `try_send` | 音频帧按 ~20–60ms 节奏上行/下行；unbounded 会在消费慢时吃满内存，而"满即失败整轮"对音频是错的（一次抖动不该打断会话） |

## 5. 设计

### 5.1 为什么新增 crate 而不是塞进 `llm-suite-client`

| 方案 | 依赖后果 | 结论 |
|---|---|---|
| A. 新增 `llm-suite-socket`（只依赖 `common`/`proxy`/`tokio-tungstenite`） | 能力 crate 想用 socket 时只拉这一层 | **采用** |
| B. 复用 `llm-suite-client::ws` | `client` 依赖 `codec`/`token`/`message`/`tool-call`；`transcription`/`speech` 为了一个 socket 会把整套 chat 栈编译进来，且 `ws` feature 会被 feature 合并放大 | 否 |
| C. 每个能力 crate 自己抄一份 socket | 443 行代理逻辑抄三份，凭证规则必然漂移 | 否 |

方案 A 的 DAG 位置：

```
common / proxy          (叶子)
      ↓
llm-suite-socket        新增：WS 连接（协议无关）
      ↓
llm-suite-client        ws feature 改为「socket + lane hub + Responses 流适配」
      ↓                 
llm-suite-realtime      实时语音（见 realtime-voice.md）
```

`llm-suite-socket` 的依赖集合刻意不含 `llm-suite-types`：它不认识 `LlmError`，也不认识
`AudioFormat`。错误用自己的 `SocketError`，由各上层映射（映射表见 §5.7）。这样它才能被
`llm-suite-transcription` 这类不以 `LlmError` 为错误类型的能力 crate 直接使用。

### 5.2 类型

```rust
/// 一帧出站数据。只有帧，没有语义。
pub enum Outbound {
    Text(String),
    Binary(Bytes),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close(Option<(u16, String)>),
}

/// 一帧入站数据，含关闭通知。
pub enum Inbound {
    Text(String),
    Binary(Bytes),
    Ping(Vec<u8>),     // 已由 socket 自动回 pong，仍向上报告以便观测
    Pong(Vec<u8>),
    Closed(CloseInfo), // { code: Option<u16>, reason: String, local: bool }
}

/// 本 crate 的错误面。上层自行映射（§5.7）。
pub enum SocketError {
    Connect(String),                      // DNS / TCP / TLS / 101 升级失败
    Proxy(String),                        // 代理握手失败（消息不含 userinfo）
    Closed(CloseInfo),
    Backpressure { queue: &'static str }, // 出站/入站队列满
    FrameTooLarge { size: usize, max: usize },
    Io(String),
    Timeout { phase: &'static str, ms: u64 },
}
```

配置：

```rust
pub struct SocketConfig {
    pub url: String,
    /// 握手头。调用方给什么发什么，socket 只剔除 RFC 6455 保留头
    /// （`connection.rs:144-173` 的既有实现原样搬过来）。
    pub headers: Vec<(String, String)>,
    pub proxy: Option<String>,
    pub no_proxy: Vec<String>,
    pub connect_timeout: Option<Duration>,
    /// WS 侧此前无法表达的 TLS 策略：本地自签端点需要它。
    pub tls: TlsPolicy,               // Verify | AcceptInvalid
    /// 单帧上限，防对端一条超长帧把进程打爆（tungstenite 默认 64 MiB 偏大）。
    pub max_frame_bytes: Option<usize>,
    pub outbound_capacity: usize,     // 默认 64
    pub inbound_capacity: usize,      // Responses 512（现状），realtime 32
    pub overflow: OverflowPolicy,     // FailTurn（现状） | DropOldest
    pub aging: AgingPolicy,           // RotateAfter(Duration) | Never
}
```

`AgingPolicy` 与 `OverflowPolicy` 是本文相对现状唯一的"行为开关"，两者的默认值都等于现状，
所以 Responses 路径的行为零变化。

### 5.3 对外 API

```rust
impl Socket {
    pub async fn connect(cfg: &SocketConfig) -> Result<Self, SocketError>;

    /// 发送一帧并等待入队（控制/终止事件用，必须送达）。
    pub async fn send(&self, frame: Outbound) -> Result<(), SocketError>;
    /// 非阻塞发送（音频帧用，宁可丢也不阻塞采集线程）。
    pub fn try_send(&self, frame: Outbound) -> Result<(), SocketError>;

    /// 取下一帧；读到 `Closed` 后不再返回内容。
    pub async fn recv(&mut self) -> Option<Result<Inbound, SocketError>>;

    pub fn age(&self) -> Duration;
    pub fn is_open(&self) -> bool;
    pub fn close(&self);
}
```

单一消费者约束：`recv(&mut self)` 要求 `Socket` 独占，从而把"一连接一个读循环"表达在类型上。
Responses 侧由一个 hub 任务独占 `Socket`，按 `stream_id` 转投到各 lane 的 `mpsc`；
realtime 侧由会话对象独占，直接消费。

### 5.4 与现有 Responses 路径的对接（机械改动，最关键）

现在的耦合点有三处，必须一起切：

| 现状 | 改法 |
|---|---|
| `spawn_reader` 里直接 `codec.parse_ws_frame` + `lanes.lock().dispatch` | reader 只把 `Inbound` 推进**入站**队列；`WsConnection` 起一个 hub 任务独占 `Socket`，在 hub 里做 parse + dispatch |
| `shutdown()` 里 `table.fail_all(&error)` | hub 读到 `Closed`/`Err` 后，把错误转成 `LlmError` 再 `fail_all`，然后 `closed = true`；`is_usable()` 读这个标志 |
| `WsConnectConfig { endpoint, http_endpoint, headers, cancel_remote, … }` | 拆成两层：`endpoint`/`headers`/`proxy`/`no_proxy`/`connect_timeout` 归 `SocketConfig`；`http_endpoint`/`cancel_remote`/`http_timeout` 归 `ResponsesWsOptions`（留在 `client`，`warmup`/`compact`/`cancel_remote` 继续用它） |

`WsConnection` 保留的字段：`socket: Socket`、`hub: JoinHandle`、`lanes: Arc<Mutex<LaneTable>>`、
`options: ResponsesWsOptions`、`created: Instant`。公共方法签名（`acquire`/`send_create`/`warmup`/
`cancel_remote`/`compact`/`lane_usage`/`is_usable`）一个都不动，所以 `client.rs:378` 与
`gateway/ws.rs` 无需修改。

`send_create` 改为：

```rust
let text = serde_json::to_string(&body)?;   // body 已含 type / stream_id
self.socket.try_send(Outbound::Text(text))?;
```

> 这一步唯一需要斟酌的是"要不要把 `send_create` 改成 `async`"。两个调用点
> （`client.rs:378` 的 `ws_stream_inner` 与 `client.rs:421` 的 `warmup`）本身都在 async 上下文里，
> 改起来没有成本；但 `send_create` 是 `pub` 方法，改签名会波及 `client` 之外的潜在调用方，
> 而它现在的失败语义（"writer 不在了 ⇒ 立刻 `WsClosed`"）与 `lane.rs` 的"忙就报错、不排队"
> 是一致的。**选择保持同步、内部 `try_send`**：一轮只发一帧控制帧，出站队列 64 深，
> 不存在"该等却没等"的场景；真满了说明 writer 任务已经卡死，此时报错比挂起更有用。

### 5.5 背压与丢帧规则

| 方向 | 帧类型 | 策略 |
|---|---|---|
| 上行 | 控制/终止（`session.update`、`response.create`、`CloseStream`、`finalize`） | `send().await`，必须送达 |
| 上行 | 音频（`input_audio_buffer.append`、裸 binary） | `try_send`；满则 `Backpressure`，协议层**丢帧并计数**，不打断会话 |
| 下行 | 全部 | 队列满时按 `OverflowPolicy`：Responses 保持 `FailTurn`（即 `lane.rs:213` `dispatch` 的现状，丢帧会破坏快照）；realtime 用 `DropOldest` 只丢音频帧，控制帧永不丢 |

`DropOldest` 的落地方式：入站队列按 `VecDeque` + `Notify` 手写（约 60 行），只有 realtime 会选它。
不为了这个给 `tokio::mpsc` 加依赖或改语义。

### 5.6 生命周期：老化、保活、重连

| 事项 | Responses | realtime |
|---|---|---|
| 老化 | `RotateAfter(3360s)`，不变 | `Never`，会话寿命由 host 与服务端决定；服务端 close 映射为 `Closed{code}` |
| 应用层保活 | 无（服务端 ping，socket 自动 pong） | 协议自有：Deepgram 需每 <10s 发 `{"type":"KeepAlive"}` 文本帧，ElevenLabs/OpenAI 不需要。**放在协议层**，socket 不感知 |
| 断链 | 仅首 token 前重试（`client.rs:244` 的 `is_pre_send_failure`），不变 | 不重连：会话状态在服务端，重连等于换会话。返回 `Closed` 由 host 重建 |
| 关闭 | `close()` 走 `WriterMsg::Close` | 同左 |

### 5.7 错误映射

| `SocketError` | `LlmError`（client/gateway） | `ProviderError`（能力 crate） |
|---|---|---|
| `Connect` | `WsConnect` （可重试） | `Network` |
| `Proxy` | `ProxyError` | `Network`（消息不含 userinfo） |
| `Closed` | `WsClosed { code, reason }`（按 close code 白名单判可重试） | `Network` + 附带 close code |
| `Backpressure` | `StreamError` | `Network`（重试由调用方决定） |
| `FrameTooLarge` | `StreamError` | `Decode` |
| `Timeout` | `Timeout(ms)` | `Timeout` |

`LlmError::is_retryable` / `metric_class`（`codec/src/error.rs:116`、`:145`）是穷尽 match，
**本次不新增变体**，因此不需要动它们；`clone_error`（`lane.rs:265`）也同样不需要改。

### 5.8 顺带补掉的两个缺口

1. **本地自签 TLS**：`TlsPolicy::AcceptInvalid` 走
   `client_async_tls_with_config(.., Some(Connector::Plain/rustls with dangerous verifier))`。
   动机不只是"配置齐全"—— 实时语音的本地端点（whisper.cpp、Kokoro-FastAPI、llama.cpp server）
   普遍是自签证书，这条不补，R2 在本地开发环境就不可用。
   `llm-suite-client` 的 `ws` 侧要同步暴露 `LlmWsTransport::danger_accept_invalid_certs`
   （`types/llm/transport.rs`，与 `LlmHttpTransport` 同名字段对齐），并计入
   `ws_fingerprint`（`client_cache.rs`），否则同一 profile 换了 TLS 策略会复用旧连接。
2. **重复计费可见性**（`openai-responses-ws.md` §8.6）：warmup、整段重发、服务端取消未生效
   三种情况都会产生用户看不见的 token 消耗。在 `LlmResponse.metadata` 回填
   `ws.warmup = true` / `ws.replayed = true` / `ws.cancel_local_only = true`。
   这三个标记的产生点是 `client.rs:421`（warmup）与 `ws/stream.rs`（detach），都是现成位置。

### 5.9 实施顺序

| 阶段 | 内容 | 验收 |
|---|---|---|
| S0 | 新建 crate（`Cargo.toml`/`lib.rs`/`error.rs`）+ 搬 `ws/proxy.rs`；workspace members 与 `scripts/publish.sh` 的 `CRATES` 加在 `llm-suite-proxy` 之后 | 空壳编译通过；`proxy` 的既有单测搬过去全绿 |
| S1 | 搬建连/读写任务/关闭 → `Socket`（只支持 Text）；client 侧改成 hub 消费者 | **`client/tests/ws_integration.rs` 10 例 + `gateway/tests/ws_integration.rs` 5 例零改动通过** |
| S2 | `Binary` 双向、`OverflowPolicy`、`AgingPolicy`、`TlsPolicy::AcceptInvalid`、`max_frame_bytes` | 新增单测：二进制回环、DropOldest 只丢媒体帧、自签 TLS 端点可连 |
| S3 | `LlmWsTransport.danger_accept_invalid_certs` + 指纹 + `ws.*` metadata 标记 | 配置与观测两处契约测试 |
| S4（可选） | https 代理（TLS-to-proxy）、socks4；仍不支持的组合显式报 `ProxyError` | 与现状一致：不支持就报错，不静默降级 |

S1 是唯一有回归风险的阶段。降低风险的办法是**先加后删**：新 hub 与旧 reader 并存一个提交，
由 feature 或常量为开关，跑通 15 例后再删旧代码。

## 6. 测试策略

- 单元：保留头剔除、`max_frame_bytes` 边界、`DropOldest` 的顺序性（先丢最旧、控制帧不丢）、
  老化判定（注入时钟）、`SocketError` → 两种错误类型的映射全表单测。
- 回环（feature `mock`，本地 `tokio-tungstenite` server）：
  1. 文本回环；2. **二进制上行**（Deepgram 形态）；3. 二进制下行且非 UTF-8；
  4. 对端 close code 1001/1011/1015 的可重试判定；5. 客户端取消后出站队列不残留；
  6. 满队列触发 `Backpressure` 而不是 panic。
- 回归：前述 15 例集成测试不改；`ws_parity.rs`（SSE/WS 事件序列一致）不改。
- 不做真实网络测试（沿用各能力文档的约定）。

## 7. 风险

| 风险 | 说明与对策 |
|---|---|
| S1 搬运引入行为漂移 | 这是唯一的真风险。对策：15 例集成测试作为硬门槛 + 一并保留 `lane_usage`/`is_usable` 的既有语义 + 先加后删 |
| 新 crate 增加发布负担 | `scripts/publish.sh` 的 `CRATES` 顺序必须把 `llm-suite-socket` 放在 `llm-suite-proxy` 之后、`llm-suite-client` 之前；漏了会在发布时才发现 |
| DAG 被悄悄破坏 | `llm-suite-socket` 不得依赖 `llm-suite-types`/`llm-suite-codec`；一旦有人图省事引 `LlmError`，能力 crate 就会被拖进整套 chat 栈。可在 CI 加一条 `cargo tree -p llm-suite-socket` 断言 |
| 二进制语义分歧 | 有的服务端把 JSON 塞进 binary 帧。设计上"binary 就是字节，解析交给协议层"，所以两种都能处理；不要在上行侧做 Text→Binary 自动重试，那会掩盖协议层的 bug |
| `DropOldest` 的语义 | 只对媒体帧生效，且必须计数上报；否则"音频偶尔卡顿"会变成无法归因的线上问题 |

## 8. 结论

现有 2154 行 WS 代码里，约六成（建连、代理、读写分离、ping/pong、关闭扇出、池化）是协议无关的，
值得原样保留并下沉；四成（事件类型、分道、帧解析、老化）是 Responses 专属的，不该被下一个协议复用。
R1 就是把这六成抽成 `llm-suite-socket`，并为剩下四成留出三个开关（二进制、溢出策略、老化策略）。
做完之后，实时语音不需要再碰传输层一行代码 —— 这才是本次重构的验收口径。
