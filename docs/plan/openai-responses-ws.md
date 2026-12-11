# OpenAI Responses WebSocket 传输接入设计方案

## 1. 背景与目标

`llm-suite` 目前的 `OPENAI_RESPONSE` 格式只有 HTTP + SSE 一条路径：
`OpenaiResponseCodec::build_request` 产出一个 `reqwest::Request`
（`crates/llm-suite-codec/src/codecs.rs:30`），`llm-suite-client` 用
`execute_with_retry_observed` 包住单次调用（`crates/llm-suite-client/src/client.rs:394`
与 `:426`），SSE 帧经 `codec.parse_stream_chunk_events` 变成
`MessageStreamEvent`（`crates/llm-suite-client/src/stream/sse.rs:93`）。

Responses 的 WebSocket 模式（`wss://api.openai.com/v1/responses`）改变了三件事：

1. **连接是长生命周期的**，不是每轮一次握手。客户端在一条连接上反复发
   `response.create`，服务端在同一连接的内存缓存里保留最近响应状态，
   因此 `previous_response_id` 续链不需要落盘、也兼容 `store=false` / ZDR。
2. **并发由通道（`stream_id`）表达**，不再是"一个请求一个 HTTP 响应体"。
   同一 `stream_id` 先进先出不重叠，不同 `stream_id` 并发；一条连接最多
   16 个 in-flight 响应、32 个命名流，连接寿命 60 分钟。
3. **失败的粒度变成"请求级"**，一条通道报错不影响其它通道，但连接级别
   的重置（60 分钟、网络断链）会让所有通道的连接本地缓存整体消失。

本方案只描述设计与接入路径，不包含完整实现代码。

目标：

- 在不破坏 `LlmCodec` / `LlmClient` / `MessageStream` 三条既有契约、不破坏
  DAG（`README_zh.md` "严格 DAG、无循环依赖"）的前提下，为 `OPENAI_RESPONSE`
  增加 WS 传输。
- 对上层保持**语义等价**：`LlmGateway::generate_stream` 的返回值仍是
  `Box<dyn MessageStream>`，事件序列（`Start` → 增量 → `Usage` →
  `FinalMessage` → `End`）、工具调用拼装、usage 统计与 HTTP 路径一致。
- WS 不可用时可显式回退 HTTP，且回退是**配置决定的**，不是静默发生。

非目标（本阶段）：

- `response.steer`、`multi_agent`、`response.*.in_progress` 等富事件语义；
- WS 上的 `count_tokens`（WS 无 `responses/input_tokens` 语义，继续走 HTTP）；
- 为 Anthropic / Gemini 提供 WS（它们没有等价物）；
- 跨进程 / 跨主机共享连接；
- 自动上下文压缩策略（只提供 `compact` 的调用入口，策略留给宿主）。

## 2. 参考实现分析

参考仓库：`openai-python`，本地浅克隆 commit `cdf455a`。WebSocket 相关实现分四层，
职责边界很清晰，值得照着切：

| 层 | 文件 | 职责 |
|---|---|---|
| 资源入口 | `src/openai/resources/responses/responses.py:2074`（`connect`）、`:4548` / `:4870`（`_prepare_url`） | 把 `base_url` 的 scheme 由 `http→ws`、`https→wss`，path 追加 `/responses`；合并 `auth_headers / default_headers / extra_headers`；交给 `websockets` 建连 |
| 连接对象 | 同文件 `ResponsesConnection` / `AsyncResponsesConnection` | `send`（序列化客户端事件）、`recv` / `recv_bytes`、`parse_event`、`on/off/once` 事件注册、`dispatch_events` |
| 重连与发送队列 | `src/openai/_websocket_connection.py:291`（`_reconnect`）、`:393`（`_flush_send_queue`） | close code 判定、指数退避 + jitter、`on_reconnecting` 钩子、断链期间发送入队、恢复后补发 |
| 通道路由与会话 | `src/openai/lib/responses_websocket/_session.py:188`（`register`）、`:235`（`dispatch`）、`:325`（`prepare`） | 单 reader 读循环、按 `event.stream_id` 分发、lane 缓冲上限、`in_flight` 守卫、`reserve` 后再发送 |
| 累积器 | `src/openai/lib/responses_websocket/_accumulator.py` | 细粒度累积（文本/工具参数/reasoning/code/shell）+ 终端快照 |

可直接采纳的结论：

1. **`stream_id` 只是"管道"，`previous_response_id` 才是"血缘"**。二者解耦
   之后才有多通道并行与"分叉到新流"（`_session.py:86` 的 `_command` 强制
   命令里的 `stream_id` 必须与所属 lane 一致，不一致直接抛错）。
2. **WS 不保证发送全部 SSE 的 setup 事件**，所以参考实现只把
   `response.created` / `response.output_item.done` /
   `response.completed|failed|incomplete` 喂给官方累积状态机，其余增量只透传
   （`_session.py:120-141`）。这条注意点对我们是硬约束，见 §5.4。
3. **同一 lane 上一次响应未消费完，不允许再发 `create`**（`_session.py:325`）。
   这是"每轮一个 stream"能成立的前提。
4. **重连不恢复服务端状态、也不重放 lane 发送**（`_session.py:423-424` 的
   docstring 明说）。恢复只能靠 `previous_response_id` 续链，或整段 input 重发。
5. **WS 客户端事件只有 `response.create` 与 `response.steer`，没有
   `response.cancel`**（`src/openai/types/responses/responses_client_event.py`）。
   服务端取消只能走 `POST /responses/{id}/cancel`。这一点直接决定取消语义。
6. **`/responses/compact` 返回的是"压缩后的输入窗口"，不是 response id**
   （`responses.py` `compact()` 的 cast 目标是 `CompactedResponse`）。压缩后必须
   用该窗口当 `input`、省略 `previous_response_id` 起新链。

服务端硬限制与错误码（与本文档所依据的官方说明一致，参考实现里以
`ResponsesWebSocketLimits` 与 `max_lanes` 做应用侧兜底）：
单连接 16 in-flight、32 个命名 `stream_id`、连接 60 分钟；
`previous_response_not_found` / `invalid_stream_id` /
`websocket_stream_limit_reached` / `websocket_connection_limit_reached`。

## 3. 当前项目现状与差距

| # | 现状（带位置） | 对 WS 的影响 |
|---|---|---|
| 1 | `LlmCodec::build_request` 直接产出 `reqwest::Request`（`codecs.rs:30`） | WS 只需要 **body**，不需要 Request。好在 `openai_response/request.rs:28` 的 `build_body` 已经与 HTTP 层分离（注释明确写着"separated from the HTTP layer for testability"），这是现成钩子 |
| 2 | `parse_stream_chunk_events(&str)`（`codecs.rs:44`）本身与传输无关 | **最大复用点**：WS 每帧就是一段 JSON 文本，可直接喂进去，无需第二套解析器 |
| 3 | `LlmClient` 只有 `generate / generate_stream / count_tokens`（`client.rs:15-31`），无连接概念 | WS 的连接生命周期（60 分钟、16 in-flight、32 lane）必须落在 client 层之下，不能塞进 `LlmClient` 的三方法里 |
| 4 | `MessageStream` 是单轮 `next()`（`client/src/stream.rs:18`） | 与"一个 lane 一轮一个 stream"天然对齐；但 `MessageAccumulator` 的 `final_emitted` 是一次性闸门（`accumulator.rs:190`），**不能跨轮复用实例** |
| 5 | `SseMessageStream`（`stream/sse.rs:17`）结构为 `codec + cancel + pending_end + pending_raw + accumulator` | WS 版可 1:1 对照实现，差异只在"事件来源"由 `EventStream` 换成 lane 的 `mpsc::Receiver` |
| 6 | `LlmRequest` 无 `previous_response_id / stream_id / store / generate`（`request.rs:35-98`）；`LlmProfile.transport` 只有 HTTP 旋钮（`transport.rs:57`，`profile.rs:173`） | 需要新增字段；**代价可量化**：`LlmRequest {` 字面量 40 处、`LlmProfile {` 字面量 58 处，全部要补 `field: None` |
| 7 | 所有传输由 reqwest 装配（`llm-suite-proxy/src/lib.rs:181` `build_http_client_with_options`），代理/TLS 旋钮是 reqwest 专属 | WS 的代理、TLS、connect timeout 无法复用；且 `Cargo.lock` 里没有任何 ws 库，需新增依赖 |
| 8 | 重试以"一次调用"为单元（`client.rs:394` / `:426`），带指数退避与 `RetryAttemptDescriptor` 观测 | WS 需要两种性质完全不同的重试：连接级重连（可重试），`previous_response_not_found` 后重建整链（不可在同一计数器里放大） |
| 9 | `LlmError` 变体是封闭集合，`is_retryable`（`error.rs:73`）与 `metric_class`（`error.rs:98`）都是穷尽 `match` | 新增变体必须同步两个分类函数与 `error.rs` 的变体遍历测试（`error.rs:215` 附近），否则编译失败或指标缺口 |
| 10 | 网关缓存键是 `profile_id::model::proxy::no_proxy::auth::transport`（`client_cache.rs:33`），值是 `reqwest::Client + codec`（`:137`） | WS 需要的是**连接池 + lane 分配 + 连接老化**，与现有 client 缓存粒度不同，不能塞进同一个 `DashMap` |
| 11 | `ToolCallState::assemble` 对 `name == None` 的调用直接 `continue`（`stream/tool_call.rs:69-71`） | 若 WS 只发 `function_call_arguments.*` 而漏掉 `output_item.added/done`，工具调用会**静默丢失**。必须做终端对账，见 §5.4 |
| 12 | `openai_response/stream.rs:230` 的 `error` 分支只取 `message`，丢掉了 `code` / `status` / `stream_id` | 无法判定 `previous_response_not_found` 与 `websocket_stream_limit_reached`，需在 WS 解析路径补齐 |

## 4. 总体架构与关键决策

```
        LlmGateway
           │  generate_stream(request)
           ├── profile.ws.enabled? ──否──▶ 现有 HTTP path（不动）
           │是
           ▼
   ws::WsPool (gateway 层，DashMap<key, Arc<WsConnection>>)
           │  取连接 → 领 lane（in-flight 守卫）
           ▼
   ws::WsConnection (client 层)
     ├─ 单 reader 任务: frame → 按 stream_id 分发到 lane 的 mpsc
     ├─ writer: send(serde_json::Value)（序列化 + 排队）
     └─ 连接老化（≤64min）、断链重连（仅首 token 前）
           ▼
   ws::WsLane ──▶ WsMessageStream（impl MessageStream）
                        │ 复用 codec.parse_stream_chunk_events(&frame)
                        │ 复用 MessageAccumulator（每轮新建）
                        ▼
                  MessageStreamEvent … FinalMessage → End
```

关键决策（含被否方案）：

| 决策 | 结论 | 理由 |
|---|---|---|
| D1 用不用新增 `LlmFormat::OpenaiResponseWs` | **不用**。新增 `LlmWsTransport`，`format` 仍是 `OPENAI_RESPONSE` | format 决定 codec（`registry.rs:22` 的 `BUILTIN_FORMATS`、`codecs.rs:84` 的 `create_codec`）。WS 与 HTTP 共用同一 codec 与同一 body 构造，新增 format 会污染注册表、`is_builtin` 判断与宿主 profile 数据，收益为零 |
| D2 body 从哪来 | 给 codec 加可选扩展方法 `build_ws_body(&LlmRequest, &LlmProfile) -> LlmResult<Value>`，默认返回 `ConfigError` | 遵循 `codecs.rs:26-28` 的"新能力走 optional-extension band，默认实现，不准拓宽必选面" |
| D3 事件解析 | 复用 `parse_stream_chunk_events`，另加一层薄封装处理 WS 专有的 `error` 载荷 | 避免第二套解析器；封装层只做错误分类与 `stream_id` 提取 |
| D4 取消 | `cancel` 触发 → 立即 `lane.detach()`；可选再发一次 HTTP `POST /responses/{id}/cancel` | WS 无 `response.cancel` 客户端事件（§2.5）。必须显式告知调用方"服务端可能仍在生成并计费" |
| D5 连接复用 | 进程内池化，key = `base_url + auth digest + transport fingerprint`，按 `ceil(并发/16)` 控制连接数 | 单连接 16 in-flight 是硬上限；池化才能吃到"省握手 + 命中连接本地缓存"的收益 |
| D6 断链重试 | 只对**首个增量事件之前**的断链重试（同一 policy），之后断链直接 `StreamError` | 已产出的增量无法重放（重连不恢复服务端状态），静默重放会导致重复计费与重复工具调用 |
| D7 `previous_response_not_found` | 分类为**不可重试**；由上层显式选择"降级重发全量 input" | 自动降级会放大成本。给一个 `ChainRecovery` 开关，默认关 |
| D8 编译成本 | `llm-suite-client` 增 `ws` feature（默关） | 与"按需编译"原则一致（README `按需编译`） |
| D9 warmup / `generate:false` | 提供 `warmup()` API，不进 `generate_stream` 主路径 | 预热是宿主策略，不是请求语义 |

## 5. 详细设计

### 5.1 类型与配置改动

新增结构放在 `llm-suite-types/src/llm/transport.rs`，沿用同文件既有的
`is_empty` / `merge_over` 约定（`transport.rs:69-84`）：

```rust
/// WebSocket transport knobs. Absent keeps the HTTP path untouched.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmWsTransport {
    pub enabled: Option<bool>,
    /// TCP/TLS connect timeout; absent keeps the connector default.
    pub connect_timeout_secs: Option<u64>,
    /// Proactive rotation before the server's 60-minute cap (default 3360s).
    pub rotate_after_secs: Option<u64>,
    /// Named lanes per connection; server cap is 32, default 16.
    pub max_lanes: Option<u16>,
    /// Default lane for requests that do not pin one.
    pub stream_id: Option<String>,
    /// Fall back to HTTP when the socket cannot be established.
    pub fallback_to_http: Option<bool>,
}
```

请求侧只加**一个**字段，把 WS 会话语义收进一个子结构，减少字面量扩散：

```rust
pub struct LlmRequest {
    // …既有字段不动…
    /// WS conversation linkage; ignored by every HTTP path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation: Option<WsConversation>,
}

pub struct WsConversation {
    pub previous_response_id: Option<String>,
    pub stream_id: Option<String>,
    /// Responses WS defaults to `store=false`; explicit opt-in to persist.
    pub store: Option<bool>,
    /// `generate: false` warm-up: prepares state, emits no output.
    pub generate: Option<bool>,
}
```

改动波及面（必须一次改完才可编译）：
`LlmProfile` 加 `ws: Option<LlmWsTransport>`（58 处字面量）、`LlmRequest`
加 `conversation: Option<WsConversation>`（40 处字面量）、
`ProviderDefinition` 加同名默认值（`provider_definition.rs:64` 附近，与
`transport` 同构），并在 `llm-suite-config/src/merge.rs` 里补一条
"profile 默认 → 请求覆盖"的合并（该文件已是唯一 merge 点，`:18`）。

> 建议先做一次机械提交：只加字段 + 补 `None`，不引入任何行为，保证
> `cargo build --workspace && cargo clippy --workspace --all-targets` 绿。

### 5.2 codec 侧改动

1. `OpenaiResponseCodec` 增 `build_ws_body`：复用
   `request::split_system_and_history` 与 `messages::convert_messages`
   的结果，但**强制剔除** `stream`，显式写入 `stream_id` / `previous_response_id`
   / `store` / `generate`。
   反向约束同样重要：`build_body`（HTTP）**绝不能**出现 `stream_id`
   （HTTP `/responses` 会以未知字段拒绝）。
   建议在 `request.rs` 里把 body 构造拆成
   `build_common_body(...) -> Value` + `apply_http_flags` / `apply_ws_flags`，
   两个入口共用前半段，避免两份 body 逻辑漂移。
2. `parse_ws_frame`：薄封装，把 `error` 帧的
   `{status, code, message, stream_id, param}` 映射成
   `LlmError::ProviderError { status, message, .. }`，并额外携带
   一个 WS 子分类（见 §5.5）。现路径 `openai_response/stream.rs:230` 只取
   `message`，必须在这里补上，否则 `previous_response_not_found` 无法区分。
3. `LlmCodec` 新增两个带默认实现的方法（不开必选面）：

```rust
fn build_ws_body(&self, _r: &LlmRequest, _p: &LlmProfile) -> LlmResult<serde_json::Value> {
    Err(LlmError::ConfigError("format does not support a WebSocket transport".into()))
}
fn ws_endpoint(&self, _p: &LlmProfile) -> LlmResult<String> { /* 默认按 base_url 推导 */ }
```

`ws_endpoint` 的推导规则照参考实现（`responses.py:4548`）：取
`base_url`（缺省 `https://api.openai.com/v1`），`http→ws` / `https→wss`，
path 末尾拼 `/responses`，保留原 query。**`stream_id` 只进 body，不进 URL。**

### 5.3 client 侧：连接、lane、发送

新增 `crates/llm-suite-client/src/ws/`（`ws` feature 门控），模块划分：

```
ws/mod.rs        # 公开 API: WsClient / WsPool / WsSessionConfig
ws/connection.rs # 建连、单 reader、writer、老化、重连
ws/lane.rs       # lane 注册表、in-flight 守卫、mpsc 分发
ws/stream.rs     # WsMessageStream: impl MessageStream
ws/frame.rs      # 帧解析封装 + 错误分类
```

连接建立要点：

- 用 `tokio-tungstenite`（rustls 特性，与工作区 reqwest 的 `rustls` 保持一致）。
  `reqwest 0.13` 无 WS 能力，不能复用 `build_http_client_with_options`。
- Header 复用 codec 已算好的鉴权与身份头：把
  `build_post_json_request` 产出的 headers 取出来转成
  `http::Request` 的握手头，避免出现第二套 auth 逻辑。
- 代理：`tokio-tungstenite` 不自带代理。需要在 `llm-suite-proxy` 新增
  `build_ws_connector`，复用 `has_userinfo` / `build_proxy` 的**凭证不泄露**
  规则（`proxy/lib.rs:50-104`），对 `http/https` 代理手写 `CONNECT`；
  `socks*` 走 `tokio-socks` 建流后再 `client_async_tls_with_config`。
  这是本方案里工程量最大、也最容易被低估的一块。

lane 与 in-flight：

```rust
struct Lane { stream_id: Option<String>, tx: mpsc::Sender<Frame>, in_flight: AtomicBool }
// 领取：找一个 in_flight == false 的 lane，CAS 置位；全忙则新建（≤max_lanes）
// 若已达 max_lanes：返回 LlmError::ProviderError{ status: None, message: "ws lanes exhausted" }
```

参考实现把"同一 lane 不许并发"做成发送前的硬校验（`_session.py:325`）。
我们用 `AtomicBool` + CAS 达到同样效果，**失败要显式报错，不排队**——
排队会让调用方以为请求已发出，实际卡在本地。

读循环：**一条连接只有一个 reader 任务**，逐帧 `parse_ws_frame` 后按
`event.stream_id` 投递到对应 lane 的 `mpsc`；未注册的 `stream_id` 投到默认
lane（可见但不改状态，与 `_session.py:304-307` 一致）。reader 退出时给所有
lane 发一个终止信号，让挂起的 `WsMessageStream::next()` 返回明确的错误而不是
永久 pending。

### 5.4 流适配与"终端对账"（本方案的核心风险点）

`WsMessageStream` 对照 `SseMessageStream`（`sse.rs:17-135`）实现，字段：

```rust
pub struct WsMessageStream {
    rx: mpsc::Receiver<Frame>,
    accumulator: MessageAccumulator,   // 每轮新建
    cancel: Option<CancellationToken>,
    lane: Arc<LaneGuard>,              // Drop 时 detach + 释放 in_flight
    pending_end: bool,
    response_id: Option<String>,       // 供取消与续链
    first_delta_seen: bool,            // 断链重试的判据
}
```

`next()` 状态机与 SSE 版一致：`cancel → 取帧 → codec 解析 → accumulator.push`
→ 按 `Consumed / Forwarded / Finalized / Aborted` 分派，`Finalized` 时置
`pending_end` 并在下一次调用发出 `End`。

**终端对账（必须做）**：因为 WS 不保证发送全部 setup 事件，
`output_item.added` 可能缺失，而 `ToolCallState::assemble` 会丢弃没有
`name` 的调用（`tool_call.rs:69-71`），结果是"模型确实调了工具，但上层拿到
空 tool_calls"——这种静默数据损坏比报错更糟。处理办法：

> 收到 `response.completed` / `response.incomplete` 时，把
> `event.response` 整体交给已有的
> `openai_response/response.rs::parse_response_inner`（该函数已能处理
> `output` 数组与 `parse_tool_calls_from_output`），得到"权威完整视图"；
> 若增量累积出的 `FinalMessage` 在 `tool_calls` 或空文本上与权威视图不一致，
> **以权威视图为准**并补发一个 `ToolCallDelta { is_snapshot: true }`。
> 对账逻辑只补不改：已向下游发出的增量事件不回滚。

同时把"`name` 缺失"从静默跳过改为可观测：`ToolCallState::assemble` 保持现状
（它被 SSE 与 WS 两条路径共用，改动会同时影响 4 个 codec 的既有行为），
但在 `WsMessageStream` 层统计 `ws_toolcall_name_missing` 计数并
`tracing::warn!`，避免线上无声丢调用。

### 5.5 错误面与可观测性

新增 `LlmError` 变体（`error.rs`），并同步 `is_retryable`（`:73`）与
`metric_class`（`:98`）与变体遍历测试：

| 变体 | 触发 | `is_retryable` | `metric_class` |
|---|---|---|---|
| `WsConnect(String)` | 握手失败（DNS/TLS/401 upgrade） | `true`（可换连接重试） | `ws_connect` |
| `WsClosed { code, reason }` | 连接关闭且无 unsent | 依 close code 白名单（1001/1005/1006/1011/1012/1013/1015） | `ws_closed` |
| `WsLaneBusy(String)` | 同 lane 并发 | `false` | `ws_lane_busy` |
| `PreviousResponseNotFound(String)` | 服务端 `previous_response_not_found` | `false`（降级由上层显式决定） | `ws_prev_not_found` |
| `WsLaneLimitReached` | 32 命名流 / 16 in-flight 上限 | `true`（换连接） | `ws_lane_limit` |

指标（复用网关 `token_metrics` 的钩子风格，`client_cache.rs:202`）：
`ws_connect_total{result}`、`ws_reconnect_total{close_code}`、`ws_conn_age_secs`、
`ws_lane_utilization`、`ws_warmup_total`、`ws_compress_total`。

### 5.6 网关集成与回退

`LlmGateway::prepare`（`prepare.rs:47`）解析出 profile 后分派：

```rust
let client = if profile.ws.as_ref().and_then(|w| w.enabled).unwrap_or(false) {
    WsClient::from_pool(self.ws_pool(&profile)?, codec, profile.clone())
} else {
    self.get_or_create_client(&profile)?
};
```

为了让 `PreparedRequest.client` 字段类型不必从 `Arc<LlmClientImpl>` 改成
`Arc<dyn LlmClient>`（那会波及 6 处调用点与 4 个集成测试），推荐
**让 `LlmClientImpl` 内部持有一个可选 `Option<Arc<WsClient>>`**，在
`generate` / `generate_stream` 入口按 `profile.ws` 短路转发。代价是
`LlmClientImpl` 多一点状态，收益是网关与测试几乎零改动。

池化：`LlmGateway` 新增 `ws_connections: Arc<DashMap<String, Arc<WsConnection>>>`，
key 与 `client_cache_key` 同构（`client_cache.rs:33`），额外把
`ws.enabled / max_lanes / rotate_after_secs` 计入 fingerprint（沿用
`transport_fingerprint` 的写法，`:75`），并在 `evict_client` 时一并清理——
否则 OAuth 轮换后会拿着旧连接继续打。

回退：仅当 `fallback_to_http = true` **且**失败发生在"建连/lane 领取"阶段
（还没写出任何 `response.create`）时才回退。一旦请求已发出，回退可能造成
双重计费，必须禁用。

## 6. 实施顺序（每阶段可独立合并、可独立回滚）

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | types 加 `LlmWsTransport` / `WsConversation`；全部字面量补 `None`；config 合并 | 工作区全绿，行为零变化 |
| P1 | `ws` feature、`ws/connection.rs` + `ws/lane.rs`、本地 `tokio-tungstenite` mock server | 能建连、发 `response.create`、按 `stream_id` 收到帧；单测覆盖 16/32/60min 边界（用注入时钟） |
| P2 | codec `build_ws_body` + `parse_ws_frame` + 终端对账 | **契约测试**：同一 fixture 走 SSE 与 WS 两条路径，产出 `Vec<MessageStreamEvent>` 逐条相等 |
| P3 | `WsMessageStream` 接 `LlmClientImpl` + 网关分派 + 回退 | `generate_stream` 端到端可用；工具调用/usage/`End` 顺序与 HTTP 一致 |
| P4 | 取消（detach + 可选 HTTP cancel）、warmup（`generate:false`）、`compact` 入口 | 取消后 lane 可复用；warmup 返回 response id 并能被 `previous_response_id` 续上 |
| P5 | 指标、日志、README crate 表格与本文档定稿 | 观测三件套齐全：连接年龄、重连次数、lane 利用率 |

P1 里建议先做**connect-per-stream**（一轮一连接，`End` 后关闭）作为最小闭环，
用真实端点验证"WS 的事件集与 SSE 的差异到底有多大"，再进 P3 的池化。
这样把 §5.4 的不确定性前移到最便宜的阶段。

## 7. 测试策略

- 单元：URL 推导（`http→ws` / `https→wss` / 保留 query / 末尾斜杠）、
  body 不含 `stream`、`stream_id` 不进 HTTP body、`error` 帧分类、
  close code 白名单、lane 上限、`rotate_after_secs` 到期轮换。
- 契约：`llm-suite-codec/tests/` 下新增 `ws_parity.rs`，同一组 fixture
  分别经 `parse_stream_events` 与 `parse_ws_frame`，断言事件序列一致；
  再断言"缺失 `output_item.added` 的帧序列"经终端对账后仍能得到完整
  `tool_calls`。
- 集成：feature `mock` 下起本地 WS server，脚本化场景：正常文本、
  并行工具调用、首 token 前断链（应重连成功）、增量后断链（应报
  `WsClosed` 且不重试）、`previous_response_not_found`（应返回专用错误）、
  第 33 个 lane（应报 `WsLaneLimitReached`）。
- 不做真实网络测试（沿用 `docs/plan/decision-api.md` §7 的约定）。

## 8. 风险与开放问题

1. **WS 事件集与 SSE 不完全等价**。参考实现明确只为"已定稿 item + 终端"喂
   累积器。P1/P2 必须抓真实 wire 采样落成 fixture，否则 §5.4 的对账规则是
   猜的。这是本方案第一大不确定性。
2. **工具调用静默丢失**（`tool_call.rs:69-71`）。对账可兜底，但更彻底的做法是
   让 `assemble` 在 `name` 缺失时返回 `Err` 而不是跳过；这会影响 4 个 codec 的
   现有行为，建议单独一个 PR 评估。
3. ~~**代理支持**是最大工程量~~：**已落地（R1）**。代理路由、TLS 策略与保活都下沉到了
   `llm-suite-socket`，Responses 的 WS 客户端成为它的消费者；错误信息不含 userinfo 的规则保留。
4. **容量规划**：连接数 = `ceil(峰值并发 / 16)`。池会放大服务端连接数，
   与现有的按 profile 缓存（每 profile 一个 `reqwest::Client`）不是同一量级，
   上线前要有配额。
5. **`store=false` + ZDR 下重连必失效**：连接本地缓存随连接消失，`prev id`
   没有任何持久兜底。链管理器必须能在 `PreviousResponseNotFound` 时重建
   全量 input——这意味着**宿主必须自己保存完整上下文**，这条要写进文档，
   不能只留在代码里。
6. ~~**重复计费可见性**~~：**已落地（R5）**。流转的最终消息 `metadata` 回填
   `ws.warmup = true`（warmup 请求）与 `ws.replayed = true`（从终端快照恢复被跳过的增量），
   常量定义在 `types::llm`。`cancel_local_only` 因取消发生在消息发出之后，未落到 metadata；
   远端取消失败仍以 `tracing::warn!` 记录。另：`ToolCallState::assemble` 现对缺失 name 的
   工具调用带计数告警，不再静默丢弃。
7. **是否新增 `LlmFormat::OpenaiResponseWs`**：本方案选"不加"。
   若宿主侧已有按 format 分流的逻辑（例如 `llm_token::token_accounting`），
   需要确认它们对同一 format 的两种传输都能正确处理。
8. **取消语义**：WS 没有 `response.cancel`，`detach` 只是本地放手。是否默认
   追加一次 `POST /responses/{id}/cancel`，取决于宿主是否持有一个可用的 HTTP
   客户端——建议做成 `cancel_remote: bool` 配置项，默认 `false`。

## 9. 结论（一句话版）

WS 支持不需要新 crate、不需要新 format、也不需要第二套解析器：**在
`llm-suite-types` 加两个可选配置结构，在 `llm-suite-codec` 加
`build_ws_body` + `parse_ws_frame` 两个可选方法（复用现有 SSE 解析与
`MessageAccumulator`），在 `llm-suite-client` 用 `ws` feature 提供"连接 + lane +
`WsMessageStream`"，在 `llm-suite-gateway` 加一个连接池与一行分派**。
真正的难点不在协议，而在三处语义：终端对账（防工具调用静默丢失）、
断链重试的边界（已出增量不重放）、以及 `previous_response_not_found` 的
降级必须显式而非自动。

## 10. 实施记录

§6 的 P0–P5 已全部落地，`cargo build/test/clippy --workspace --all-features`
全绿。落地形态与本文档的差异只在下表，均为"范围收缩"，没有改变契约。

| 文件 | 内容 |
|---|---|
| `llm-suite-types/src/llm/transport.rs` | `LlmWsTransport`（含服务端上限常量与钳制）、`WsConversation` |
| `llm-suite-types/src/llm/{profile,request,provider_definition}.rs` | `profile.ws` / `request.conversation` / `definition.ws` |
| `llm-suite-config/src/{merge,provider}.rs` | definition→profile 逐字段覆盖；profile 默认 lane 落到请求 |
| `llm-suite-codec/src/error.rs` | `WsConnect` / `WsClosed` / `WsLaneBusy` / `PreviousResponseNotFound` / `WsLaneLimitReached`，同步 `is_retryable` 与 `metric_class` |
| `llm-suite-codec/src/codecs/openai_response/{request,ws}.rs` | `build_common_body` 拆分、`build_ws_body`、`ws_endpoint`、`parse_ws_frame`、错误帧分类 |
| `llm-suite-codec/src/codecs.rs` | 五个带默认实现的可选方法：`build_ws_body` / `ws_endpoint` / `parse_ws_frame` / `parse_terminal_snapshot` / `build_compact_request` |
| `llm-suite-client/src/ws/*` | `proxy` / `connection` / `lane` / `stream` / `pool`，`ws` feature 门控（默认关） |
| `llm-suite-client/src/client.rs` | `with_ws`、`ws_stream_inner`、`warmup`、`compact`、发送前回退判定 |
| `llm-suite-gateway/src/gateway/ws.rs` | 连接器装配、握手头复用、`ws_connections()` 观测出口、`reset_ws_connections()` |
| `llm-suite-gateway/src/gateway/{gateway,client_cache}.rs` | `ws_pool` 字段、`ws_fingerprint` 进缓存键、evict 同步清池 |

与文档的差异（均为可验证的收缩）：

1. **认证头来源**：不新增 `build_handshake_headers`，改为让 codec 构建一次
   `build_request` 后复制其头（剔除 `content-type` / 保留的 Upgrade 头）。
   好处是鉴权/身份/自定义头只有一份实现；代价是建连时多做一次 body 构造
   （每连接一次，非每轮）。
2. **代理**：socket 侧支持 `http`（手写 `CONNECT`）与 `socks5` / `socks5h`
   （`tokio-socks`）；`https://`（TLS 到代理）与 `socks4*` 显式报
   `ProxyError` 而**不**静默降级。§8.3 的工程量因此显著下降，缺口已在
   `ws/proxy.rs` 的模块注释与本表登记。
3. **TLS 旋钮**：socket 采用 `rustls-tls-webpki-roots`，`danger_accept_invalid_certs`
   暂不适用于 WS（HTTP 路径不受影响）。
4. **`generate` / `count_tokens` 仍走 HTTP**：只有 `generate_stream` 分派到
   socket，与 §5.6 一致。
5. **观测**：以 `LlmGateway::ws_connections()`（连接年龄 / in-flight / 空闲 lane）
   作为唯一观测出口，未改动 `llm-token` 的指标 API，宿主可自行桥接。
6. **`LlmError` 未实现 `Clone`**：跨 lane 传播错误时按变体重建
   （`ws/lane.rs::clone_error`），以免为了一个内部需求给公共错误类型加派生。

测试面（`--all-features`）：`llm-suite-client/tests/ws_integration.rs` 10 例
（文本轮、工具调用对账、丢链错误、首 token 前断链、双 lane 隔离、忙 lane、
池复用与轮换、握手头、非 upgrade 端点、端口不可达）、
`llm-suite-gateway/tests/ws_integration.rs` 5 例（socket 分派、可回退/不可回退、
format 不支持、纯 HTTP profile 不建连），以及各模块单测。
