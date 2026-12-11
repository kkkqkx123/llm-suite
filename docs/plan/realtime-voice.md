# 实时语音能力设计方案（R2）

## 1. 背景与目标

`asr-tts.md` 把实时语音放在"阶段 4/阶段 8"，当时给出的理由只有一句"当前工作区没有 WS 依赖"，
方案是"新增 `llm-suite-realtime`，依赖 `tokio-tungstenite`，trait 形状参考 pipecat"。

这个前提已经不成立：`bc9a174` 之后工作区有了完整的 WS 传输（`llm-suite-client/src/ws/`，2154 行，
含代理、rustls、读写分离、分道、池化），`tokio-tungstenite`/`tokio-socks` 已在
`[workspace.dependencies]` 里。**所以实时语音不再需要"从零搭 socket"，而需要"把 Responses 专用的
那层语义剥掉"** —— 这正是 `ws-transport-generalization.md`（R1）要解决的问题，本文建立在它之上。

本文回答四个问题：

1. 实时语音要覆盖哪些协议，它们的差异到底在哪一层。
2. 在 R1 之后，实时语音还需要工作区提供什么（答案：几乎没有，只有三处配置与一个 crate）。
3. 向上暴露什么形状，才能让 host 从现有 HTTP 流式（`TranscriptStream`/`AudioChunkStream`）
   平移到 WS 而不改消费代码。
4. 哪些东西**故意不做**，以及为什么它们属于 host。

## 2. 协议盘点

实时语音的差异不在"音频怎么传"，而在四件事：**帧类型**（文本/二进制）、**首帧是不是会话配置**、
**谁来断句**（服务端 VAD 还是客户端 commit）、**增量的语义单位**（文本 delta / 音频 delta /
"轮次"）。

| 协议 | 端点 | 上行 | 断句 | 关键事件 | 音频 |
|---|---|---|---|---|---|
| OpenAI Realtime（对话） | `wss://api.openai.com/v1/realtime?model=…` | JSON 文本，音频 base64 | 服务端 VAD 或 `input_audio_buffer.commit` | 客户端：`session.update`、`conversation.item.create`、`input_audio_buffer.{append,commit,clear}`、`response.create`、`response.cancel`、`conversation.item.truncate`；服务端：`session.created/updated`、`response.output_audio.delta/done`、`response.output_audio_transcript.delta/done`、`input_audio_buffer.speech_started/stopped`、`response.done`、`rate_limits.updated`、`error` | PCM16 24 kHz 单声道 |
| OpenAI Realtime（转录会话） | 同上，`session.type = "transcription"` | 同上 | `turn_detection: null` 时显式 commit | 服务端：`conversation.item.input_audio_transcription.delta/.completed`（后者带 `languages`） | PCM16 24 kHz 单声道 |
| Deepgram live | `wss://api.deepgram.com/v1/listen?model=…&encoding=linear16&sample_rate=…&interim_results=true&…` | **二进制裸音频** | 服务端 VAD + `Finalize` 强制冲刷 | 服务端：`Results`（`channel.alternatives[0].transcript`、`is_final`、`speech_final`）、`SpeechStarted`、`UtteranceEnd`、`Metadata`；客户端：`KeepAlive`、`Finalize`、`CloseStream`（均为 JSON 文本帧） | 由 query 决定（`linear16`/`opus`/`mulaw`…） |
| ElevenLabs stream-input（TTS） | `wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id=…&output_format=…` | JSON 文本，文本分片 | 客户端发空文本收尾 | 服务端：`audio`（base64）+ `alignment` + `isFinal`；首个客户端帧可携带 `xi_api_key`（也可用 `xi-api-key` 头） | `mp3_44100_128` 等，由 `output_format` 决定 |
| Gemini Live | `wss://generativelanguage.googleapis.com/ws/…BidiGenerateContent?key=…` | JSON 文本，音频 base64 | 服务端 VAD 或 `clientContent.turnComplete` | 客户端：`setup`、`clientContent`、`realtimeInput`、`toolResponse`；服务端：`setupComplete`、`serverContent`（parts 含 `inlineData` 音频）、`toolCall`、`usageMetadata` | 输入 16 kHz / 输出 24 kHz PCM16 |

> wire 字段以各家官方文档为准。**实施第一步是抓一条真实采样落成 fixture**，而不是照本文写解析器 ——
> 这是 `openai-responses-ws.md` §8.1 用过的办法，理由也相同：文档与实现对不上时，fixture 是唯一事实。

三条从矩阵里直接读出来的结论：

1. **不是所有实时语音都要二进制帧**。OpenAI/Gemini/ElevenLabs 全走 JSON + base64；只有 Deepgram
   上行是裸二进制。R1 的 `Outbound::Binary` 因此是"某一家需要"，不是"通用需要"——但缺了它
   Deepgram 就完全不可用。
2. **首帧是会话配置**（`session.update` / `setup` / query 参数），不是"请求"。这与 Responses
   的 `response.create` 是两种世界观，也是 B4 阻塞点的根源。
3. **断句责任在两端之间流动**。同一家协议既能服务端 VAD 也能客户端 commit，所以"谁断句"必须是
   配置，不能写死在 trait 方法里。

## 3. 相对现状的差距

| # | 差距 | 依据 |
|---|---|---|
| 1 | 传输层不能发二进制、不能发任意事件类型 | `ws-transport-generalization.md` B1/B4 |
| 2 | 传输层没有"不分道、不轮换"的模式 | 同上 B5/B6 |
| 3 | 音频帧与文本帧的丢弃策略必须不同 | 同上 B7 |
| 4 | 现有 ASR/TTS 能力全是"一次调用 = 一个请求体"；实时是"一次会话 = 若干个上行帧 + 一条下行流" | `transcription/src/provider.rs`、`speech/src/provider.rs` |
| 5 | 现有流式事件是 SSE 形状（`TranscriptEvent::{Delta,Segment,Done}`），实时需要"轮次 + 打断 + 语音起止" | `transcription/src/stream.rs` |
| 6 | 没有任何"会话持有连接"的对象；`MessageStream` 是单轮拉取 | `client/src/stream.rs` |
| 7 | 音频采样率/编码协商没有类型承载（HTTP 上传只要容器格式） | `types/src/audio.rs` 只有 `AudioFormat`（容器），没有 PCM 参数 |

## 4. 设计

### 4.1 边界：做什么、不做什么

**做**：建会话、推流、收增量、断句控制、请求取消、用量上报、协议差异收敛。

**不做**（这些是 host / agent 运行时的职责，与 `asr-tts.md` §3.5 对 pipecat 的判断一致）：

- VAD 算法本身：只用服务端 VAD，或由 host 决定何时 `commit`。库不内置能量阈值检测。
- 打断决策：库提供 `cancel_response()` 与 `truncate_audio(played_ms)` 两个原语，何时调用由 host 定。
- 播放时钟与抖动缓冲：库只交付"一段音频字节"，排程是 host 的事。
- 重采样：OpenAI 要 24 kHz、Gemini 要 16 kHz，库**不做**重采样（会引入一个 DSP 依赖并与
  "零依赖叶子"冲突）。`start()` 时校验并明确报出期望参数。
- 多路混音、回声消除、AEC：音频设备侧的事。

### 4.2 crate 与模块

```
crates/llm-suite-realtime/
  Cargo.toml            # feature: ws（默认关）、mock（测试用脚本化 server）
  src/
    lib.rs
    error.rs            # RealtimeError = llm_suite_common::ProviderError 别名
    config.rs           # RealtimeConfig + 预设
    audio.rs            # AudioStreamFormat（PCM 参数）、AudioChunk
    events.rs           # RealtimeEvent（统一事件）
    protocol/
      mod.rs            # RealtimeProtocol trait
      openai_realtime.rs
      openai_transcription.rs
      deepgram_live.rs
      elevenlabs_ws.rs
      gemini_live.rs
    session.rs          # Session<P: RealtimeProtocol>：socket + 状态机
    transcribe.rs       # LiveTranscriber（impl 上面的 TranscriptEvent）
    synthesize.rs       # LiveSynthesizer（impl 上面的 Result<Bytes>）
    conversation.rs     # VoiceAgent（全双工）
    mock.rs             # 脚本化 WS server（feature = mock）
  tests/
    session_integration.rs
```

依赖：`llm-suite-socket`（R1）、`llm-suite-common`、`llm-suite-types`、`reqwest`（仅有 HTTP
旁路的协议用不到，故只在需要处引）、`serde`/`serde_json`、`base64`、`bytes`、`tokio`、`futures`、
`async-trait`、`thiserror`、`tracing`。**不依赖 `llm-suite-codec`/`llm-suite-client`** —— 这是 R1
把 socket 下沉换来的收益。

### 4.3 协议抽象

```rust
/// 一家实时协议的静态描述。不对象安全（关联类型），只在 crate 内部用。
pub trait RealtimeProtocol: Send + Sync + 'static {
    type Config: Clone + Send + Sync;

    /// 由 `base_url`（http/https）推导 socket 端点；query 参数在这里拼。
    fn endpoint(&self, cfg: &Self::Config) -> Result<String>;

    /// 握手头（鉴权 + 身份）。由 config 直接给，不像 Responses 那样从 codec 抠。
    fn headers(&self, cfg: &Self::Config) -> Vec<(String, String)>;

    /// 建连后要发的配置帧（`session.update` / `setup` / 空）。
    fn initial_frames(&self, cfg: &Self::Config) -> Result<Vec<Outbound>>;

    /// 一段音频 -> 一帧。Deepgram 返回 `Outbound::Binary`，其余返回 base64 JSON。
    fn encode_audio(&self, chunk: &[u8]) -> Result<Outbound>;

    /// 一帧 -> 零到多个统一事件。
    fn decode(&self, frame: &Inbound) -> Result<Vec<RealtimeEvent>>;

    /// 空闲时要发的应用层保活帧（Deepgram 的 `KeepAlive`；其余 `None`）。
    fn idle_frame(&self, idle: Duration) -> Option<Outbound>;

    /// 本协议的音频参数要求，用于 `start()` 前校验。
    fn required_format(&self) -> AudioStreamFormat;
}
```

### 4.4 会话

```rust
pub struct Session<P: RealtimeProtocol> {
    socket: Socket,
    protocol: P,
    config: P::Config,
    state: SessionState,          // Connecting → Open → Closing → Closed
    pending: VecDeque<RealtimeEvent>,   // decode 一次产出多事件时的缓冲
}

impl<P: RealtimeProtocol> Session<P> {
    pub async fn open(cfg: P::Config) -> Result<Self>;
    /// 控制帧：必须送达，await 入队。
    pub async fn send(&self, frame: Outbound) -> Result<()>;
    /// 音频帧：不阻塞，满了丢帧并计数。
    pub fn push_audio(&self, chunk: &[u8]) -> Result<()>;
    pub async fn next_event(&mut self) -> Option<Result<RealtimeEvent>>;
    pub async fn close(self) -> Result<()>;
}
```

状态机只有四个状态，且**没有"重连"这条边**：`Closed` 之后要恢复只能由调用方重新 `open`。
理由与 Responses 的"已出增量不重放"同源，但更彻底：实时会话的上下文（已识别音频、已生成音频、
服务端 VAD 状态）全在服务端内存里，重连等于换一个会话，静默重连会让用户听到"咦，它忘了刚才"。

### 4.5 向上三个 trait

三个 trait 都对象安全，配 `Arc<dyn …>` 使用；host 与现有 `TranscriptionProvider`/
`SpeechProvider` 的用法一致。

**实时转写**（复用现有的 `TranscriptEvent`，host 从 SSE 切过来不改消费代码）：

```rust
#[async_trait]
pub trait LiveTranscriber: Send {
    async fn push_audio(&mut self, pcm: &[u8]) -> Result<()>;
    /// 手动断句；服务端 VAD 模式下是 no-op 或 `Finalize`。
    async fn commit(&mut self) -> Result<()>;
    /// 冲刷并收尾，返回聚合结果（含 `AudioUsage`）。
    async fn finish(&mut self) -> Result<TranscriptionResult>;
    /// 与 HTTP 流式版同构的事件序列。
    async fn next_event(&mut self) -> Option<Result<TranscriptEvent>>;
}
```

`TranscriptEvent::{Delta, Segment, Done}`（`transcription/src/stream.rs:29`）在实时场景下的语义映射：

| 实时事件 | `TranscriptEvent` |
|---|---|
| `interim transcript`（`is_final=false`） | `Delta { text, segment_id }` |
| `final transcript`（`is_final=true`） | `Segment(TranscriptionSegment)` |
| `utterance_end` / 会话收尾 | `Done { text, usage }` |

映射规则写死在 `transcribe.rs` 里，**不新增 host 可见的事件类型**。代价是"语音起止"这类实时独有
信号传不上去 —— 它们通过 `LiveTranscriber::speech_started()` 之类的同步方法暴露（返回 bool），
而不是塞进 `TranscriptEvent`。这样现有 host 的事件消费循环一行不改。

**实时合成**：

```rust
#[async_trait]
pub trait LiveSynthesizer: Send {
    /// 推一段文本（不等待生成）；空串表示结束。
    async fn send_text(&mut self, text: &str) -> Result<()>;
    /// 下一个音频分片；元素类型与 `AudioChunkStream` 一致（`Bytes`）。
    async fn next_audio(&mut self) -> Option<Result<Bytes>>;
    async fn finish(&mut self) -> Result<AudioUsage>;
}
```

**全双工对话**：

```rust
#[async_trait]
pub trait VoiceAgent: Send {
    async fn push_audio(&mut self, pcm: &[u8]) -> Result<()>;
    async fn send_text(&mut self, text: &str) -> Result<()>;
    /// 主动取消当前回复（barge-in 的原语之一）。
    async fn cancel_response(&mut self) -> Result<()>;
    /// 告知服务端"客户端只播了 played_ms"，让模型知道被打断的位置。
    async fn truncate_audio(&mut self, item_id: &str, played_ms: u64) -> Result<()>;
    async fn next_event(&mut self) -> Option<Result<RealtimeEvent>>;
}
```

### 4.6 统一事件

```rust
pub enum RealtimeEvent {
    SessionStarted { session_id: Option<String>, model: Option<String> },
    SpeechStarted,
    SpeechStopped,
    InputTranscript { text: String, is_final: bool, item_id: Option<String> },
    OutputAudio { bytes: Bytes, format: AudioStreamFormat, response_id: Option<String> },
    OutputAudioDone,
    OutputTranscript { text: String, done: bool },
    ToolCall { id: String, name: String, arguments: String },
    TurnDone { response_id: Option<String>, usage: Option<AudioUsage> },
    RateLimits(serde_json::Value),
    Error(RealtimeError),
}
```

`OutputAudio.format` 用 `AudioStreamFormat { encoding, sample_rate, channels }` —— 现有
`AudioFormat` 表达的是**容器**（wav/mp3），表达不了"PCM16 24k 单声道"，这是差距 7 的补丁。
`AudioStreamFormat` 放在 `llm-suite-types::audio` 里（与 `AudioFormat` 同处），因为它同时被
实时 crate 与 host 使用。

### 4.7 背压与丢帧

| 帧 | 规则 |
|---|---|
| 上行控制（`session.update`、`commit`、`response.create`、`CloseStream`） | `send().await`，必须送达；超时即报错并关连接 |
| 上行音频 | `try_send`；满则丢弃并 `tracing::warn!` + 计数。**绝不阻塞采集线程** |
| 下行 | `OverflowPolicy::DropOldest` 只丢 `OutputAudio`；控制与终态事件不丢 |

丢音频的可见后果是"听感轻微断续"，丢控制事件的后果是"会话卡死"，两者不能同策略。这是 R1 里
`OverflowPolicy` 两个变体存在的唯一理由。

### 4.8 用量与计费

- 转写：`AudioUsage::Tokens`（`gpt-4o-transcribe` 系带 `audio_tokens`/`text_tokens`）或
  `AudioUsage::Duration`（按秒）。联合类型已在 `types/src/audio.rs` 里，直接复用。
- 合成：ElevenLabs 按字符（`Characters`）；OpenAI 实时语音按 token。
- 全双工：`TurnDone.usage` 每轮给一次，累积由 host 做（库不做跨轮的账本聚合，避免与
  `llm-suite-token` 的既有口径打架）。

`llm-suite-token` 的 `compute_audio_cost`（按秒/按百万字符）已经能算前两类，**本次不改 token crate**；
实时会话的按 token 计费走既有的 token 路径。若后续要区分"实时音频 token"，再走
`TokenUsageStats` 的可选字段扩展（与 `asr-tts.md` §5.7 的扩展方式一致）。

### 4.9 网关

```rust
impl LlmGateway {
    pub async fn open_transcriber(&self, profile_id: &str, cfg: &RealtimeOptions)
        -> LlmResult<Arc<dyn LiveTranscriber>>;
    pub async fn open_synthesizer(&self, profile_id: &str, cfg: &RealtimeOptions)
        -> LlmResult<Arc<dyn LiveSynthesizer>>;
    pub async fn open_voice_agent(&self, profile_id: &str, cfg: &RealtimeOptions)
        -> LlmResult<Arc<dyn VoiceAgent>>;
}
```

profile → endpoint/凭据的搬运复用 `gateway/media.rs` 的 `resolve_media_endpoint`，新增
`MediaKind::Realtime`（只用于取 `base_url` + api_key + 代理 + headers）；`wss://` 的推导留给
协议层（与 `codec.ws_endpoint` 同一套规则，但不复用 codec）。

**不池化**：与 Responses 相反。会话与连接一对一，`Drop` 即关闭。池化在这里没有收益
（会话状态不可复用），只会有害（复用别人会话的连接）。

### 4.10 配置预设

```rust
pub struct RealtimeConfig {
    pub base_url: String,        // http(s)，协议层换 scheme
    pub api_key: Option<String>,
    pub api_key_header: Option<String>,
    pub model: String,
    pub protocol: RealtimeProtocolKind,   // OpenAiRealtime | OpenAiTranscription | DeepgramLive | ElevenLabs | GeminiLive
    pub proxy: Option<String>,
    pub no_proxy: Vec<String>,
    pub connect_timeout_secs: Option<u64>,
    pub danger_accept_invalid_certs: Option<bool>,  // 本地自签端点
    pub headers: HashMap<String, String>,
    pub query_params: HashMap<String, String>,      // Deepgram 的 encoding/sample_rate 等
    pub turn_detection: TurnDetection,               // Server | Client | Disabled
    pub idle_keepalive_secs: Option<u64>,            // 默认按协议给（Deepgram 5s）
}
```

`validate()` 只查非空与 URL 可解析（与 embedding/images 一致），**不查模型白名单**。

## 5. 与现有 crate 的集成

| 改动点 | 内容 |
|---|---|
| workspace `Cargo.toml` | 新增 `llm-suite-realtime`（members + `[workspace.dependencies]`） |
| `scripts/publish.sh` | 顺序放在 `llm-suite-socket` 之后、`llm-suite-gateway` 之前 |
| `llm-suite-types` | `audio.rs` 增 `AudioStreamFormat`；其余不动 |
| `llm-suite-transcription` / `llm-suite-speech` | **不动**。实时能力不进这两个 crate，避免"请求-响应 trait"与"会话 trait"混在一个门面里 |
| `llm-suite-gateway` | 新增 `gateway/realtime.rs`；`media.rs` 增 `MediaKind::Realtime` |
| `README.md` / `README_zh.md` | crate 表补一行（中英） |

依赖方向：`types` ← `realtime`；`socket` ← `realtime`；`realtime` ← `gateway`。无环。

## 6. 测试策略

| 层 | 用例 |
|---|---|
| 协议编码 | 每家的首帧（`session.update`/`setup`/query）字段；音频帧的二进制 vs base64；`KeepAlive` 的间隔与帧类型（文本帧，不是二进制 —— Deepgram 明确要求） |
| 协议解析 | 每条 fixture：interim→final 顺序、`utterance_end`、`response.done` 的 usage、错误帧、未知事件不 panic（前进兼容） |
| 会话 | 建连失败（101/401/超时）分类；`DropOldest` 只丢音频；控制帧送达；`close()` 后不再收；`finish()` 冲刷 |
| 映射 | `TranscriptEvent` 三态映射（interim/final/done）；`AudioUsage` 两种分支填对 |
| 集成（feature `mock`） | 本地脚本化 WS server：正常一轮、手动 commit、服务端 VAD 断句、barge-in（`cancel_response` → 后续 delta 停止）、对端 close code 映射 |
| 不做 | 真实网络测试；音频质量评测（无法在 CI 判定） |

`mock` 的 server 用 `tokio-tungstenite` 的 accept 侧写（`client/tests/ws_integration.rs` 已有同样的
脚手架，搬一份而不是共享，避免测试代码跨 crate 依赖）。

## 7. 实施顺序

| 阶段 | 内容 | 前置 |
|---|---|---|
| P1 | crate 骨架 + `audio.rs`/`events.rs`/`config.rs` + `Session` + mock server | R1 的 S2（二进制与溢出策略） |
| P2 | `LiveTranscriber` over Deepgram live（唯一需要二进制上行的协议，最能压测 R1） | P1 |
| P3 | `LiveTranscriber` over OpenAI realtime transcription（JSON + base64，带 `languages`） | P1 |
| P4 | `LiveSynthesizer` over ElevenLabs stream-input | P1 |
| P5 | `VoiceAgent` over OpenAI Realtime 全双工（含 `cancel`/`truncate`） | P2–P4 的事件模型稳定后 |
| P6 | `VoiceAgent` over Gemini Live（16k 输入差异 + `setupComplete` 时序） | P5 |
| P7 | 网关入口 + 配置预设 + 双语文档 | P2–P6 |

**建议 P2 先做 Deepgram**：它一家就把二进制上行、query 配置、应用层保活、服务端 VAD 四个特性
全占了。如果 R1 的抽象能撑住 Deepgram，撑住其余四家只是字段映射问题；反之越早发现越好。

## 8. 风险与开放问题

| 风险 | 说明与对策 |
|---|---|
| 采样率不匹配 | OpenAI 24k / Deepgram 可配 / Gemini 16k 输入。库不重采样，`start()` 必须**明确报出期望参数**，否则 host 会听到"音调不对"却查不出原因 |
| 事件命名漂移 | Realtime 系列事件仍在演进（`response.audio.delta` → `response.output_audio.delta`）。解析器必须**容错未知事件**（忽略但计数），不能 `Err` |
| 会话时长上限 | 各家的单会话上限不同（OpenAI Realtime 有分钟级上限）。库不主动轮换，但要把服务端 close 映射成可识别的错误码，让 host 能"续一个新会话"而不是当成网络故障重试 |
| 重复计费 | barge-in 后服务端可能仍在生成（`cancel_response` 是尽力而为）。`TurnDone.usage` 如实上报，host 需要接受"取消后仍有少量消耗" |
| 与 HTTP 版本的事件语义漂移 | 实时断句是"轮次"，HTTP 是一次请求。`TranscriptEvent` 的复用要求映射规则必须写死并有测试，否则两条路径的下游会逐渐分叉 |
| Deepgram 的 10 秒空闲 | 不发 `KeepAlive` 会被服务端以 `NET-0001` 断开。保活必须默认开启，且间隔留余量（默认 5s） |
| 二进制帧的兼容性 | 有的服务端把 JSON 塞进 binary 帧（`connection.rs:270` 现在已容忍 UTF-8 binary）。协议层的 `decode` 应对 `Inbound::Binary` 先试 UTF-8 再当音频，避免"某家网关实现不同"导致整条会话不可用 |

## 9. 结论

实时语音不需要新的传输设施，也不需要新的解析范式：R1 提供 socket，本文提供五个协议的字段映射、
一个四状态会话机、三个对象安全 trait。真正的成本不在协议，而在三处取舍：**断句责任归谁**
（配置化，不写死）、**丢帧丢什么**（只丢音频）、**重连要不要做**（不做，让人知道会话没了比让人
以为还在更好）。
