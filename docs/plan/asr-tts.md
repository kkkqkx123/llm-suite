# ASR / TTS 能力接入设计方案

## 1. 背景与目标

当前 `llm-suite` 已经覆盖"文本进、文本出"的完整链路（4 个 chat codec + 网关编排），并在文本之外铺开了
embedding / rerank / image generation / decision 四类旁路能力。**音频方向目前只有"音频作为 chat 输入"
这一种形态**（`MessageContent::InputAudio`，wav/mp3 base64），既没有独立的语音转写（ASR）能力，也没有
语音合成（TTS）能力。

本文回答两个问题：

1. 现有项目到底覆盖了哪些 LLM/模型能力类型（逐层核对到文件）。
2. 如果要补 ASR 与 TTS，应按什么结构实现、要复用哪些既有设施、需要参考哪些外部项目。

参考仓库已按项目既有约定放在 `ref/`（本地目录，不随仓库分发，见附录 A）。本方案只描述设计与接入路径，
不包含完整实现代码。

## 2. 当前能力盘点

### 2.1 分层与 crate 归属

| 层 | crate | 是否与"模型能力类型"相关 |
|---|---|---|
| 协议叶子 | `llm-suite-types`、`llm-suite-common` | 是：`ModelType` / `InputModality` / `MessageContent` 定义能力类型 |
| 协议编解码 | `llm-suite-codec` | 是：4 个 chat 协议 |
| 传输 | `llm-suite-client`、`llm-suite-proxy` | 否：只提供 HTTP/SSE、重试、熔断 |
| 能力客户端 | `llm-suite-embedding`、`llm-suite-rerank`、`llm-suite-images`、`llm-suite-decision` | 是：一类能力一个 crate |
| 配置与注册 | `llm-suite-config`、`llm-suite-discovery`、`llm-suite-auth` | 否 |
| 编排 | `llm-suite-gateway` | 部分：只编排 chat 与 images |

`Cargo.toml` 的 `members` 目前是 16 个 crate（README 表格仍写 12 个，且残留已不存在的
`llm-suite-chat-basic`，属于历史漂移，本次改动顺手修正即可）。

### 2.2 已覆盖的模型能力类型

| 能力 | 现状 | 代码位置 | 协议 / 厂商覆盖 |
|---|---|---|---|
| Chat / 多模态对话 | 完整 | `crates/llm-suite-codec/src/codecs.rs:84`（`create_codec`） | OpenAI Chat Completions、OpenAI Responses、Anthropic Messages、Gemini native；`Custom` 走运行时 `CodecRegistry` |
| 工具调用 | 完整 | `crates/llm-suite-tool-call` | JSON 原生、JSON 包装、XML 文本协议、流式 partial-JSON |
| Embedding | 完整 | `crates/llm-suite-embedding` | OpenAI 兼容（OpenAI / Azure / Gemini 兼容层 / Ollama），支持文本 + 图像混合输入 |
| Rerank | 完整 | `crates/llm-suite-rerank` | Cohere、生成式 rerank（借 chat）、多路融合 |
| 图像生成 | 完整 | `crates/llm-suite-images` | OpenAI `/images/generations`、OpenRouter；网关有 `generate_images` |
| 决策 / 分类打分 | 完整 | `crates/llm-suite-decision` | OpenAI `/decisions`、Jev `/v1/systemone` |
| Token 计量与定价 | 完整（仅 token 口径） | `crates/llm-suite-token` | 按百万 token 计价，含缓存与推理 token |
| 模型发现 | 完整 | `crates/llm-suite-discovery` | `/models` 列表 + JSONPath 抽取 + 凭据过滤 |
| 音频输入（作为 chat 输入） | 仅"携带" | `crates/llm-suite-types/src/message.rs`（`MessageContent::InputAudio`） | OpenAI Chat `input_audio`（只允许 wav/mp3，见 `codecs/openai_chat/messages.rs:11`）、Gemini `inlineData` |
| **ASR（语音转写）** | **缺失** | — | — |
| **TTS（语音合成）** | **缺失** | — | — |
| 实时语音（双向 WS） | 缺失 | — | — |
| 视频生成、审核、OCR | 缺失 | — | — |

能力类型的元数据只有两个枚举在管：

- `ModelType { Chat, Image, Classifier }`（`crates/llm-suite-types/src/llm/model_metadata.rs:8`）——注释明确
  写着 `Image` / `Classifier` 是给后续阶段占位的，**没有音频位**。
- `InputModality { Text, Image }`（同文件 `:19`）——**没有 `Audio`**，因此"这个模型能不能吃音频"在目录层
  根本无法表达，只有 codec 在运行时按 `MessageContent` 分支处理。

结论：项目覆盖的是"文本 + 图像"两种模态下的 5 类能力（chat / embedding / rerank / image / decision），
音频只以"消息内容块"的形式被 chat 间接支持，属于**模态支持不完整、能力维度缺两项**。

### 2.3 现成可复用的设施

| 设施 | 位置 | 对 ASR/TTS 的用处 |
|---|---|---|
| `ProviderError` + `ResilienceError` | `crates/llm-suite-common/src/provider_error.rs` | 能力层统一错误，重试/熔断判定直接可用 |
| `build_http_client` / `build_http_client_with_options` | `crates/llm-suite-proxy/src/lib.rs:164` | 代理、绕过表、超时、TLS 一次成型 |
| 能力 crate 骨架（config / provider trait / openai_compatible / mock / tests） | `llm-suite-embedding`、`llm-suite-images` | ASR/TTS 直接照抄这个形状 |
| 二进制 / base64 资产处理 | `llm-suite-decision/src/assets.rs` | 音频文件来源、魔术字节嗅探、multipart 编码的先例 |
| 网关媒体能力直连模式 | `crates/llm-suite-gateway/src/gateway/images.rs` | 不经 codec、按 profile 现构造 provider 的模式 |
| 网关鉴权与代理解析 | `gateway/images.rs`（auth overlay）+ `gateway/proxy_auth.rs` | 逐调用解析凭据、按 profile 覆盖环境代理 |
| SSE 解析 | `llm-suite-client/src/stream/sse.rs`、`codec/*/stream.rs` | ASR 流式转写（OpenAI `stream=true`）可复用事件帧切分 |
| HTTP mock | `llm-suite-client/src/http_mock.rs`（feature `mock`） | 无网络集成测试 |

## 3. 参考实现分析

五个参考仓库的定位互不重叠，按"契约 → Rust 形状 → 多厂商矩阵 → 非 OpenAI 风格 → 实时语音"排列。

### 3.1 `ref/openai-python`：唯一的权威 wire 契约

- **TTS**：`POST /v1/audio/speech`，请求体是 JSON（`input` ≤4096 字符、`model`、`voice`、`instructions`、
  `response_format ∈ {mp3,opus,aac,flac,wav,pcm}`、`speed ∈ [0.25,4.0]`、`stream_format ∈ {sse,audio}`），
  响应是**二进制音频流**，不是 JSON。`voice` 可以是内置名，也可以是 `{ "id": "voice_xxx" }`。
- **ASR**：`POST /v1/audio/transcriptions`，请求是 **multipart**（`file`、`model`、`language`、`languages`、
  `prompt`、`keywords`、`response_format`、`temperature`、`timestamp_granularities[]`、`include[]`、
  `chunking_strategy`、`stream`、`known_speaker_names[]`…）。输入容器只接受
  flac / mp3 / mp4 / mpeg / mpga / m4a / ogg / wav / webm。
- **响应形态随 `response_format` 变**：`json` / `text` / `srt` / `vtt` / `verbose_json` / `diarized_json`。
  `verbose_json` 带 `duration`、`language`、`segments[]`、`words[]`；`diarized_json` 带说话人分段。
- **用量是最关键的坑**：`Usage` 是带 `type` 判别器的联合——
  `{type:"duration", seconds}`（按音频时长计费，whisper 系）与
  `{type:"tokens", input_tokens, output_tokens, total_tokens, input_token_details:{audio_tokens,text_tokens}}`
  （按 token 计费，gpt-4o-transcribe 系）。现有 `TokenUsageStats` 只有 token 维度，无法承载前者。
- 流式：`stream=true` 时返回 SSE，事件类型 `transcript.text.delta` / `transcript.text.segment` /
  `transcript.text.done`，delta 可带 `logprobs`、`segment_id`（说话人）。

### 3.2 `ref/async-openai`：Rust 侧的形状参考

- 资源模块化：`audio/{speech,transcriptions,translations}.rs`，每个方法一个 `post_raw` / `post_form` /
  `post_form_stream`（`transcriptions.rs`）。TTS 用 `post_raw` 拿 `Bytes`，ASR 用 `post_form` 发 multipart。
- 响应类型分离：`CreateSpeechResponse { bytes }` 并提供 `save(path)`（`types/audio/sdk.rs`），
  即"二进制响应不塞进 JSON 类型体系"。
- `CreateTranscriptionRequest` 实现了到 `reqwest::multipart::Form` 的转换（`types/audio/form.rs`），
  说明 multipart 构造应该独立成一层，而不是散在 provider 方法里。
- 多种响应类型各给一个入口（`create` / `create_verbose_json` / `create_diarized_json` / `create_raw`），
  而不是用一个泛型 + 运行时分支——这对我们是个反面参考：本项目更适合"一个请求类型 + 一个枚举结果"。

### 3.3 `ref/litellm`：多厂商能力矩阵与目录约定

- 能力按目录划分：`litellm/llms/<provider>/audio_transcription/`（17 家）、`text_to_speech/`（12 家）、
  `realtime/`、`image_generation/`、`rerank/`、`embedding/`、`chat/`。**能力名与目录名一致**，
  这正是本项目"一类能力一个 crate / 一个 trait"的放大版。
- 统一入口 `litellm.transcription()` / `litellm.speech()`（`litellm/main.py:9163`、`:9654`），
  参数集固定为 OpenAI 形状，各 provider 用 `get_supported_openai_params()` 声明"我支持哪些"，
  `map_openai_params()` 做降级映射（例如 Deepgram 只声明支持 `language`）。
- Deepgram 适配（`llms/deepgram/audio_transcription/transformation.py`）展示了"非 OpenAI 协议"的标准做法：
  请求改写成 `POST /v1/listen?<query>`（raw body 而非 multipart），响应从
  `results.channels[0].alternatives[0].transcript|words` 抽取，`metadata.duration` 作为用量。
- ElevenLabs STT（`llms/elevenlabs/audio_transcription/transformation.py`）：`POST /v1/speech-to-text`，
  鉴权头是 `xi-api-key` 而非 Bearer。

### 3.4 `ref/elevenlabs-python`：非 OpenAI 风格 TTS

- 端点：`POST /v1/text-to-speech/{voice_id}`、`/stream`、`/stream/with-timestamps`。
- 参数：`model_id`、`voice_settings`（stability / similarity_boost / style / speed）、
  `output_format`（如 `mp3_44100_128`）、`optimize_streaming_latency`、`enable_logging`。
- `with-timestamps` 返回 **JSON + base64 音频 + 字符级 alignment**——说明"音频 + 时间对齐"是 TTS 的
  一等结果形态（字幕、口型、逐词高亮都依赖它），不只是字节流。

### 3.5 `ref/pipecat`：实时语音的抽象参考（阶段 4）

- `src/pipecat/services/stt_service.py` 的 `STTService` / `SegmentedSTTService` / `WebsocketSTTService`，
  `run_stt(audio) -> AsyncGenerator[Frame]`；`tts_service.py` 的 `TTSService` / `WordTTSService` /
  `WebsocketTTSService`，`run_tts(text) -> AsyncGenerator[Frame]`。
- 要点不在代码，而在**边界**：它把"帧、打断、VAD、播放时钟、上下文"这一整套实时语义放在 pipeline 层，
   provider 只实现"一段音频 → 文本"或"一句文本 → 音频帧"。
  本项目是 HTTP 客户端库，**实时语义不该进 llm-suite**，但"provider 只做最小单向转换"这条要照抄。

## 4. 差距分析

| # | 差距 | 具体表现 | 影响 |
|---|---|---|---|
| 1 | 类型层无音频能力位 | `ModelType` 无 Transcription/Speech，`InputModality` 无 Audio | 目录、profile 校验、UI 都无法区分音频模型 |
| 2 | 传输层不支持二进制响应 | `LlmCodec::parse_response(&self, body: &str, ...)` 只收文本；`LlmClient` 只有 SSE | TTS 的音频字节、ASR 的 `text`/`srt` 原始响应都进不来 |
| 3 | 无 multipart | 工作区 reqwest features 是 `json/rustls/stream/query/socks`，**没有 `multipart`** | ASR 上传无法实现 |
| 4 | 用量只有 token 口径 | `TokenPricing` / `TokenUsageStats` 全按 per-Mtok（`token/src/pricing.rs:26`） | 按秒计费（whisper）、按字符计费（TTS）记不了账 |
| 5 | 网关只编排 chat / images | `gateway/dispatch.rs` 只有 generate/stream/count_tokens，`gateway/images.rs` 是旁路 | 新增两类能力会重复一遍 images 的 profile→context 搬运 |
| 6 | 音频容器知识分散且不全 | `codec/helpers.rs` 有扩展名→mime，`openai_chat/messages.rs` 只有 wav/mp3 | ASR 需要 flac/m4a/webm/ogg 等，需要统一到一处 |
| 7 | chat 内音频输出缺失 | `MessageContent` 只有 `InputAudio`；`generation` 无 `response_modalities` / `speech_config`（`codec/generation/parse.rs:675` 只是把它们列为"不可透传的保留键"） | Gemini TTS、gpt-4o-audio 这类"chat 里出音频"的路径走不通 |

## 5. 设计

### 5.1 总体取舍

三条硬约束决定了形状：

1. **不进 `LlmCodec`**。codec 的契约是 `build_request -> reqwest::Request` + `parse_response(&str)`，是
   chat 专用形状。TTS/ASR 的请求体是 multipart 或"JSON + 二进制响应"，硬塞进 codec 会让 4 个既有 codec
   全部背上无意义的分支。因此沿用 `llm-suite-images` 的**旁路能力 crate**模式。
2. **一类能力一个 crate、一个 trait**。ASR 与 TTS 的输入、输出、计费、错误语义都不同（一个是"音频进/文本出"，
   一个是"文本进/音频出"），合成一个 crate 会得到一个两套 trait 的杂糅体；而 host 往往只需要其中一个
   （做字幕只要 ASR，做播报只要 TTS）。故拆为 `llm-suite-transcription` 与 `llm-suite-speech`。
3. **共享的只有"音频本身"**。`AudioFormat` / `AudioInput` / `AudioUsage` 放协议叶子 `llm-suite-types::audio`，
   两个能力 crate 与 message 层、token 层共用；避免为共享再造第三个 crate。

新增/改动一览：

```
crates/llm-suite-types/src/audio.rs          新增：AudioFormat / AudioInput / AudioOutput / AudioUsage
crates/llm-suite-types/src/llm/model_metadata.rs  扩：ModelType += Transcription|Speech，InputModality += Audio
crates/llm-suite-types/src/message.rs        扩：MessageContent::OutputAudio
crates/llm-suite-common/src/{http,media}.rs  扩：content-type 嗅探；新增 read_audio 与 multipart 编码
crates/llm-suite-transcription/              新增能力 crate（ASR）
crates/llm-suite-speech/                     新增能力 crate（TTS）
crates/llm-suite-gateway/src/gateway/media.rs     新增：profile -> 媒体 endpoint 的共用搬运
crates/llm-suite-gateway/src/gateway/transcription.rs  新增网关入口
crates/llm-suite-gateway/src/gateway/speech.rs         新增网关入口
crates/llm-suite-token/src/{pricing,usage}.rs 扩：时长 / 字符计价与用量
```

### 5.2 类型层：`llm-suite-types::audio`

```rust
pub enum AudioFormat { Wav, Mp3, M4a, Mp4, Mpeg, Mpga, Flac, Ogg, Webm, Aac, Opus, Pcm }
impl AudioFormat {
    pub fn extension(&self) -> &'static str;      // "wav" / "mp3" / ...
    pub fn media_type(&self) -> &'static str;     // "audio/wav" / "audio/mpeg" / ...
    pub fn from_extension(s: &str) -> Option<Self>;
    pub fn from_media_type(s: &str) -> Option<Self>;
    pub fn sniff(bytes: &[u8]) -> Option<Self>;   // RIFF/ID3/fLaC/OggS/ftyp 魔术字节
}
```

- `sniff` 只做头部识别，识别不出时返回 `None` 由调用方要求显式 `format`——不猜、不默认成 mp3。
- 既有 `codec::helpers` 的扩展名映射改为调用 `AudioFormat`，消除第 4 节差距 6。

```rust
/// 待发送的音频。来源与字节分离：构造时不读文件，发送前才解析。
pub enum AudioSource { Bytes(Vec<u8>), Path(String), Url(String), FileId(String) }

pub struct AudioInput {
    pub source: AudioSource,
    pub format: AudioFormat,
    pub filename: Option<String>,   // multipart 的 filename，缺省用 "{sha-ish}.{ext}"
}
impl AudioInput {
    pub fn bytes(bytes: impl Into<Vec<u8>>, format: AudioFormat) -> Self;
    pub fn path(path: impl Into<String>, format: AudioFormat) -> Self;
    pub fn with_filename(mut self, name: impl Into<String>) -> Self;
}

/// 合成结果。/ 转写结果里的"音频 + 对齐"共用它。
pub struct AudioOutput {
    pub bytes: Vec<u8>,
    pub format: AudioFormat,
    pub duration_secs: Option<f32>,
    pub alignment: Option<AudioAlignment>,  // 字符级/词级时间戳
}
/// 时间对齐：`unit` 是字符或词，`start`/`end` 为秒。
pub struct AudioAlignment { pub units: Vec<AlignedUnit> }
pub struct AlignedUnit { pub text: String, pub start_secs: f32, pub end_secs: f32 }
```

`AudioInput` 只存来源、不读文件——`llm-suite-types` 是零依赖叶子（`Cargo.toml` 仅 serde/chrono/uuid），
不能引入 `tokio::fs`。真正的解析放在 `llm-suite-common`（已有 `tokio` 依赖）：

```rust
/// 读取并校验音频：空文件、读失败、字节与声明格式不符都返回错误。
pub async fn read_audio(input: &AudioInput) -> Result<Vec<u8>, AudioIoError>;
```

```rust
/// 用量是"按 token / 按时长 / 按字符"的判别联合，不做强行归一。
pub enum AudioUsage {
    Tokens { input_tokens: u32, output_tokens: u32, total_tokens: u32,
             audio_tokens: Option<u32>, text_tokens: Option<u32> },
    Duration { seconds: f32 },
    Characters { count: u32 },
}
```

理由：OpenAI 自己就是 `type` 判别联合；litellm 的代价核算也分 `duration` 与 token 两条路。
强行折算（例如"1 秒 ≈ 25 token"）会把账单算错，且无法回头。

`ModelType` 扩两个变体（`#[serde(rename_all="snake_case")]` 后是 `transcription` / `speech`），
`InputModality` 加 `Audio`；`ModelMetadata::supports_audio()` 与 `supports_image()` 对称。
这是**纯增量**改动：老配置里没有这些值，反序列化不受影响；两个枚举目前只在
`crates/llm-suite-config/src/catalog.rs` 的测试构造处被引用（无穷尽 `match`），
新增变体不会打断任何分支逻辑。

### 5.3 ASR：`llm-suite-transcription`

```
crates/llm-suite-transcription/
  Cargo.toml
  src/
    lib.rs
    config.rs        # TranscriptionConfig + 预设
    error.rs         # pub type TranscriptionError = llm_suite_common::ProviderError;
    types.rs         # TranscriptionRequest / TranscriptionResult / Segment / Word / Speaker
    provider.rs      # TranscriptionProvider trait
    openai_compatible.rs   # OpenAI / Groq / Azure / 本地 whisper server
    deepgram.rs      # /v1/listen（raw body + query 参数）
    elevenlabs.rs    # /v1/speech-to-text（xi-api-key）
    stream.rs        # SSE 增量转写事件
    mock.rs          # feature = "mock"
  tests/
    mock_integration.rs
```

请求与结果（一个请求类型 + 一个结果类型，不给每种 response_format 开一个入口）：

```rust
pub struct TranscriptionRequest {
    pub audio: AudioInput,
    pub model: Option<String>,                 // 缺省用 config.model
    pub language: Option<String>,              // ISO-639-1
    pub prompt: Option<String>,
    pub temperature: Option<f32>,
    pub timestamps: TimestampGranularity,      // None | Word | Segment
    pub diarization: bool,                     // 说话人分离
    pub format: TranscriptFormat,              // Json | Text | Srt | Vtt | VerboseJson
}

pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub duration_secs: Option<f32>,
    pub segments: Vec<TranscriptionSegment>,   // start/end/text/avg_logprob/no_speech_prob
    pub words: Vec<TranscriptionWord>,         // start/end/word
    pub speakers: Vec<SpeakerSegment>,
    pub usage: AudioUsage,
    /// 非 JSON 响应（text/srt/vtt）原样保留，避免解析器丢信息。
    pub raw: Option<String>,
}
```

```rust
#[async_trait]
pub trait TranscriptionProvider: Send + Sync {
    async fn transcribe(&self, request: &TranscriptionRequest) -> Result<TranscriptionResult>;
    /// 默认返回 Unsupported，由支持 SSE 的 provider 覆写。
    async fn transcribe_stream(&self, request: &TranscriptionRequest)
        -> Result<TranscriptionStream> { Err(...) }
    fn model_name(&self) -> &str;
    fn protocol_name(&self) -> &'static str;
}
```

`TranscriptFormat` 与 wire 的 `response_format` 映射：`VerboseJson -> "verbose_json"`、`Json -> "json"`、
`Text -> "text"`、`Srt -> "srt"`、`Vtt -> "vtt"`；diarization 需要 `diarized_json` 时由 provider 强制升级并
在结果里填 `speakers`。**不支持的能力必须在发送前失败**（例如 Deepgram 不支持 srt），沿用 decision crate
"协议不支持的类型在发送前报 `InvalidRequest`"的约定。

`OpenAiCompatibleTranscriptionProvider` 的 multipart 字段顺序固定（便于 mock 断言）：
`file` → `model` → `response_format` → `language` → `prompt` → `temperature` →
`timestamp_granularities[]` → `stream`。Azure 复用同一 provider，差异只在
`TranscriptionConfig::azure()` 给出的完整 URL（`/openai/deployments/{d}/audio/transcriptions?api-version=`）
与 `api-key` 头——与 `EmbeddingConfig::azure` 的处理方式保持一致（不给 Azure 写第二个 provider）。

### 5.4 TTS：`llm-suite-speech`

```
crates/llm-suite-speech/
  src/{lib,config,error,types,provider,openai_compatible,elevenlabs,stream,mock}.rs
  tests/mock_integration.rs
```

```rust
pub struct SpeechRequest {
    pub text: String,                 // 上限由 provider 校验（OpenAI 4096 字符）
    pub model: Option<String>,
    pub voice: Voice,                 // Named(String) | Id(String)
    pub format: AudioFormat,          // 缺省 mp3
    pub speed: Option<f32>,           // 0.25..=4.0
    pub instructions: Option<String>, // 语气/情绪提示（gpt-4o-mini-tts）
    pub timestamps: bool,             // 需要字符级对齐时置 true
}

#[async_trait]
pub trait SpeechProvider: Send + Sync {
    async fn synthesize(&self, request: &SpeechRequest) -> Result<AudioOutput>;
    async fn synthesize_stream(&self, request: &SpeechRequest) -> Result<AudioChunkStream> { Err(...) }
    fn model_name(&self) -> &str;
    fn supported_formats(&self) -> &'static [AudioFormat];
}
```

关键实现点：

- **二进制响应**：`response.bytes().await` 直接收，**不经过 serde**；校验 `Content-Type` 与请求的
  `format` 是否自洽（不一致时报 `Decode`，而不是把 mp3 当 wav 交出去）。空 body 报 `Decode`。
- **流式**：`response.bytes_stream()`（reqwest `stream` feature 已开）产出 `AudioChunkStream`，
  元素是 `Bytes`；`stream_format=sse` 时改走 SSE，把 `speech.audio.delta` 的 base64 解码成字节，
  并在 `speech.audio.done` 收尾时把 `usage`（input/output/total tokens）填进结果——
  TTS 也可能按 token 计费（`gpt-4o-mini-tts` 走 `tokens` 分支，ElevenLabs 按字符）。
  两条路径对调用方是同一个 trait 方法，由 provider 依 config 选择，不暴露给上层。
- **长文本分片**：`text` 超限时由调用方决定是否切分（库内只做校验并报 `InvalidRequest`），
  因为切分点会影响韵律；网关不擅自切。
- **对齐**：`timestamps=true` 时，OpenAI 侧仍返回纯音频（不支持），ElevenLabs 侧走
  `/stream/with-timestamps` 并填 `AudioAlignment`；不支持时返回 `InvalidRequest` 而非静默忽略。

### 5.5 传输细节

| 场景 | 做法 | 备注 |
|---|---|---|
| ASR 上传 | `reqwest::multipart::Form`（需在能力 crate 的 `Cargo.toml` 里 `features = ["multipart"]`） | 工作区 reqwest 未开 multipart，**必须显式加**，且只加在需要的两个 crate 上，不影响其它 crate 的构建 |
| 大文件 | 超过常量阈值（8 MiB）时改用 `Body::wrap_stream` + `tokio::fs::File` 流式上传 | 避免把整段音频读进内存；阈值先用常量，等有真实诉求再提为配置项 |
| TTS 响应 | `bytes()` / `bytes_stream()` | 不进 `LlmCodec` |
| ASR 流式 | SSE（复用 `llm-suite-client` 的事件帧切分逻辑，或能力 crate 内自带极简解析） | 事件名 `transcript.text.*` |
| 错误映射 | 复用 `ProviderError`：非 2xx → `Provider{status,message,retry_after_ms}` | 与 embedding/images 完全一致 |

### 5.6 网关接入

沿用 images 的"每次调用现构造 provider"模式（不缓存客户端），新增两个入口：

```rust
impl LlmGateway {
    pub async fn transcribe(&self, profile_id: &str, req: &TranscriptionRequest)
        -> LlmResult<TranscriptionResult>;
    pub async fn synthesize(&self, profile_id: &str, req: &SpeechRequest)
        -> LlmResult<AudioOutput>;
}
```

同时**必须做一次小重构**：`gateway/images.rs` 里"effective profile → endpoint context"的那 60 行
（auth overlay、代理接管、timeout、proxy/no_proxy、transport knobs、identity 头、custom_headers、
query_params、`join_*_url`）抽到 `gateway/media.rs`，用结构体承载：

```rust
pub struct MediaEndpoint {
    pub base_url: String, pub api_key: Option<String>, pub model: String,
    pub timeout_secs: u64, pub proxy: Option<String>, pub no_proxy: Vec<String>,
    pub headers: HashMap<String, String>, pub query_params: HashMap<String, String>,
    pub connect_timeout_secs: Option<u64>, pub danger_accept_invalid_certs: Option<bool>,
}
pub async fn resolve_media_endpoint(gateway: &LlmGateway, profile_id: &str,
                                    kind: MediaKind) -> LlmResult<MediaEndpoint>;
```

`MediaKind::{Images, Transcription, Speech}` 决定 URL 后缀（`images/generations`、`audio/transcriptions`、
`audio/speech`）。这样三个能力共用一份 profile 解析，避免第三份复制粘贴——这是本次改动里唯一触碰既有代码
的实质性重构，风险集中在 `images` 的回归测试上（已有 `gateway/images.rs` 单测覆盖，直接复用）。

### 5.7 用量与计费

分两步，先易后难：

1. **能力层**：`TranscriptionResult.usage` / TTS 返回的 `AudioUsage`，能力 crate 内自足，网关透传。
2. **账本层**：`TokenUsageStats` 增加可选字段 `audio_input_seconds: Option<f32>`、
   `audio_output_characters: Option<u32>`；`TokenPricing` 增加
   `audio_input_per_second: Option<f64>`、`audio_output_per_million_chars: Option<f64>`。
   `NormalizedUsage` 与 `LlmUsageReport` 相应扩展，全部 `Option`，老数据与老代码零影响。

不建议把音频用量折算成 token 塞进 `input_tokens`：`pricing.rs` 的 `rates_for()` 按输入 token 选档，
塞进去会同时污染分档与缓存口径。

### 5.8 配置与预设

`TranscriptionConfig` / `SpeechConfig` 字段与 `ImagesContext` 对齐（`base_url` 为**完整 endpoint**、
`api_key` 可选、`timeout_secs`、`proxy`、`no_proxy`、`headers`、`query_params`、
`connect_timeout_secs`、`danger_accept_invalid_certs`），`validate()` 规则同样只查非空与 URL 可解析。

预设（端点均为完整 URL，provider 内部不再拼路径）：

| 预设 | ASR | TTS |
|---|---|---|
| `openai(api_key, model)` | `https://api.openai.com/v1/audio/transcriptions` | `https://api.openai.com/v1/audio/speech` |
| `azure(url, api_key, model)` | 用户给 deployment URL + `api-version`；`api-key` 头 | 同上 |
| `groq(api_key, model)` | `https://api.groq.com/openai/v1/audio/transcriptions` | `https://api.groq.com/openai/v1/audio/speech`（`playai-tts` 系） |
| `deepgram(api_key, model)` | `https://api.deepgram.com/v1/listen` | — |
| `elevenlabs(api_key, model)` | `https://api.elevenlabs.io/v1/speech-to-text` | `https://api.elevenlabs.io/v1/text-to-speech/{voice_id}`（voice 在请求里，预设给出 base） |
| `local(url, model)` | 自建 whisper.cpp / faster-whisper-server 的 OpenAI 兼容端点 | openedai-speech / Kokoro-FastAPI 等 |

`local` 预设是重点：只要对端兼容 OpenAI 形状，本项目就能直接吃下本地模型，不需要为每个推理框架写适配。

### 5.9 chat 内的音频输出（与 5.3/5.4 的关系）

有些"TTS"并不是 `/audio/speech`，而是 chat 的一种模态（Gemini 的 `responseModalities:["AUDIO"]` +
`speechConfig`，OpenAI 的 audio 输出模型）。目前 `generation` 参数里没有这两个字段，
`codec/generation/parse.rs:675` 反而把它们列为"不可透传的保留键"，等于**当前会被静默丢弃**。

处理方式（阶段 3，独立于 5.3/5.4）：

- `LlmGenerationParams` 增加 `response_modalities: Option<Vec<Modality>>` 与
  `speech_config: Option<SpeechConfig>`（`voice`、`language`、`speed`）；
- `MessageContent` 增加 `OutputAudio { audio: OutputAudioContent { data /*base64*/, format, transcript } }`；
- codec 侧：Gemini native 把 `inlineData` 的音频 part 解析成 `OutputAudio`，
  OpenAI Chat 解析 `message.audio.data`；不支持音频输出的 codec 按既有 `withheld_media_note` 风格处理；
- 目录侧给这类模型标 `InputModality::Audio` + `ModelType::Chat`。

这条路径的成本主要在 4 个 codec 的响应解析与 `merge`/`validate` 逻辑，故排在 ASR/TTS 之后。

### 5.10 实时语音（阶段 4，只定边界）

双向流式（OpenAI Realtime、Deepgram live、ElevenLabs WS）需要 WebSocket，而当前工作区只有
`eventsource-stream`（SSE），没有 WS 依赖。结论：

- **不放进本方案的前三个阶段**。ASR/TTS 先做"请求-响应 + 单向 HTTP 流"，这已覆盖字幕、播报、
  批量转写等绝大多数需求。
- 真要做得单独立项：新增 `llm-suite-realtime`（feature `websocket`，依赖 `tokio-tungstenite`），
  trait 形状参考 `pipecat` 的 `WebsocketSTTService` / `WebsocketTTSService`（收发帧 + keepalive），
  但**不引入它的 Frame / Pipeline / 打断语义**——那是 host（agent 运行时）的职责。
- 若 host 现在就要双向语音，建议它在自己侧用 pipecat 级别的编排，只把"单段转写/单句合成"回落到本库。

### 5.11 模型发现与目录

- `/models` 列表里通常没有音频模型，且 Deepgram/ElevenLabs 的路径完全不同 → **不做网络发现**，
  靠 profile 显式配置。
- 目录条目只需能表达 `model_type` 与 `input_modalities`，`apply_catalog_metadata` 不新增填充逻辑
  （音频模型没有 context window 概念，填了反而是噪声）。
- `discovery` 的 `filter_models` 系列保持不变。

## 6. 与现有 crate 的集成

| 改动点 | 内容 |
|---|---|
| `Cargo.toml`（workspace） | `members` 加两个 crate；`[workspace.dependencies]` 加两行（版本 0.2.0 同步） |
| `llm-suite-types` | 新增 `audio` 模块；扩 `ModelType` / `InputModality` / `MessageContent` |
| `llm-suite-codec` | 仅当 5.9 落地时才改（`generation` 参数 + 响应解析 + helpers 复用 `AudioFormat`） |
| `llm-suite-common` | `http.rs` 增加内容类型嗅探纯函数；新增 `media.rs` 提供 `read_audio` 与 multipart part 组装（不引入 reqwest 类型，保持零客户端依赖） |
| `llm-suite-token` | 5.7 的账本扩展 |
| `llm-suite-gateway` | 新增 3 个模块，`gateway.rs` 挂 `mod`；`Cargo.toml` 加两个依赖 |
| `README.md` / `README_zh.md` | crate 表格加两行，顺手修正"12 个 crate"与 `llm-suite-chat-basic` 的历史漂移 |
| host（wf-agent） | 与 embedding/rerank 一致的构造方式；弹性包装仍用 `llm-suite-client::Resilience` |

依赖方向不出现环：`types`（叶子）← `common`/`transcription`/`speech` ← `gateway`。

## 7. 测试策略

| 层 | 用例 |
|---|---|
| 类型 | `AudioFormat` 的扩展名/mime/魔术字节互转；未知格式返回 `None` 不猜；`common::read_audio` 对空文件、缺失文件、字节与声明格式不符的报错 |
| 配置 | `validate()` 拒绝空 URL / 非法 URL / 空 model；每个预设的端点与 `api-version`/`xi-api-key` 差异 |
| ASR 编码 | multipart 字段名、顺序与 `timestamp_granularities[]` 的重复键；streaming 时 `stream=true` |
| ASR 解析 | `json` / `text` / `srt` / `vtt` / `verbose_json` / `diarized_json` 六种响应；`usage.type=duration` 与 `tokens` 两分支；缺字段→`Decode` |
| ASR 流式 | `transcript.text.delta` / `.segment` / `.done` 事件序列；畸形事件不 panic |
| TTS | 二进制响应按请求 format 校验；`Content-Type` 不符报 `Decode`；空 body 报 `Decode`；`speed` 越界报 `InvalidRequest`；4096 字符上限 |
| TTS 流式 | `bytes_stream` 分片拼接；`speech.audio.delta` 的 base64 解码 |
| 网关 | 未知 profile → `ProfileNotFound`；profile 无 `base_url` → `ConfigError`；空文本/空音频在查 profile 前失败；auth overlay 生效；`media.rs` 抽离后 images 老单测全绿 |
| 错误映射 | 非 2xx → `ProviderError::Provider`，`Retry-After` 解析；`is_retryable` / `is_network_failure` 分类正确 |
| 集成（无网络） | 复用 `llm-suite-client/src/http_mock.rs`；**需要扩展**：`MockResponse` 增加 `Binary { status, content_type, body: Vec<u8> }`（当前只有 Json/Sse/Delayed），`MockRequest` 增加原始字节访问（当前 `body: String` 是 lossy，无法断言上传的音频字节） |
| 不做 | 真实网络测试（沿用 decision 方案的约定） |

## 8. 实施顺序

1. `llm-suite-types::audio` + `ModelType`/`InputModality` 扩展 + `common` 的嗅探与读取（无外部依赖，可先行）。
2. `llm-suite-speech`：config → provider trait → OpenAI 兼容 provider（二进制响应）→ mock → 单测。
   先做 TTS 是因为它的链路最短（JSON 进、字节出），能最快验证"旁路能力 + 二进制响应"这条主干。
3. `llm-suite-transcription`：config → trait → OpenAI 兼容 provider（multipart + 六种响应）→ Deepgram
   → ElevenLabs → SSE 流式 → mock → 单测。
4. 网关：抽 `media.rs`（**先重构、跑通 images 回归**）→ 接入 `synthesize` / `transcribe`。
5. `llm-suite-token` 的音频用量与计价。
6. README 双语文档 + crate 表格修正 + `docs/plan` 归档。
7. （阶段 3）chat 内音频输出：`generation` 参数 + `OutputAudio` + Gemini/OpenAI codec。
8. （阶段 4，独立立项）WebSocket 实时语音。

## 9. 风险与开放问题

| 风险 | 说明与对策 |
|---|---|
| 计费口径 | "按秒"（whisper）与"按 token 且区分 audio/text token"（gpt-4o-transcribe）与"按字符"（多家 TTS）三种并存。**不折算**，用 `AudioUsage` 联合承载；账本用可选字段扩展 |
| 长音频 | 单请求上限（OpenAI 25 MB）、超时需远大于 chat（建议默认 120 s，按 `duration` 预估）。大文件走流式上传 |
| 长文本 TTS | 4096 字符上限与切分点影响韵律：库内只校验不切分，切分策略留给调用方 |
| 格式兼容矩阵 | OpenAI ASR 只收 9 种容器，TTS 只出 6 种；provider 必须在发送前拒绝而非让服务端 400 |
| reqwest features | 加 `multipart` 会把该 feature 编进二进制；只在两个能力 crate 上开，不做 workspace 级默认 |
| `media.rs` 重构 | 触碰既有 images 路径。做法是"先加新函数、让 images 切换到新函数、删旧代码"，每一步都跑既有单测 |
| 二进制与 SSE 混用 | TTS 的 `stream_format=sse` 与 `audio` 语义不同（前者事件包 base64，后者裸字节），provider 内部分支，上层只见 `AudioChunkStream` |
| 中文厂商覆盖 | 阿里 DashScope、火山引擎、讯飞、腾讯云的音频接口都不是 OpenAI 形状。先靠 `local` 预设 + OpenAI 兼容层覆盖自建/开源（FunASR、CosyVoice 的 OpenAI 兼容服务），专有协议等有真实需求再逐个加 provider |
| 与 chat 的边界 | "音频进 chat 出文本"已有能力（`InputAudio`），与"专用 ASR"重叠。约定：需要时间戳/说话人/多格式输出走 ASR crate；只需模型听懂一段音频走 chat |

## 附录 A：参考项目索引（`ref/`，本地未跟踪）

| 目录 | 上游 | commit | 体积 | 用途 |
|---|---|---|---|---|
| `ref/openai-python` | openai/openai-python | `cdf455a` | 34 MB | 权威 wire 契约：音频端点字段、`response_format` 六态、`usage` 判别联合、SSE 事件名 |
| `ref/async-openai` | 64bit/async-openai | `a3d85ad` | 51 MB | Rust 侧形状：`audio/{speech,transcriptions}`、`post_raw`/`post_form`、`multipart::Form` 转换、二进制响应类型 |
| `ref/litellm` | BerriAI/litellm | `4ecf8d5` | 236 MB | 多厂商矩阵与目录约定：17 家 `audio_transcription/`、12 家 `text_to_speech/`、`get_supported_openai_params` 降级映射 |
| `ref/elevenlabs-python` | elevenlabs/elevenlabs-python | `b3888d9` | 28 MB | 非 OpenAI 风格 TTS：`voice_settings`、`output_format`、`/stream/with-timestamps` |
| `ref/pipecat` | pipecat-ai/pipecat | `a0d2766` | 41 MB | 实时语音服务抽象与边界（阶段 4） |

`ref/` 中的 `litellm` 与 `pipecat` 采用 `--filter=blob:none --sparse` 检出，只取实现目录，
必要时用 `git sparse-checkout set <path>` 扩取。该目录已通过 `.git/info/exclude` 本地忽略
（不修改受版本控制的 `.gitignore`），`git status` 保持干净。

另可参考但未克隆：`deepgram/deepgram-python-sdk`（live WS 细节）、`Azure-Samples/cognitive-services-speech-sdk`
（Azure 语音专有协议）、`openai/whisper`、`SYSTRAN/faster-whisper`、`modelscope/FunASR`
（本地推理端点，走 `local` 预设即可）。

## 附录 B：端点与鉴权矩阵

| 能力 | 厂商 | 方法与路径 | 请求体 | 鉴权 | 响应 |
|---|---|---|---|---|---|
| ASR | OpenAI / Groq / 本地兼容 | `POST /v1/audio/transcriptions` | multipart | `Authorization: Bearer` | JSON / text / srt / vtt / verbose_json / diarized_json（或 SSE） |
| ASR | Azure OpenAI | `POST /openai/deployments/{d}/audio/transcriptions?api-version=` | multipart | `api-key` 头 | 同上（无 diarized_json） |
| ASR | Deepgram | `POST /v1/listen?...` | raw audio bytes | `Authorization: Token` | `results.channels[].alternatives[]` + `metadata` |
| ASR | ElevenLabs | `POST /v1/speech-to-text` | multipart | `xi-api-key` | JSON（text + words） |
| TTS | OpenAI / 本地兼容 | `POST /v1/audio/speech` | JSON | `Authorization: Bearer` | 二进制音频（或 SSE base64 事件） |
| TTS | Azure OpenAI | `POST /openai/deployments/{d}/audio/speech?api-version=` | JSON | `api-key` 头 | 二进制音频 |
| TTS | ElevenLabs | `POST /v1/text-to-speech/{voice_id}?output_format=` | JSON | `xi-api-key` | 二进制音频 / chunked / JSON+base64（with-timestamps） |

## 附录 C：实施结果（本次落地）

按第 8 节顺序完成阶段 1–4（阶段 8 的 WebSocket 实时语音仍未做）。`cargo test --workspace`
893 项全绿，新增测试 60 余项；`cargo clippy --workspace --all-targets` 未引入新告警
（存量为 `llm-suite-message` / `llm-suite-client` / `llm-suite-auth` / `gateway/probe.rs` 的旧告警）。

| 阶段 | 落地内容 | 关键文件 |
|---|---|---|
| 1 | 音频协议叶子（12 种容器、`sniff` 嗅探、`AudioInput`/`AudioOutput`/`AudioUsage`/`AudioAlignment`）、`ModelType::{Transcription,Speech}`、`InputModality::Audio`、音频计价字段 | `llm-suite-types/src/audio.rs`、`llm/model_metadata.rs`、`llm/usage.rs` |
| 1 | 音频读取与校验、手写 multipart 编码器、`provider_error_from_response` | `llm-suite-common/src/media.rs`、`src/http.rs` |
| 2 | TTS crate：OpenAI 兼容 + ElevenLabs，`AudioChunkStream`（裸字节 / SSE base64），`SpeechBody` 校验 | `llm-suite-speech/`（38 测试） |
| 2 | ASR crate：OpenAI 兼容 + Deepgram + ElevenLabs，五种响应格式解析、`TranscriptStream`、词级时间戳与说话人 | `llm-suite-transcription/`（47 测试） |
| 2 | 网关：`media.rs`（`MediaKind`/`MediaEndpoint`，协议提示复用 `LlmFormat::Custom`）、`synthesize`/`transcribe` 编排、images 切到新入口 | `llm-suite-gateway/src/gateway/{media,speech,transcription,images}.rs` |
| 2 | 测试设施：`MockResponse::Binary`/`WithHeaders`、`MockRequest::{headers,raw_body}` | `llm-suite-client/src/http_mock.rs` |
| 3 | chat 内音频输出：`response_modalities`/`speech_config`、`MessageContent::OutputAudio`、Gemini `speechConfig`、OpenAI `modalities`+`audio.voice`、响应解析（Chat `message.audio`、Responses `output_audio`、Gemini `inlineData`） | `llm-suite-types/src/{message,llm/generation}.rs`、`llm-suite-codec/src/generation/emit.rs`、`codecs/*` |
| 5 | 音频用量与计价：`compute_audio_cost`（按秒 / 按百万字符），缓存节省只比较 token 部分 | `llm-suite-token/src/{pricing,usage,count}.rs` |
| 6 | 双语文档：crate 表格补齐至 18 行、修正 `llm-suite-chat-basic` 历史残留、说明音频能力为何绕过 codec | `README.md`、`README_zh.md` |

已知限制：

- ~~**chat 内音频的流式**~~：**已实现（R3）**。新增 `MessageStreamEvent::Audio`，OpenAI Chat 的
  `delta.audio` 与 Responses 的 `response.output_audio.delta` 会被解析为音频分片事件；默认不把分片
  拼进 `FinalMessage`（累积器 `assemble_audio` 开关）。Gemini 仍走 `NativeBlock`，理由见
  `audio-streaming-gaps.md` §2.5。
- ~~**大文件流式上传**~~：**已实现（R4）**。`common::media::StreamingMultipart` / `StreamingAudio`
  对超过 8 MiB 的路径音源用 `Body::wrap_stream` 有界读取，字节布局与内存版逐字节一致；小文件与
  内联字节不变。三个 ASR provider 均已接入。
- ~~**WebSocket 实时语音**（阶段 8）~~：**已实现（R2）**。`llm-suite-realtime` 在 R1 抽出的
  `llm-suite-socket` 之上提供实时转写、流式合成与全双工会话，覆盖 OpenAI Realtime、Deepgram、ElevenLabs
  与 Gemini Live。

实施记录：上述三项的设计分别见 `audio-streaming-gaps.md`（R3/R4）与 `realtime-voice.md`（R2）；
R1 的 socket 泛化见 `ws-transport-generalization.md`。任务全貌与优先级见 `remaining-work.md`。

