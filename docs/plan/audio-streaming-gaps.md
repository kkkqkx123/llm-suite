# 音频流式缺口补齐方案（R3 / R4）

## 1. 定位

`asr-tts.md` 附录 C 的已知限制里有两条与"流"有关、且与实时语音无关的独立缺口：

1. **chat 内音频的流式**：`MessageStreamEvent` 没有音频变体，OpenAI Chat 的 `delta.audio` 与
   Responses 的 `response.output_audio.delta` 至今没有被组装；需要边生成边播放时只能退回非流式，
   或改用 TTS crate。
2. **大文件流式上传**：`read_audio` 仍把整个文件读进内存，`asr-tts.md` §5.5 的
   `Body::wrap_stream` 方案被显式延后。

两项互相独立，也与 R1/R2（WS 泛化、实时语音）无依赖关系，可以并行推进。放在同一份文档里是因为
它们的成本都在同一量级（各约 200–300 行改动 + 测试），且都触碰"音频字节如何穿过既有抽象"这一件事。

## 2. chat 内音频的流式（R3）

### 2.1 现状

| 环节 | 现状 | 位置 |
|---|---|---|
| 事件枚举 | 18 个变体，无音频 | `types/src/llm/message_stream_events.rs:30-48` |
| 非流式响应 | 已能解析音频：Chat `message.audio`、Responses `output_audio`、Gemini `inlineData` | `codecs/*/response.rs` |
| 消息模型 | `MessageContent::OutputAudio { audio: OutputAudioContent { data: base64, format, transcript } }` | `types/src/message.rs:370` |
| Chat 流解析 | 只处理 `delta.content` / `reasoning_content` / `refusal` / `tool_calls` | `codecs/openai_chat/stream.rs:46-81` |
| Responses 流解析 | 处理 `response.created`/`output_item.*`/`output_text.delta`/`reasoning_*`/`function_call_arguments.*`/`failed`/`completed`；**无 `output_audio.*`** | `codecs/openai_response/stream.rs:33-245` |
| Gemini 流 | `inlineData` 音频以 `NativeBlock { kind: "output_audio" }` 透传 | `codecs/gemini_native/stream.rs:71` |
| 累积器 | 只累积文本/推理/工具调用/用量，`content_blocks` 仅由非流式路径填充 | `client/src/stream/accumulator.rs:33-49` |
| token 计量 | `OutputAudio` 按 `transcript` 估算文本量 | `token/src/count.rs:65` |

也就是说：**非流式链路的音频是完整的，断的只有"流式增量"这一段**。这决定了改动的形状——
不需要新的数据模型，只需要把增量接进既有模型。

### 2.2 差距

| # | 差距 | 后果 |
|---|---|---|
| 1 | 没有音频增量事件 | host 无法在生成过程中播放；只能等 `FinalMessage` |
| 2 | `MessageStreamEventType` 也缺位（虽然目前只定义未使用，但它是给 host 做事件路由的公共枚举） | 加变体必须同时加，否则枚举与结构体不同步 |
| 3 | 累积器不认识音频 | 即使 codec 发了事件，也会落到"未知变体"分支（`push` 的穷尽 match 会编译失败——这反而是好事，编译器会强制处理） |
| 4 | 无"是否把音频拼进 `FinalMessage`"的策略 | 一段 30 秒语音约 5–10 MB base64；默认拼接会让每个流式回合常驻几十 MB |

### 2.3 设计

**新事件**（复用既有 `OutputAudioContent` 的字段形态，保持 base64 + 字符串格式名，
不引入 `bytes`/`base64` 依赖到 `llm-suite-types`）：

```rust
MessageStreamEvent::Audio(MessageStreamAudio),

pub struct MessageStreamAudio {
    /// Base64 分片。分片边界由协议决定，与音频帧不是一一对应。
    pub data: String,
    /// 容器/编码名（`pcm`、`wav`、`mp3`…）。
    pub format: String,
    /// 该分片所属的输出项；跨分片稳定，供 host 分组。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    /// 输出项序号（Responses 的 `output_index`；Chat 无此概念时为 0）。
    #[serde(default)]
    pub output_index: u32,
    /// 与该分片对齐的文本（Responses 的 `output_audio_transcript.delta` 会先到或后到，
    /// 单独作为一个 `Text` 事件发出，不塞进这里）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
}
```

**codec 侧改动**（两处解析 + 一处不变）：

| 协议 | 帧 | 映射 |
|---|---|---|
| OpenAI Chat | `choices[].delta.audio: { id, data, transcript }` | `Audio { data, format: "pcm", item_id: id, transcript }`；`format` 固定 `pcm`（Chat 的 audio delta 就是 PCM16） |
| OpenAI Responses | `response.output_audio.delta { delta, item_id, output_index }` | `Audio { data: delta, format: "pcm", item_id, output_index }` |
| OpenAI Responses | `response.output_audio_transcript.delta { delta }` | 仍走 `Text`（文本是文本，不因为来源是语音就换事件） |
| Gemini native | `inlineData` 音频 part | **不改**，继续 `NativeBlock { kind: "output_audio" }`，理由见 §2.5 |

**累积器策略**：新增 `AudioAssembler` 开关，默认关。

```rust
pub struct AccumulatorOptions {
    /// 把流式音频分片拼进 `FinalMessage` 的 `OutputAudio` 块。
    /// 默认 false：一轮 30 秒语音是 5–10 MB base64，常驻没有收益——
    /// 需要完整音频的调用方本来就不该用流式。
    pub assemble_audio: bool,
}
```

- `assemble_audio = false`（默认）：`Audio` 事件一律 `Forwarded`，不进入 `content_blocks`；
  `usage` 里的输出 token 由协议上报，不依赖拼接。
- `assemble_audio = true`：分片按 `item_id` 累加，`Finalized` 时产出一个
  `MessageContent::OutputAudio`，`transcript` 取同名文本的最终快照。

`MessageAccumulator::push` 是穷尽 match，加变体后编译器会指出所有需要处理的分支，这正好把
"忘记处理"变成编译错误。

**死循环检测**：`DeadLoopDetector` 只看文本增量；`Audio` 事件不进检测（语音回复本来就是重复字节，
会被误判）。

**token 计量**：不改 `count.rs`。流式路径下没有 `OutputAudio` 块可数，但 Responses/Chat 的
流末都会给 `usage`（含 `output_tokens_details.audio_tokens`），走既有 usage 路径。只有在
`assemble_audio = true` 且协议没给 usage 时，才用 `transcript` 估算——与现状一致。

### 2.4 网关与 host

零改动：`generate_stream` 原样把事件透传给 host。host 若只想播放，匹配 `Audio` 即可；
若只想显示文本，忽略它。**这是加事件而不改语义的好处**。

### 2.5 为什么不顺手统一 Gemini

Gemini 的原生流把音频作为 `parts[].inlineData` 与文本、思维链混在同一帧里，`NativeBlock` 的定位
就是"原样转发协议原生块"。把它改写成 `Audio` 会带来两个具体代价：

1. 现有 host 若按 `NativeBlock { kind: "output_audio" }` 做播放，会被打断（`asr-tts.md` 附录 C
   明确记录了当前行为）；
2. Gemini 的 `inlineData` 不区分"音频分片"与"完整音频"，改成 `Audio` 后要引入"何时算一帧"的判断，
   而协议并不提供这个信息。

结论：`Audio` 是"协议把音频作为独立 delta 事件"的两家的规范形态；Gemini 走原生块等价物。
host 若要统一，在自身做一次 `NativeBlock -> Audio` 的转换（10 行），而不是让库猜。
这与 `ToolCallState::assemble` 的处理原则一致：**不为统一而改共享的既有行为**。

### 2.6 测试

- 契约：两条 fixture（Chat `delta.audio`、Responses `output_audio.delta`）经
  `parse_stream_chunk_events` 产出 `Audio`，`data`/`item_id`/`output_index` 正确。
- 顺序：文本 delta 与音频 delta 交错时，转发顺序与 wire 顺序一致。
- 累积器：`assemble_audio=false` 时 `FinalMessage` 不含 `OutputAudio` 且内容块与改动前逐字段相等；
  `=true` 时分片按 `item_id` 拼接且 `transcript` 取最终快照。
- 回归：4 个 codec 的既有流式测试与 `format_consistency.rs` 不改；无音频能力的 codec 事件序列
  逐条相等（这条已有断言，复用）。
- 死循环：连续 100 个相同音频分片不触发 abort。

## 3. ASR 大文件流式上传（R4）

### 3.1 现状

| 环节 | 现状 | 位置 |
|---|---|---|
| 读取 | `read_audio(&AudioInput)` 返回 `Vec<u8>`，整段读入 | `common/src/media.rs:55` |
| 校验 | `verify_audio(declared, bytes)` 用魔术字节核对声明格式 | `common/src/media.rs:84` |
| 编码 | `build_multipart(boundary, &[MultipartPart])` 产出 `Vec<u8>` | `common/src/media.rs:153` |
| 发送 | provider 把整块 body 交给 reqwest | `transcription/src/openai_compatible.rs` 等 |

一个 25 MB 的会议录音会在内存里存在三份（文件缓冲 + multipart 缓冲 + reqwest body）。

### 3.2 设计

```rust
/// 分三段产出的 multipart body：前导头 / 文件内容 / 收尾。
/// 与 `build_multipart` 的字节布局逐字节一致（同一组测试可复用）。
pub struct StreamingMultipart {
    preamble: Bytes,          // --boundary + 首个 part 的 header
    file: tokio::fs::File,
    file_len: u64,
    epilogue: Bytes,          // 其余 text part + 结束边界
}

impl StreamingMultipart {
    pub fn content_length(&self) -> u64;   // preamble + file_len + epilogue，可精确计算
    pub fn into_body(self) -> reqwest::Body;  // Body::wrap_stream
}
```

触发条件（沿用 `asr-tts.md` §5.5 定的阈值）：

| 条件 | 路径 |
|---|---|
| `AudioSource::Bytes` | 现有 `build_multipart`（内存） |
| `AudioSource::Path` 且 `len <= 8 MiB` | 现有路径（读入后走 `verify_audio`） |
| `AudioSource::Path` 且 `len > 8 MiB` | `StreamingMultipart` |

三个实现细节：

1. **校验不能省**。流式前先读首 64 字节做 `sniff`（`AudioFormat::sniff` 已有），再 `seek(0)`；
   不等就报 `AudioIoError::FormatMismatch`，与现有 `verify_audio` 的错误语义一致。
2. **必须给 `Content-Length`**。`wrap_stream` 可以不带长度（chunked），但 Azure/部分本地网关对
   chunked multipart 的处理不一致，且无长度时无法在服务端提前拒绝超限。长度可精确计算，
   没有理由不给。
3. **中途读失败**＝请求失败。流内 `Err` 会让 reqwest 中止连接，错误信息必须带路径与已读字节数；
   不重试（重试由 `Resilience` 在外层决定，而大文件重试的代价要调用方自己判断）。

### 3.3 与 codec/网关的关系

`llm-suite-transcription` 的三个 provider 各自构造 multipart（字段顺序不同：OpenAI 兼容的
`file → model → response_format …`、Deepgram 是 raw body、ElevenLabs 是 form）。因此：

- `StreamingMultipart` 放在 `llm-suite-common::media`，只负责"边界 + 文件流 + 收尾"这三段，
  **不认识字段语义**；
- provider 侧只改一处：`body = Body::from(bytes)` 变成 `body = streaming.into_body()`；
- Deepgram 是 raw body（`Body::wrap_stream` 直接喂文件流），不需要 multipart，单独一条分支。

网关无改动。

### 3.4 测试

- 字节等同：同一组 parts，`build_multipart` 与 `StreamingMultipart`（用小文件强制走流式）产出
  逐字节相等——这条测试是重构安全网。
- 长度：`content_length()` 等于实际 body 长度（mock 侧断言 `Content-Length` 与实收字节一致）。
- 校验：声明 wav 实际 mp3 → 流式路径同样报 `FormatMismatch`。
- 内存：用一个 `Read` 计数包装器断言"读取不超过块大小推进"（不追求精确 RSS，断言行为即可）。
- 失败：文件在中途被截断 → 请求失败且错误含路径。
- 回归：8 MiB 以下的既有 ASR 集成测试全绿（走老路径）。

## 4. 实施顺序

| 步骤 | 内容 | 依赖 |
|---|---|---|
| 1 | `MessageStreamEventType::Audio` + `MessageStreamEvent::Audio` + 结构体 | — |
| 2 | `MessageAccumulator` 的音频分支 + `AccumulatorOptions` | 1（编译器会强制） |
| 3 | Chat 与 Responses 的 codec 解析 + fixture | 1 |
| 4 | `StreamingMultipart` + `verify` 前置嗅探 + 长度计算 | — |
| 5 | transcription 三个 provider 接入 + 字节等同测试 | 4 |
| 6 | 文档：`asr-tts.md` 附录 C 的两条限制改为"已解决/见本文" | 1–5 |

1–3 与 4–5 完全独立，可两条线并行。

## 5. 风险

| 风险 | 说明与对策 |
|---|---|
| 音频分片的边界不稳定 | 同一段语音在不同 provider 下的分片切点不同，host 不能假设"一片 = 一帧"。文档写清"分片只是传输单位" |
| `format` 字段的歧义 | Chat/Responses 的 audio delta 是 PCM16，但采样率各家不同（且协议不总是明说）。用 `"pcm"` 而不是 `"pcm24k"`，采样率交给 host 按模型知识判断；这与 `OutputAudioContent.format` 的既有语义一致 |
| 累积开关的诱惑 | `assemble_audio=true` 很好用，但会在长语音上造成明显内存压力。默认关 + 文档写明代价，不做"自动判定" |
| 流式上传与 `verify_audio` 的时序 | 先 sniff 再 seek 会多一次系统调用，但保留校验比省这一次重要；若文件不可 seek（管道），退化为整段读入并记录一次 `tracing::debug!` |
| Content-Length 计算错误 | 会导致连接被服务端挂起或截断。字节等同测试覆盖后再上线 |
