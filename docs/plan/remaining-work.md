# 剩余任务盘点与设计路线（基线 36327de）

## 1. 本文的定位

`asr-tts.md` 与 `decision-api.md` 的实施已完成，`openai-responses-ws.md` 的 P0–P5 也已落地。
至此工作区剩下的不再是"某一类能力缺失"，而是**一组互相耦合的边界问题**：实时语音、chat 内音频流式、
大文件上传，以及"WebSocket 传输只有 Responses 一条协议实现"这一结构约束。

本文只负责三件事：把剩余任务列全、排出依赖与优先级、指明每项的设计分册。设计细节在各分册里，
本文不重复。

基线说明：

- 能力盘点以 `36327de`（`add asr-tts 1`）为准 —— 该提交时 ASR/TTS/decision 全部实现完毕，
  `asr-tts.md` 附录 C 自述"阶段 1–4 完成，阶段 8（WebSocket 实时语音）未做"。
- WebSocket 传输以 `bc9a174`（`add ws for openai-response`）为准 —— 该提交新增了
  `llm-suite-client/src/ws/*`、`codec/openai_response/ws.rs`、`gateway/ws.rs` 与
  `LlmWsTransport`/`WsConversation`。**它改变了所有 WS 相关任务的设计前提**，因此
  `asr-tts.md` §5.10（"新增 `llm-suite-realtime`，依赖 `tokio-tungstenite`"）已失效，被
  `realtime-voice.md` 取代。
- 本文与上述两份文档不冲突的部分（协议契约、端点矩阵、测试约定）继续有效，需要改的只有
  `asr-tts.md` §5.10 与 §8 第 8 步、附录 C 的"已知限制"三条。

## 2. 基线能力矩阵

| 能力 | 状态 | 位置 |
|---|---|---|
| Chat（4 协议 + 工具调用 + 推理/原生块/引用） | 完整 | `crates/llm-suite-codec`、`llm-suite-tool-call` |
| Embedding / Rerank / Images / Decision（含 Jev 资产与 runner） | 完整 | 各自能力 crate |
| ASR（请求-响应 + SSE 流式） | 完整 | `llm-suite-transcription` |
| TTS（请求-响应 + 裸字节/SSE 两种流） | 完整 | `llm-suite-speech` |
| chat 内音频**输入/输出**（非流式） | 完整 | `MessageContent::{InputAudio,OutputAudio}` |
| 音频用量与计价（秒/字符/token） | 完整 | `llm-suite-token` |
| WS 传输（`OPENAI_RESPONSE`，仅 `generate_stream`） | 完整 | `llm-suite-client/src/ws/*`、`gateway/ws.rs` |
| **chat 内音频的流式组装** | **缺** | `MessageStreamEvent` 无音频变体 |
| **实时语音（ASR live / TTS WS / 全双工）** | **缺** | — |
| **非 Responses 协议的 WS 传输** | **缺** | 见 `ws-transport-generalization.md` |
| **ASR 大文件流式上传** | **缺** | `common::media` 整段读入内存 |

## 3. 剩余任务清单

| ID | 任务 | 为什么仍然缺 | 依赖 | 优先级 | 分册 |
|---|---|---|---|---|---|
| R1 | WS 传输泛化（协议无关 socket 层） | 现有 WS 层把 Responses 语义写死在传输里：客户端事件类型、`stream_id` 分道、二进制帧、连接老化策略 | — | **P0**（R2/R3 的前置） | `ws-transport-generalization.md` |
| R2 | 实时语音（ASR live、TTS WS、全双工会话） | `asr-tts.md` 把它推到"阶段 8、独立立项"，且当时无任何 WS 依赖 | R1 | **P1** | `realtime-voice.md` |
| R3 | chat 内音频流式组装 | `MessageStreamEvent` 无音频变体；OpenAI Chat `delta.audio` 与 Responses `response.output_audio.delta` 未解析 | — | P2 | `audio-streaming-gaps.md` §2 |
| R4 | ASR 大文件流式上传 | `AudioInput::Path` 仍整段读入内存，`asr-tts.md` §5.5 的 `Body::wrap_stream` 方案被显式延后 | — | P2 | `audio-streaming-gaps.md` §3 |
| R5 | WS 传输遗留缺口（本地自签 TLS、https 代理、计费可见性、工具调用静默丢） | `openai-responses-ws.md` §8 登记的风险，落地时收缩了范围 | R1（同一次改动顺手做） | P1 | `ws-transport-generalization.md` §5.6、§8 |
| R6 | 实时语音的用量口径（音频秒数、按 token 的实时会话） | 依赖 R2 的事件模型确定后才能定字段 | R2 | P2 | `realtime-voice.md` §4.8 |
| R7 | 中文厂商专有音频协议（DashScope、火山、讯飞、腾讯云） | 协议非 OpenAI 形状，且无真实需求驱动 | — | 暂不做 | `asr-tts.md` §9 现存条目 |

**只做 P0 不做 P1 是没有意义的**：R1 的唯一价值是让 R2 能落地，它的验收标准里必须包含"一条真实的
实时会话能跑通"。若 R2 被砍，R1 应退化为"修 R5 的四个具体缺口"（改动量约为 R1 的三分之一），
而不是先做一次没有消费者的重构。

## 4. 依赖与顺序

```
R1 (socket 泛化) ─┬─▶ R2 (realtime) ─▶ R6 (实时用量)
                  └─▶ R5 (WS 缺口补齐)

R3 (chat 音频流式) ── 独立，可与 R1 并行
R4 (大文件上传)   ── 独立，可与 R1 并行
```

并行度上的一个现实约束：R1 与 R5 改的是同一批文件（`client/src/ws/*`、`gateway/ws.rs`），
必须由同一个人按同一节奏推进，否则 rebase 成本高于收益。R3 只碰
`llm-suite-types` + `llm-suite-codec` + `client/accumulator.rs`，与 R1 的冲突面只有
`MessageStreamEvent` 的变体（R1 不新增变体，冲突为零）。

## 5. 每项任务的"完成"判据

| ID | 判据（可执行） |
|---|---|
| R1 | `cargo test --workspace --all-features` 全绿；`client/tests/ws_integration.rs` 10 例与 `gateway/tests/ws_integration.rs` 5 例**一行不改**通过；新增一条本地 WS server 用例证明"二进制帧上行 + 非 `response.create` 事件"可用 |
| R2 | 用 mock WS server 覆盖四家协议各一条会话：建连 → 推流 → 收增量 → 正常收尾；断链返回明确错误且不自动重连；`TranscriptEvent` 与 HTTP 流式版同构 |
| R3 | OpenAI Chat 与 Responses 两条 fixture 流经 `MessageStreamEvent` 能取到音频分片；无音频能力的 codec 事件序列逐字节不变（既有契约测试不改） |
| R4 | 9 MiB 音频上传时峰值内存不随文件线性增长（用 `body_size` 断言 + 一个有界读取的 mock）；8 MiB 以下走原路径，行为不变 |
| R5 | 自签 TLS 的本地 `wss://` 端点可连（`danger_accept_invalid_certs`）；`ws.replayed` / `ws.warmup` 标记回填进 `LlmResponse.metadata`；`ToolCallState::assemble` 的 `name` 缺失有计数与告警 |

## 6. 明确不做

- **不引入 VAD / 打断 / 播放时钟 / pipeline 编排**。这是宿主（agent 运行时）的职责，与
  `asr-tts.md` §3.5 对 pipecat 的判断一致：库只做"一段音频 → 文本"与"一句文本 → 音频帧"。
- **不做 WebRTC**。OpenAI Realtime 同时提供 WebRTC 与 WebSocket，浏览器场景才需要前者；
  本库是服务端 Rust 客户端，WS 足够。
- **不为 Anthropic / Gemini chat 造 WS**。它们没有等价的 chat socket 协议；
  Gemini Live 是独立能力（`BidiGenerateContent`），进 R2 的协议矩阵，不进 chat 路径。
- **不做跨进程连接共享**。连接池的作用域仍是进程内。

## 7. 文档维护

按 `AGENTS.md` 的维护规则，本组文档落地后需要同步修改的既有文字：

1. `asr-tts.md` §5.10 与 §8 第 8 步：改为"见 `realtime-voice.md`"，不再重复方案。
2. `asr-tts.md` 附录 C 的"已知限制"第 1 条（chat 音频流式）与第 3 条（WS 实时语音）：
   实现后删除，改为指向新文档的实施记录。
3. `openai-responses-ws.md` §8 的第 3、5 条（代理、`store=false` 下的重建）：
   在 R1/R5 落地后更新为当前事实。
4. `README.md` / `README_zh.md` 的 crate 表：R2 新增 crate 后补两行（中英各一）。
