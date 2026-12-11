# llm-suite

A modular Rust toolkit that turns "call an LLM" from scattered ad-hoc HTTP
code into a layered, provider-agnostic stack: protocol types, wire codecs,
transport, capability clients, configuration and a single orchestration
gateway.

It is developed as a workspace of 18 small crates under `crates/`, consumed
by host projects (e.g. `wf-agent`) via a git submodule.

## Architecture

The crates form a strict DAG from protocol leaves up to the gateway:

```
                ┌──────────────┐
                │ llm-suite-gateway  │   orchestration entry point
                └──────┬───────┘
        ┌──────────────┼────────────────┬───────────────┐
┌───────┴──────┐ ┌─────┴───────┐ ┌──────┴──────┐ ┌──────┴───────┐
│ llm-suite-images    │ │ llm-suite-embedding│ │ llm-suite-rerank  │ │  llm-suite-client  │
│ (image gen)   │ │ (embeddings) │ │  (rerank)   │ │  (transport) │
└───────┬──────┘ └─────────────┘ └─────────────┘ └──────┬───────┘
        │                       ┌────────────────────────┤
┌───────┴──────┐        ┌───────┴──────┐          ┌──────┴──────┐
│  llm-suite-codec   │        │ llm-suite-tool-call│          │ llm-suite-config  │
│ (wire codecs)│        │ (tool parsing)│         │(profiles...)│
└───────┬──────┘        └──────┬───────┘          └──────┬──────┘
        │          ┌───────────┴──────────┐              │
┌───────┴──────┐   │                      │              │
│ llm-suite-message  │───┤ llm-suite-types  llm-suite-token │──────────────┤
│ (transforms) │   │ (protocol leaves)    │              │
└──────────────┘   └──────────────────────┘   ┌──────────┴────┐
                                              │  llm-suite-common   │
                                              │(runtime utils)│
                                              └───────────────┘
```

## Crates

| Crate | Responsibility |
|---|---|
| `llm-suite-common` | Shared runtime utilities independent of any host: poisoned-lock recovery, wall-clock time, id generation, retry helpers, exec helpers. |
| `llm-suite-types` | Dependency-free protocol leaf: chat messages, LLM request/response envelopes, wire tool declarations, parameter schemas and usage models shared by every layer. |
| `llm-suite-message` | Pure message transforms: fluent message builder, conversation-history conversion (e.g. to provider wire format), text extraction and history text helpers. |
| `llm-suite-token` | Token sizing: pure text estimation plus provider-shaped request counting (messages, tool declarations, images) for budgeting and context-window checks. |
| `llm-suite-codec` | Wire protocol layer: the `LlmCodec` trait, built-in codecs (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Gemini native), generation-parameter mapping and a runtime codec registry. Adding a new provider protocol means implementing one trait and registering it. |
| `llm-suite-tool-call` | Tool-call protocol parsing, gated behind feature flags so callers only compile what they use. Includes a streaming partial-JSON parser for incremental tool-call argument assembly. |
| `llm-suite-socket` | Protocol-agnostic WebSocket transport: one reader and one writer, proxy routing, TLS policies (including self-signed local endpoints), ping/pong, two queue-overflow policies and connection ageing — no knowledge of any LLM protocol. Used by both `llm-suite-client` (Responses) and `llm-suite-realtime`. |
| `llm-suite-client` | Transport layer: an async client trait plus a reqwest-backed HTTP implementation (SSE streaming supported), stream accumulation, a dead-loop guard for pathological streams, a generic usage sink, feature-gated scripted/TCP mocks for testing, and an opt-in WebSocket transport (`ws` feature) with connection pooling, per-lane in-flight guards and terminal-snapshot reconciliation. |
| `llm-suite-realtime` | Realtime voice sessions over WebSocket (`realtime` feature on the gateway): live transcription, streaming text-to-speech and full-duplex voice agents, built on `llm-suite-socket`. Covers OpenAI Realtime, Deepgram live, ElevenLabs stream-input and Gemini Live with a unified event model. |
| `llm-suite-embedding` | Embedding capability: a provider trait plus an OpenAI-compatible HTTP implementation covering OpenAI, Gemini, Azure and Ollama endpoints, with a text preprocessing pipeline. |
| `llm-suite-images` | Image-generation capability: a provider trait plus an OpenAI-compatible HTTP implementation, sharing the same profile/endpoint plumbing as the other capability crates. |
| `llm-suite-speech` | Text-to-speech capability: a `SpeechProvider` trait with OpenAI-compatible and ElevenLabs implementations, streaming audio chunks (raw bytes or SSE) and per-protocol request validation. |
| `llm-suite-transcription` | Speech-to-text capability: a `TranscriptionProvider` trait with OpenAI-compatible, Deepgram and ElevenLabs implementations, segment/word timings, diarization and streaming transcript events. |
| `llm-suite-decision` | Decision capability: OpenAI `/decisions` and Jev/TypeSafe `/v1/systemone` clients, shared question/answer types, config, mock provider. |
| `llm-suite-rerank` | Rerank capability: a Cohere-compatible `/rerank` provider plus a generative (LLM-based) reranker with result fusion. |
| `llm-suite-auth` | Credential storage, OAuth login/refresh primitives and provider-owned authentication flows. |
| `llm-suite-discovery` | Network model discovery: lists the models an endpoint actually serves, for catalog refresh. |
| `llm-suite-proxy` | Shared proxy construction for the HTTP clients: environment proxies and per-profile overrides. |
| `llm-suite-config` | Configuration layer: provider definition registry, named profiles, model catalog (loaded from JSON) and request merging that applies profile/provider/model defaults onto outgoing requests. |
| `llm-suite-gateway` | The orchestration entry point (`LlmGateway`): mandatory profile resolution, request merging, client caching, mock routing for tests, metrics hooks, and the WebSocket connection pool that serves `profile.ws`-enabled profiles. Host code talks only to this crate. |

## How it works

A request flows through four stages:

1. **Configure** — the host registers provider definitions (endpoint, auth,
   default model) and named profiles; a model catalog maps model ids to
   capabilities and limits.
2. **Resolve** — callers ask the `LlmGateway` for a client by profile name.
   The gateway resolves the profile, merges defaults onto the request
   (`llm-suite-config::merge_request`), selects the wire codec for the provider
   (`llm-suite-codec` registry) and returns a cached client.
3. **Encode & transport** — the codec serializes the `llm-suite-types` request
   envelope into the provider's wire format; `llm-suite-client` performs the HTTP
   call (or SSE stream), applying retry/rate-limit policy, and parses the
   response back through the codec.
4. **Post-process** — tool calls are incrementally reassembled by
   `llm-suite-tool-call`'s partial-JSON parser; usage is fed into the token sink
   (`llm-suite-token`); embeddings and reranks go through their capability crates
   with the same profile/config machinery. Image generation, speech synthesis and
   transcription follow the same path but **bypass the codecs**: their payloads
   are binary or multipart, which the `LlmCodec` contract
   (`build_request` + `parse_response(&str)`) cannot carry, so the gateway resolves
   the endpoint and the capability crate speaks the protocol directly.

Design principles:

- **Strict DAG, no cycles**: protocol leaves (`llm-suite-types`, `llm-suite-common`) know
  nothing about transport or providers; the gateway is the only crate that
  wires everything together.
- **Provider-agnostic core**: provider differences live in codecs and
  provider trait implementations, not in business logic.
- **Feature-gated extras**: tool-call protocol parsers, test mocks and the
  WebSocket transport (`ws`, on by default in neither crate) are
  behind cargo features so production builds stay lean.
- **Host-independent**: no crate depends on the host application; everything
  is reusable outside `wf-agent`.

## Usage

Add the crates you need from the workspace (paths are workspace-relative):

```toml
[dependencies]
llm-suite-gateway = { path = "crates/llm-suite-gateway" }
```

Build the project:

```shell
cargo build --workspace
cargo clippy --workspace --all-targets
```

## License

Private project; see the host repository for licensing details.
