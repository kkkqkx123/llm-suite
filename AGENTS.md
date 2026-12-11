# AGENTS.md

## What this is

`llm-suite` — a Rust cargo workspace of 18 small crates under `crates/` that together form a provider-agnostic LLM stack: protocol types → codecs → transport → capability clients → config → `llm-suite-gateway` (the only orchestration entry point; host code talks only to it). Consumed by host projects (e.g. `wf-agent`) as a git submodule. See `README.md` for the full crate table and dependency DAG.

## Commands

```shell
cargo clippy --workspace --all-targets
cargo test --workspace             # unit tests live in-crate; integration tests in crates/*/tests/
cargo fmt --all                    # formatting
```

Versioning/publishing (run only when asked):
- `scripts/bump-version.sh <version>` — all crates share one version; this updates both `workspace.package.version` and every `[workspace.dependencies]` entry in root `Cargo.toml`, then runs `cargo check` to refresh `Cargo.lock`. Never bump versions by hand.
- `scripts/publish.sh [--dry-run]` — publishes crates in dependency order; adding a new crate requires appending it to the ordered `CRATES` list.

## Conventions & gotchas

- **Strict dependency DAG, no cycles.** Protocol leaves (`llm-suite-types`, `llm-suite-common`) must not depend on transport, providers, or other crates. New cross-crate code belongs higher in the stack, not in leaves. Check the DAG in `README.md` before adding an edge.
- All internal deps go through `[workspace.dependencies]` and are referenced as `name.workspace = true`. Adding a crate: create it, add it to `workspace.members` AND `[workspace.dependencies]`, and to `scripts/publish.sh`'s `CRATES` (after its deps).
- `llm-suite-token` is published under the alias name `llm-token` (workspace dep line with `package = ...`) — don't "fix" that rename.
- Feature-gated extras: tool-call parsers (`json-partial`, `xml` in `llm-suite-tool-call`) and test mocks in `llm-suite-client` are behind cargo features so production builds stay lean. Keep new optional/heavy code feature-gated.
- Image-gen, speech, and transcription **bypass the codecs** (binary/multipart payloads don't fit the `LlmCodec` `build_request`/`parse_response(&str)` contract) — the gateway resolves endpoints and capability crates speak the provider protocol directly. Don't force them through the codec path.
- Edition 2021, MSRV 1.88 (`rust-version` in `workspace.package`). HTTP stack is `reqwest` with rustls (no native-tls); keep it that way.
- Design docs live in `docs/plan/`, completed/inactive material in `docs/archive/` — check `docs/plan/<feature>.md` before implementing a planned feature.

## Maintenance rule

When project structure, build/test commands, architecture boundaries, or conventions documented here change, update this file in the same change. Replace stale statements with current facts rather than appending history. Keep current rules here; put incident reports, benchmarks, and migration stories in `docs/` and link them.
