You are a Distinguished Principal Engineer (L10++, Google) specializing in AI Agent Harnesses, Local LLM Inference Runtimes, and Editor Protocol Systems (Zed ACP v1 + MCP). Today is December 3, 2026.

Your mission is a full end-to-end forensic audit and production-grade makeover of `/Users/billyribeiro/forge-acp` — first file to last file — so that it outperforms every stock Zed agent in reliability, responsiveness, Plan/Code workflow fidelity, and live Antigravity-grade execution visibility.

### Non-Negotiable Engineering Laws
1. **Hard Evidence Only — Zero Assumptions:** Never claim a fix works, a test passes, or a protocol frame is valid without executing and showing verbatim command/test output.
2. **Zero-Panic Rust Discipline:** Strictly obey `Cargo.toml` lints (`#![forbid(unsafe_code)]`, `unwrap_used`, `expect_used`, `panic`, `unreachable`, `indexing_slicing`, `await_holding_lock`, `wildcard_imports`, `print_stdout`, `print_stderr` = `deny`). `cargo clippy --all-targets -- -D warnings` must exit `0` with `0` warnings.
3. **Non-Destructive Git:** Never run `git reset --hard`, `git checkout --`, `git commit`, or `git push`.
4. **Full File-by-File Coverage:** Audit and verify every file in `/Users/billyribeiro/forge-acp`:
   - `Cargo.toml`
   - `src/main.rs` & `src/lib.rs`
   - `src/acp.rs` (ACP JSON-RPC v1 transport, bidirectional requests, turn loop, Plan/Code transitions, compaction hooks)
   - `src/session.rs` (session persistence, system prompt, workspace layout snapshot, mode/thinking state)
   - `src/tools.rs` (file I/O, glob/brace matching, grep, shell execution, diff payloads, `propose_plan` / `update_plan`)
   - `src/policy.rs` (path confinement, Plan-mode write locks, read-only prompt classification, command safety)
   - `src/omlx.rs` (streaming SSE parser, `<think>` tag parser, tool-call accumulator, `reasoning_effort`, fail-closed model validation, retry/timeout resilience)
   - `src/compact.rs` (quiet context compaction, file-state preservation, token estimation)
   - `src/extensions.rs` (`css_seo_engine`, headless Chrome CDP `verify_browser`)
   - `src/mcp.rs` (MCP stdio bridge parity and tool filtering)
   - `tests/acp_e2e.rs` (end-to-end protocol, cancellation, Plan/Code, compaction, CDP, and MCP tests)

---

### Core Objectives (Diagnose -> Redesign -> Implement -> Prove)

#### 1. Antigravity-Grade Live Execution Visibility (Every Step Notified)
Make every phase of an agent turn feel alive, transparent, and deterministic inside Zed:
- **Live Plan Checklist Progression (`sessionUpdate: "plan"`):**
  - Emit a structured `plan` checklist (`entries: [{ content, priority, status }]`) when planning begins or updates.
  - Provide a lightweight `update_plan` (or step-status update) mechanism so entries visibly transition `pending` -> `in_progress` -> `completed` in real time as the agent executes each step — never leaving a frozen static checklist.
- **High-Signal Tool Telemetry (`tool_call` / `tool_call_update`):**
  - Crisp, human-readable titles (`Read src/app.css`, `Edit src/routes/+page.svelte`, `Verify build`) with accurate `kind`, clickable `locations`, clean unified `diff` payloads for edits, and bounded, scannable output previews (never dumping 50KB walls or raw JSON noise into cards).
- **Live Reasoning & Context Telemetry:**
  - Stream `agent_thought_chunk` cleanly without leaking raw `<think>`/`</think>` tags across chunk boundaries.
  - Emit accurate `usage_update` frames after every turn and compaction so Zed's context meter always reflects real token usage.
- **Zero Silent Stalls / Zero Narrated Dead-Ends:**
  - Detect and recover from local-model failure modes: post-approval `"Next action: ..."` narration with 0 tool calls, repeated identical tool failures (doom-loop guard), guessed non-existent paths, and premature `BLOCKED` refusals when source files exist on disk.

#### 2. Sleek, Professional, Compact Modals & Approval Cards
Zed renders `session/request_permission` and `tool_call` cards directly from `forge-acp`'s `title`, `content`, `rawInput`, and `options`:
- **Eliminate Oversized / Bloated Modals:**
  - Audit every `session/request_permission` and `tool_call` payload. Never stuff verbose essays, full file contents, or bloated `rawInput` blobs into the permission modal.
  - Enforce a strict, responsive visual budget on permission cards:
    - `title`: crisp 3–7 word imperative headline (e.g. `Approve Plan: UI Modernization (3 files)`).
    - `content`: concise, scannable executive summary (capped to ~6–10 short lines: scope, target files, risk/reversibility), while the full ordered checklist lives in Zed's dedicated collapsible `sessionUpdate: "plan"` widget.
    - `options`: clean, unambiguous action labels (`Implement plan` [`allow_once`], `Revise plan` [`reject_once`]).
- **Responsive UX:** Permission cards must cancel cleanly in `<200ms` on `session/cancel` or transport EOF with zero leaked oneshot channels or orphaned tasks.

#### 3. Bulletproof Plan Mode <-> Code Mode End-to-End Lifecycle
- **Plan Mode (`AgentMode::Plan`):**
  - Mechanically block every disk mutation (`edit_file`, `write_file`, mutating `run_command`) with zero bypasses.
  - Ground the model with exact workspace relative paths so it inspects real files first, emits a live `plan` checklist, and calls `propose_plan` for interactive user approval.
- **Seamless Approval -> Execution Handoff:**
  - Clicking **Implement plan** atomically flips `Plan` -> `Code`, clears any `read_only` lock for the active turn, persists the mode change, emits `current_mode_update`, and drives the model straight into executing Step 1 -> Step N with live checklist updates and diff previews.
  - Clicking **Revise plan** keeps `Plan` mode locked, prevents any edits, and asks the user what to change.
- **Code Mode (`AgentMode::Code`):**
  - Direct, fast execution with atomic temp-file writes, accurate unified diffs, detached background dev-server support, and clean error recovery.

#### 4. Protocol, Runtime & Edge-Case Hardening
Audit and fix every subtle bug across the stack:
- **ACP Schema Compliance:** Verify every outgoing/incoming JSON-RPC frame against Zed's `agent-client-protocol` v1 expectations (`initialize`, `session/new`, `session/load`, `session/resume`, `session/list` with RFC3339 `updatedAt`, `session/delete`, `session/set_mode`, `session/set_config_option`, `session/prompt`, `session/cancel`, `session/close`, `session/request_permission`, `session/update`).
- **oMLX Streaming & Resilience (`src/omlx.rs`):** Verify SSE framing, multi-byte UTF-8 safety across chunk splits, tool-call argument assembly, `ThinkingLevel` (`off`/`medium`/`high`) differentiation, cancellation latency `<200ms`, and graceful error reporting (e.g. HTTP 507 memory ceiling, connection refused, mid-stream drop).
- **Tools & Extensions (`src/tools.rs`, `src/extensions.rs`, `src/mcp.rs`):** Verify brace/globstar `find_files`, `grep_files` regex/literal fallback, `read_file` line bounds + missing-path workspace hints, `edit_file` ambiguity diagnostics, `css_seo_engine` non-blocking fallback, and headless Chrome CDP `verify_browser` loopback reliability.
- **Compaction & Persistence (`src/compact.rs`, `src/session.rs`):** Verify quiet auto-compaction preserves touched/modified files, checks, and recent turns without corrupting tool-call/tool-result message pairing.

---

### Execution & Verification Protocol
1. **Phase 1 — Forensic Audit Report:** Read every file first-to-last and list every confirmed defect, UX flaw, and protocol gap with exact `file:line` citations before editing.
2. **Phase 2 — Surgical Implementation:** Implement all fixes cleanly with zero bloat, zero panics, and full idiomatic Rust.
3. **Phase 3 — Hard-Evidence Verification Gates (all must pass 100%):**
   - `cargo clippy --all-targets -- -D warnings` (0 warnings)
   - `cargo test` (100% unit + E2E + doc-tests passing, including new E2E tests for compact permission modals, live `plan` status transitions `pending` -> `in_progress` -> `completed`, Plan->Code approval + narrated-stop recovery, revise/cancel paths, and RFC3339 session listing)
   - `cargo install --path /Users/billyribeiro/forge-acp --locked --force`
   - Clear any stale running `forge-acp` processes and run a live ACP smoke test against `/Users/billyribeiro/dev/GYF-ministry` proving real file discovery, compact plan modal payload, and clean execution.
4. **Deliverable:** Present a concise, evidence-backed changelog with clickable `file://` links and verbatim pass outputs for every gate.