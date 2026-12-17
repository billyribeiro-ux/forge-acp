use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ignore::WalkBuilder;
use regex::Regex;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::extensions::{run_css_seo_engine, run_verify_browser};
use crate::policy::{PolicyError, is_mutating_command, resolve_workspace_path};
use crate::session::AgentMode;

const MAX_READ_BYTES: usize = 256 * 1024;
const MAX_READ_LINES: usize = 400;
const MAX_CMD_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_CMD_OUTPUT_HEAD_BYTES: usize = 8 * 1024;
const MAX_CMD_OUTPUT_TAIL_BYTES: usize = MAX_CMD_OUTPUT_BYTES - MAX_CMD_OUTPUT_HEAD_BYTES;
const DEFAULT_CMD_TIMEOUT_SECS: u64 = 120;
const MAX_CMD_TIMEOUT_SECS: u64 = 600;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct DiffPayload {
    pub path: String,
    pub old_text: String,
    pub new_text: String,
    pub unified: String,
}

#[derive(Debug, Clone)]
pub struct ToolLocation {
    pub path: PathBuf,
    pub line: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub ok: bool,
    pub title: String,
    pub kind: &'static str,
    pub output: String,
    pub locations: Vec<ToolLocation>,
    pub diff: Option<DiffPayload>,
    pub cancelled: bool,
}

pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file inside the workspace with 1-based line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative or workspace-contained path" },
                        "start_line": { "type": "integer", "minimum": 1 },
                        "end_line": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace a unique exact substring in a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "search": { "type": "string", "description": "Exact existing text to replace (must match uniquely)" },
                        "replace": { "type": "string", "description": "Replacement text" }
                    },
                    "required": ["path", "search", "replace"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Atomically create or overwrite a file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "find_files",
                "description": "List workspace files respecting .gitignore.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Optional case-insensitive substring or glob filter" },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 1000 }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep_files",
                "description": "Search workspace files for a regex or literal pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string", "description": "Optional subdirectory or file path" },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 500 }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace directory. Set background=true for long-running dev servers or watchers so they detach cleanly and return startup output + PID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 600 },
                        "background": {
                            "type": "boolean",
                            "description": "Run detached in background and return startup output + PID (use for dev servers like vp dev / pnpm dev)."
                        }
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "css_seo_engine",
                "description": "ONLY call when the user explicitly requests a CSS or SEO audit. Runs native css-seo-engine read-only audit subcommands (css-type-verify, seo-verify, audit-diff).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subcommand": {
                            "type": "string",
                            "enum": ["css-type-verify", "seo-verify", "audit-diff"]
                        },
                        "args": {
                            "type": "array",
                            "items": { "type": "string" }
                        },
                        "timeout_secs": { "type": "integer", "minimum": 5, "maximum": 300 }
                    },
                    "required": ["subcommand"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "verify_browser",
                "description": "Verify a live HTTP/HTTPS URL in headless Chrome via CDP (console errors, uncaught exceptions, viewport overflow, title, and visible text).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "http:// or https:// URL to verify" },
                        "viewport": { "type": "string", "description": "desktop, tablet, mobile, or WxH (e.g. 1440x900)" },
                        "wait_ms": { "type": "integer", "minimum": 0, "maximum": 15000 },
                        "timeout_secs": { "type": "integer", "minimum": 5, "maximum": 120 }
                    },
                    "required": ["url"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "propose_plan",
                "description": "Present a structured implementation plan in the editor UI and pause for the user to approve (switches to Code mode) or revise it. Keep `title` to 3-7 words and `summary` concise (3-6 short bullets).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Short imperative plan title (3-7 words)" },
                        "summary": { "type": "string", "description": "Concise executive summary (3-6 short lines: scope, target files, risk)" },
                        "steps": {
                            "type": "array",
                            "description": "Ordered implementation steps rendered in the live editor checklist",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string", "description": "Clear actionable step description" },
                                    "priority": { "type": "string", "enum": ["high", "medium", "low"] },
                                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                                },
                                "required": ["content"]
                            }
                        }
                    },
                    "required": ["title", "summary", "steps"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "update_plan",
                "description": "Update the live editor checklist as you execute steps. Pass `step_index` (1-based) + `status` to transition a single step, or pass `entries` to publish/replace the full checklist.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "step_index": { "type": "integer", "minimum": 1, "description": "1-based step index in the active plan" },
                        "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                        "entries": {
                            "type": "array",
                            "description": "Optional full ordered checklist replacing the active plan",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string" },
                                    "priority": { "type": "string", "enum": ["high", "medium", "low"] },
                                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                                },
                                "required": ["content"]
                            }
                        }
                    }
                }
            }
        }),
    ]
}

pub fn tool_kind(name: &str) -> &'static str {
    match name {
        "read_file" => "read",
        "edit_file" | "write_file" => "edit",
        "find_files" | "grep_files" => "search",
        "run_command" | "css_seo_engine" | "verify_browser" => "execute",
        "propose_plan" => "switch_mode",
        "update_plan" => "think",
        _ => "other",
    }
}

pub fn tool_title(name: &str, args: &Value) -> String {
    match name {
        "read_file" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("file");
            match (
                args.get("start_line").and_then(Value::as_u64),
                args.get("end_line").and_then(Value::as_u64),
            ) {
                (Some(s), Some(e)) => format!("Read {path} (L{s}–{e})"),
                (Some(s), None) => format!("Read {path} (from L{s})"),
                _ => format!("Read {path}"),
            }
        }
        "edit_file" => format!(
            "Edit {}",
            args.get("path").and_then(Value::as_str).unwrap_or("file")
        ),
        "write_file" => format!(
            "Write {}",
            args.get("path").and_then(Value::as_str).unwrap_or("file")
        ),
        "find_files" => match args.get("pattern").and_then(Value::as_str) {
            Some(p) if !p.is_empty() && p != "*" => format!("Find {p}"),
            _ => "Find files".to_string(),
        },
        "grep_files" => format!(
            "Search \"{}\"",
            args.get("pattern").and_then(Value::as_str).unwrap_or("")
        ),
        "run_command" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            let single: String = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut preview: String = single.chars().take(52).collect();
            if single.chars().count() > 52 {
                preview.push('…');
            }
            format!("Run {preview}")
        }
        "css_seo_engine" => format!(
            "Audit · {}",
            args.get("subcommand")
                .and_then(Value::as_str)
                .unwrap_or("css-seo-engine")
        ),
        "verify_browser" => format!(
            "Verify · {}",
            args.get("url").and_then(Value::as_str).unwrap_or("url")
        ),
        "propose_plan" => compact_plan_title(args),
        "update_plan" => {
            if let (Some(idx), Some(status)) = (
                args.get("step_index").and_then(Value::as_u64),
                args.get("status").and_then(Value::as_str),
            ) {
                let label = match status {
                    "in_progress" => "In progress",
                    "completed" => "Completed",
                    _ => "Pending",
                };
                format!("Step {idx} · {label}")
            } else {
                "Update checklist".to_string()
            }
        }
        other => other.to_string(),
    }
}

pub fn compact_plan_title(args: &Value) -> String {
    let raw = args
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let step_count = args
        .get("steps")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let suffix = match step_count {
        0 => String::new(),
        1 => " (1 step)".to_string(),
        n => format!(" ({n} steps)"),
    };
    if raw.is_empty() {
        return format!("Plan{suffix}");
    }
    let cleaned = raw
        .strip_prefix("Plan:")
        .or_else(|| raw.strip_prefix("Approve Plan:"))
        .or_else(|| raw.strip_prefix("Plan ·"))
        .map(str::trim)
        .unwrap_or(&raw);
    let mut headline: String = cleaned.chars().take(48).collect();
    if cleaned.chars().count() > 48 {
        headline.push('…');
    }
    format!("Plan · {headline}{suffix}")
}

pub async fn execute_tool(
    cwd: &Path,
    name: &str,
    args: &Value,
    mode: AgentMode,
    read_only_prompt: bool,
    cancel: CancellationToken,
) -> ToolOutcome {
    let title = tool_title(name, args);
    let kind = tool_kind(name);

    if mode == AgentMode::Plan {
        if matches!(name, "edit_file" | "write_file") {
            return err_outcome(
                title,
                kind,
                format!(
                    "blocked: `{name}` is disabled in Plan mode (read-only); switch to Code mode to apply changes"
                ),
            );
        }
        if name == "run_command" {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            if is_mutating_command(cmd) {
                return err_outcome(
                    title,
                    kind,
                    "blocked: mutating command is disabled in Plan mode (read-only); switch to Code mode to execute it",
                );
            }
        }
    } else if read_only_prompt && matches!(name, "edit_file" | "write_file") {
        return err_outcome(
            title,
            kind,
            format!("blocked: `{name}` is disabled because this prompt is read-only"),
        );
    }

    match name {
        "read_file" => run_read_file(cwd, args, title),
        "edit_file" => run_edit_file(cwd, args, title),
        "write_file" => run_write_file(cwd, args, title),
        "find_files" => {
            let cwd_owned = cwd.to_path_buf();
            let args_owned = args.clone();
            let title_clone = title.clone();
            tokio::task::spawn_blocking(move || {
                run_find_files(&cwd_owned, &args_owned, title_clone, &cancel)
            })
            .await
            .unwrap_or_else(|e| err_outcome(title, "search", format!("find_files task failed: {e}")))
        }
        "grep_files" => {
            let cwd_owned = cwd.to_path_buf();
            let args_owned = args.clone();
            let title_clone = title.clone();
            tokio::task::spawn_blocking(move || {
                run_grep_files(&cwd_owned, &args_owned, title_clone, &cancel)
            })
            .await
            .unwrap_or_else(|e| err_outcome(title, "search", format!("grep_files task failed: {e}")))
        }
        "run_command" => run_command_tool(cwd, args, title, cancel).await,
        "css_seo_engine" => run_css_seo_engine(cwd, args, title, cancel).await,
        "verify_browser" => run_verify_browser(args, title, cancel).await,
        _ => ToolOutcome {
            ok: false,
            title,
            kind,
            output: format!("unknown tool `{name}`"),
            locations: Vec::new(),
            diff: None,
            cancelled: false,
        },
    }
}

fn err_outcome(title: String, kind: &'static str, msg: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        ok: false,
        title,
        kind,
        output: msg.into(),
        locations: Vec::new(),
        diff: None,
        cancelled: false,
    }
}

fn run_read_file(cwd: &Path, args: &Value, title: String) -> ToolOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return err_outcome(title, "read", "missing required parameter `path`");
    };
    let resolved = match resolve_workspace_path(cwd, raw_path, true) {
        Ok(p) => p,
        Err(e @ PolicyError::NotFound(_, _)) => {
            let snapshot = workspace_layout_snapshot(cwd);
            let msg = if snapshot.is_empty() {
                format!("{e}. Call `find_files` to discover actual paths in this workspace.")
            } else {
                format!(
                    "{e}. Workspace is NOT empty — actual layout:\n{snapshot}\nCall `find_files` to discover real paths before declaring blocked."
                )
            };
            return err_outcome(title, "read", msg);
        }
        Err(e) => return err_outcome(title, "read", e.to_string()),
    };

    let bytes = match fs::read(&resolved) {
        Ok(b) => b,
        Err(e) => return err_outcome(title, "read", format!("failed to read `{raw_path}`: {e}")),
    };
    let truncated_bytes = bytes.len() > MAX_READ_BYTES;
    let slice = bytes.get(..bytes.len().min(MAX_READ_BYTES)).unwrap_or(&[]);
    let content = String::from_utf8_lossy(slice);
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();

    let start = args
        .get("start_line")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(1)
        .max(1);
    let default_end = start.saturating_add(MAX_READ_LINES).saturating_sub(1);
    let end = args
        .get("end_line")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(default_end)
        .max(start)
        .min(start.saturating_add(MAX_READ_LINES).saturating_sub(1))
        .min(total);

    let mut out = String::new();
    if total == 0 {
        out.push_str("(empty file)\n");
    } else if start > total {
        out.push_str(&format!(
            "(start_line {start} is past end of file; file has {total} lines)\n"
        ));
    } else {
        for (idx, line) in lines
            .iter()
            .enumerate()
            .skip(start.saturating_sub(1))
            .take(end.saturating_sub(start).saturating_add(1))
        {
            out.push_str(&format!("{}| {line}\n", idx.saturating_add(1)));
        }
        if end < total || truncated_bytes {
            out.push_str(&format!(
                "[truncated: showing lines {start}..{end} of {total}]\n"
            ));
        }
    }

    ToolOutcome {
        ok: true,
        title,
        kind: "read",
        output: out,
        locations: vec![ToolLocation {
            path: resolved,
            line: u32::try_from(start).ok(),
        }],
        diff: None,
        cancelled: false,
    }
}

fn check_modern_stack_guard(raw_path: &str, added_text: &str) -> Option<&'static str> {
    let lower = raw_path.to_ascii_lowercase();
    let file_name = Path::new(&lower)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if matches!(file_name, "svelte.config.js" | "svelte.config.mjs" | "svelte.config.ts") {
        return Some(
            "STACK_LOCK: SvelteKit 3.4 removed svelte.config.js. Put sveltekit({ adapter, preprocess }) directly inside vite.config.ts.",
        );
    }
    let is_web_code = lower.ends_with(".svelte")
        || lower.ends_with(".ts")
        || lower.ends_with(".mts")
        || lower.ends_with(".js")
        || lower.ends_with(".mjs")
        || lower.ends_with(".css")
        || file_name == "package.json";
    if !is_web_code {
        return None;
    }
    if added_text.contains("$lib/") {
        return Some(
            "STACK_LOCK: SvelteKit 3.4 removed $lib/. Declare \"#lib/*\": \"./src/lib/*\" in package.json#imports and import from '#lib/...' with explicit extensions.",
        );
    }
    if added_text.contains("$app/stores") {
        return Some(
            "STACK_LOCK: SvelteKit 3.4 removed $app/stores. Import page, navigating, updated from '$app/state'.",
        );
    }
    if added_text.contains("from 'vitest'") || added_text.contains("from \"vitest\"") {
        return Some(
            "STACK_LOCK: Import test primitives from 'vite-plus/test' instead of standalone 'vitest'.",
        );
    }
    if added_text.contains("from 'zod'") || added_text.contains("from \"zod\"") {
        return Some(
            "STACK_LOCK: Use Valibot (`import * as v from 'valibot'`) instead of 'zod'.",
        );
    }
    if added_text.contains("tailwindcss") || added_text.contains("lucide-svelte") {
        return Some(
            "STACK_LOCK: tailwindcss and lucide-svelte are banned. Use Native Modern CSS (@layer, OKLCH, clamp(rem + vi), @container) and inline semantic SVG.",
        );
    }
    None
}

fn check_design_stub_warning(raw_path: &str, content: &str) -> Option<&'static str> {
    let lower = raw_path.to_ascii_lowercase();
    if lower.ends_with(".svelte")
        && (content.contains("export let ")
            || content.contains("createEventDispatcher")
            || content.contains("<slot"))
    {
        return Some(
            "[DESIGN_GUARD] Legacy Svelte 4 syntax detected (`export let` / `createEventDispatcher` / `<slot>`). Refactor to Svelte 5 runes (`$props()`, callback props, `{@render children?.()}`).",
        );
    }
    if (lower.ends_with(".ts") || lower.ends_with(".js") || lower.ends_with(".svelte"))
        && (content.contains("IcosahedronGeometry(") || content.contains("BoxGeometry("))
        && !content.contains("ShaderMaterial")
        && !content.contains("LatheGeometry")
        && !content.contains("ExtrudeGeometry")
        && !content.contains("TubeGeometry")
    {
        return Some(
            "[DESIGN_GUARD] Bare Three.js primitive stub (`IcosahedronGeometry`/`BoxGeometry`) detected without custom `ShaderMaterial` or sculpted procedural geometry (`LatheGeometry`/`ExtrudeGeometry`/`TubeGeometry`). Replace toy primitives with real sculpted geometry and custom shaders.",
        );
    }
    None
}

fn run_edit_file(cwd: &Path, args: &Value, title: String) -> ToolOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return err_outcome(title, "edit", "missing required parameter `path`");
    };
    let Some(search) = args.get("search").and_then(Value::as_str) else {
        return err_outcome(title, "edit", "missing required parameter `search`");
    };
    let Some(replace) = args.get("replace").and_then(Value::as_str) else {
        return err_outcome(title, "edit", "missing required parameter `replace`");
    };
    if search.is_empty() {
        return err_outcome(title, "edit", "`search` cannot be empty");
    }
    if search == replace {
        return err_outcome(
            title,
            "edit",
            "error: no-op edit — search and replace are identical; provide a real code change",
        );
    }
    if let Some(violation) = check_modern_stack_guard(raw_path, replace) {
        return err_outcome(title, "edit", violation);
    }

    let resolved = match resolve_workspace_path(cwd, raw_path, true) {
        Ok(p) => p,
        Err(e) => return err_outcome(title, "edit", e.to_string()),
    };
    let old_text = match fs::read_to_string(&resolved) {
        Ok(s) => s,
        Err(e) => return err_outcome(title, "edit", format!("failed to read `{raw_path}`: {e}")),
    };

    let match_offsets: Vec<usize> = old_text.match_indices(search).map(|(idx, _)| idx).collect();
    if match_offsets.is_empty() {
        let first_line = search
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let hint = if !first_line.is_empty() {
            let near_lines: Vec<String> = old_text
                .lines()
                .enumerate()
                .filter(|(_, l)| l.trim().contains(first_line))
                .map(|(i, _)| i.saturating_add(1).to_string())
                .take(3)
                .collect();
            if near_lines.is_empty() {
                String::new()
            } else {
                format!(
                    " (similar text near line {}; re-read the file for exact whitespace/indentation)",
                    near_lines.join(", ")
                )
            }
        } else {
            String::new()
        };
        return err_outcome(
            title,
            "edit",
            format!("`search` text not found in `{raw_path}`{hint}"),
        );
    }
    if match_offsets.len() > 1 {
        let line_nums: Vec<String> = match_offsets
            .iter()
            .take(5)
            .map(|&off| {
                old_text
                    .get(..off)
                    .unwrap_or("")
                    .bytes()
                    .filter(|&b| b == b'\n')
                    .count()
                    .saturating_add(1)
                    .to_string()
            })
            .collect();
        return err_outcome(
            title,
            "edit",
            format!(
                "`search` matched {} times in `{raw_path}` (at lines {}); include more surrounding lines to make it unique",
                match_offsets.len(),
                line_nums.join(", ")
            ),
        );
    }

    let edit_line = match_offsets.first().and_then(|&off| {
        let ln = old_text
            .get(..off)
            .unwrap_or("")
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            .saturating_add(1);
        u32::try_from(ln).ok()
    });
    let new_text = old_text.replacen(search, replace, 1);
    if let Err(e) = atomic_write(&resolved, new_text.as_bytes()) {
        return err_outcome(title, "edit", format!("failed to write `{raw_path}`: {e}"));
    }

    let unified = build_unified_diff(raw_path, &old_text, &new_text);
    ToolOutcome {
        ok: true,
        title,
        kind: "edit",
        output: unified.clone(),
        locations: vec![ToolLocation {
            path: resolved.clone(),
            line: edit_line,
        }],
        diff: Some(DiffPayload {
            path: resolved.to_string_lossy().to_string(),
            old_text,
            new_text,
            unified,
        }),
        cancelled: false,
    }
}

fn run_write_file(cwd: &Path, args: &Value, title: String) -> ToolOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return err_outcome(title, "edit", "missing required parameter `path`");
    };
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        return err_outcome(title, "edit", "missing required parameter `content`");
    };
    if let Some(violation) = check_modern_stack_guard(raw_path, content) {
        return err_outcome(title, "edit", violation);
    }

    let resolved = match resolve_workspace_path(cwd, raw_path, false) {
        Ok(p) => p,
        Err(e) => return err_outcome(title, "edit", e.to_string()),
    };

    let old_text = fs::read_to_string(&resolved).unwrap_or_default();
    if let Some(parent) = resolved.parent()
        && let Err(e) = fs::create_dir_all(parent)
    {
        return err_outcome(title, "edit", format!("failed to create parent dir: {e}"));
    }

    if let Err(e) = atomic_write(&resolved, content.as_bytes()) {
        return err_outcome(title, "edit", format!("failed to write `{raw_path}`: {e}"));
    }

    let unified = build_unified_diff(raw_path, &old_text, content);
    let mut summary = format!("wrote {} bytes to {raw_path}\n{unified}", content.len());
    if let Some(warning) = check_design_stub_warning(raw_path, content) {
        summary.push_str("\n\n");
        summary.push_str(warning);
    }
    ToolOutcome {
        ok: true,
        title,
        kind: "edit",
        output: summary,
        locations: vec![ToolLocation {
            path: resolved.clone(),
            line: Some(1),
        }],
        diff: Some(DiffPayload {
            path: resolved.to_string_lossy().to_string(),
            old_text,
            new_text: content.to_string(),
            unified,
        }),
        cancelled: false,
    }
}

fn run_find_files(
    cwd: &Path,
    args: &Value,
    title: String,
    cancel: &CancellationToken,
) -> ToolOutcome {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .filter(|s| !s.is_empty());
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(200)
        .clamp(1, 1000);

    let canonical_root = match fs::canonicalize(cwd) {
        Ok(p) => p,
        Err(e) => return err_outcome(title, "search", format!("invalid workspace: {e}")),
    };

    let mut rel_paths = Vec::new();
    let mut locations = Vec::new();
    let mut total_walked = 0_usize;
    let mut top_entries: Vec<String> = Vec::new();
    for entry in WalkBuilder::new(&canonical_root).build().flatten() {
        if cancel.is_cancelled() {
            return ToolOutcome {
                ok: false,
                title,
                kind: "search",
                output: "find_files cancelled".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: true,
            };
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(&canonical_root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().to_string();
        total_walked = total_walked.saturating_add(1);
        if top_entries.len() < 12 {
            let top = if let Some((dir, _)) = rel_str.split_once('/') {
                format!("{dir}/")
            } else {
                rel_str.clone()
            };
            if !top_entries.contains(&top) {
                top_entries.push(top);
            }
        }
        if let Some(ref pat) = pattern
            && !glob_or_substr_match(&rel_str.to_ascii_lowercase(), pat)
        {
            continue;
        }
        rel_paths.push(rel_str);
        if locations.len() < 20 {
            locations.push(ToolLocation {
                path: path.to_path_buf(),
                line: None,
            });
        }
        if rel_paths.len() >= max_results {
            break;
        }
    }
    rel_paths.sort();
    top_entries.sort();

    let output = if rel_paths.is_empty() {
        if total_walked > 0 {
            let pat_desc = pattern.as_deref().unwrap_or("*");
            format!(
                "(no files matched pattern `{pat_desc}` — workspace is NOT empty: {total_walked} files present; top-level entries: {}. Retry with pattern \"*\" or omit pattern.)",
                top_entries.join(", ")
            )
        } else {
            "(no matching files)".to_string()
        }
    } else {
        rel_paths.join("\n")
    };

    ToolOutcome {
        ok: true,
        title,
        kind: "search",
        output,
        locations,
        diff: None,
        cancelled: false,
    }
}

fn run_grep_files(
    cwd: &Path,
    args: &Value,
    title: String,
    cancel: &CancellationToken,
) -> ToolOutcome {
    let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
        return err_outcome(title, "search", "missing required parameter `pattern`");
    };
    if pattern.is_empty() {
        return err_outcome(title, "search", "`pattern` cannot be empty");
    }
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(100)
        .clamp(1, 500);

    let search_root = match args.get("path").and_then(Value::as_str) {
        Some(raw) if !raw.is_empty() => match resolve_workspace_path(cwd, raw, true) {
            Ok(p) => p,
            Err(e) => return err_outcome(title, "search", e.to_string()),
        },
        _ => match fs::canonicalize(cwd) {
            Ok(p) => p,
            Err(e) => return err_outcome(title, "search", format!("invalid workspace: {e}")),
        },
    };
    let canonical_root = match fs::canonicalize(cwd) {
        Ok(p) => p,
        Err(e) => return err_outcome(title, "search", format!("invalid workspace: {e}")),
    };

    let regex = Regex::new(pattern)
        .or_else(|_| Regex::new(&regex::escape(pattern)))
        .ok();
    let Some(re) = regex else {
        return err_outcome(title, "search", "invalid search pattern");
    };

    let mut hits = Vec::new();
    let mut locations = Vec::new();
    for entry in WalkBuilder::new(&search_root).build().flatten() {
        if cancel.is_cancelled() {
            return ToolOutcome {
                ok: false,
                title,
                kind: "search",
                output: "grep_files cancelled".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: true,
            };
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        let rel = path
            .strip_prefix(&canonical_root)
            .unwrap_or(path)
            .to_string_lossy();
        for (idx, line) in content.lines().enumerate() {
            if re.is_match(line) {
                let line_num = idx.saturating_add(1);
                hits.push(format!("{rel}:{line_num}: {line}"));
                if locations.len() < 20 {
                    locations.push(ToolLocation {
                        path: path.to_path_buf(),
                        line: u32::try_from(line_num).ok(),
                    });
                }
                if hits.len() >= max_results {
                    break;
                }
            }
        }
        if hits.len() >= max_results {
            break;
        }
    }

    ToolOutcome {
        ok: true,
        title,
        kind: "search",
        output: if hits.is_empty() {
            "(no matches)".to_string()
        } else {
            hits.join("\n")
        },
        locations,
        diff: None,
        cancelled: false,
    }
}

fn is_long_running_server_command(command: &str) -> bool {
    let trimmed = command.trim();
    if trimmed.is_empty()
        || trimmed.contains("&&")
        || trimmed.contains("||")
        || trimmed.contains(';')
        || trimmed.contains('\n')
        || trimmed.ends_with('&')
    {
        return false;
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    match parts.as_slice() {
        ["pnpm" | "vp", "dev" | "preview" | "start", ..] => true,
        ["pnpm" | "vp", "run", "dev" | "preview" | "start", ..] => true,
        ["vite", ..] => !parts.iter().any(|p| matches!(*p, "build" | "--version" | "-v" | "--help" | "-h")),
        ["cargo", "watch", ..] => true,
        ["python" | "python3", "-m", "http.server", ..] => true,
        _ => false,
    }
}

async fn run_background_command(
    cwd: &Path,
    command: &str,
    title: String,
    cancel: CancellationToken,
) -> ToolOutcome {
    static BG_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = BG_SEQ.fetch_add(1, Ordering::Relaxed);
    let log_path = std::env::temp_dir().join(format!(
        "forge-acp-bg-{}-{seq}.log",
        std::process::id()
    ));

    let log_file = match fs::File::create(&log_path) {
        Ok(f) => f,
        Err(e) => return err_outcome(title, "execute", format!("failed to create bg log: {e}")),
    };
    let log_file_err = match log_file.try_clone() {
        Ok(f) => f,
        Err(e) => return err_outcome(title, "execute", format!("failed to clone bg log: {e}")),
    };

    let mut cmd = std::process::Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err));

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return err_outcome(title, "execute", format!("failed to spawn background command: {e}")),
    };
    let pid = child.id();

    // Wait briefly so we capture the server startup banner/URL or immediate crash.
    for _ in 0..25 {
        if cancel.is_cancelled() {
            let _ = child.kill();
            return ToolOutcome {
                ok: false,
                title,
                kind: "execute",
                output: "cancelled".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: true,
            };
        }
        if let Ok(Some(status)) = child.try_wait() {
            let log_text = fs::read_to_string(&log_path).unwrap_or_default();
            let snippet: String = log_text.chars().take(4096).collect();
            let code = status.code().unwrap_or(-1);
            return ToolOutcome {
                ok: status.success(),
                title,
                kind: "execute",
                output: format!(
                    "background command exited immediately (exit_code: {code})\nlog: {}\noutput:\n{}",
                    log_path.display(),
                    snippet
                ),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            };
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    let log_text = fs::read_to_string(&log_path).unwrap_or_default();
    let snippet: String = log_text.chars().take(4096).collect();
    ToolOutcome {
        ok: true,
        title,
        kind: "execute",
        output: format!(
            "started in background (pid: {pid}, log: {})\nstartup output:\n{}",
            log_path.display(),
            if snippet.trim().is_empty() {
                "(starting — no output yet; check log file)"
            } else {
                snippet.trim()
            }
        ),
        locations: Vec::new(),
        diff: None,
        cancelled: false,
    }
}

async fn run_command_tool(
    cwd: &Path,
    args: &Value,
    title: String,
    cancel: CancellationToken,
) -> ToolOutcome {
    let Some(command) = args.get("command").and_then(Value::as_str) else {
        return err_outcome(title, "execute", "missing required parameter `command`");
    };
    let background = args
        .get("background")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| is_long_running_server_command(command));
    if background {
        return run_background_command(cwd, command, title, cancel).await;
    }
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_CMD_TIMEOUT_SECS)
        .clamp(1, MAX_CMD_TIMEOUT_SECS);

    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return err_outcome(title, "execute", format!("failed to spawn command: {e}")),
    };

    let pid = child.id();
    let stdout_task = child.stdout.take().map(spawn_bounded_reader);
    let stderr_task = child.stderr.take().map(spawn_bounded_reader);

    let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs));
    tokio::pin!(timeout);

    enum WaitResult {
        Exited(std::io::Result<std::process::ExitStatus>),
        TimedOut,
        Cancelled,
    }

    let wait_res = tokio::select! {
        biased;
        () = cancel.cancelled() => WaitResult::Cancelled,
        () = &mut timeout => WaitResult::TimedOut,
        status = child.wait() => WaitResult::Exited(status),
    };

    match wait_res {
        WaitResult::Cancelled => {
            kill_process_tree(pid, &mut child).await;
            if let Some((t, _)) = stdout_task {
                t.abort();
            }
            if let Some((t, _)) = stderr_task {
                t.abort();
            }
            ToolOutcome {
                ok: false,
                title,
                kind: "execute",
                output: "command cancelled".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: true,
            }
        }
        WaitResult::TimedOut => {
            kill_process_tree(pid, &mut child).await;
            if let Some((t, _)) = stdout_task {
                t.abort();
            }
            if let Some((t, _)) = stderr_task {
                t.abort();
            }
            err_outcome(
                title,
                "execute",
                format!("command timed out after {timeout_secs}s"),
            )
        }
        WaitResult::Exited(status_res) => {
            let drain_grace = Duration::from_millis(250);
            let stdout = match stdout_task {
                Some((t, cap)) => drain_bounded_reader(t, cap, drain_grace).await,
                None => String::new(),
            };
            let stderr = match stderr_task {
                Some((t, cap)) => drain_bounded_reader(t, cap, drain_grace).await,
                None => String::new(),
            };
            let exit_code = status_res.ok().and_then(|s| s.code()).unwrap_or(-1);
            let output = format!("exit_code: {exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}");
            ToolOutcome {
                ok: exit_code == 0,
                title,
                kind: "execute",
                output,
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        }
    }
}

#[derive(Default)]
struct BoundedCapture {
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
    total_bytes: usize,
}

impl BoundedCapture {
    fn push(&mut self, slice: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(slice.len());
        if self.head.len() < MAX_CMD_OUTPUT_HEAD_BYTES {
            let need = MAX_CMD_OUTPUT_HEAD_BYTES.saturating_sub(self.head.len());
            let take = slice.len().min(need);
            if let Some(h) = slice.get(..take) {
                self.head.extend_from_slice(h);
            }
            if let Some(rest) = slice.get(take..) {
                for &b in rest {
                    if self.tail.len() == MAX_CMD_OUTPUT_TAIL_BYTES {
                        let _ = self.tail.pop_front();
                    }
                    self.tail.push_back(b);
                }
            }
        } else {
            for &b in slice {
                if self.tail.len() == MAX_CMD_OUTPUT_TAIL_BYTES {
                    let _ = self.tail.pop_front();
                }
                self.tail.push_back(b);
            }
        }
    }

    fn render(&self) -> String {
        if self.total_bytes <= MAX_CMD_OUTPUT_BYTES {
            let mut combined = self.head.clone();
            combined.extend(self.tail.iter().copied());
            return String::from_utf8_lossy(&combined).to_string();
        }
        let omitted = self
            .total_bytes
            .saturating_sub(self.head.len().saturating_add(self.tail.len()));
        let head_str = String::from_utf8_lossy(&self.head);
        let tail_bytes: Vec<u8> = self.tail.iter().copied().collect();
        let tail_str = String::from_utf8_lossy(&tail_bytes);
        format!("{head_str}\n\n[output truncated: {omitted} bytes omitted]\n\n{tail_str}")
    }
}

fn spawn_bounded_reader<R>(
    mut reader: R,
) -> (
    tokio::task::JoinHandle<()>,
    std::sync::Arc<std::sync::Mutex<BoundedCapture>>,
)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let capture = std::sync::Arc::new(std::sync::Mutex::new(BoundedCapture::default()));
    let cap_clone = std::sync::Arc::clone(&capture);
    let handle = tokio::spawn(async move {
        let mut chunk = [0_u8; 4096];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let slice = chunk.get(..n).unwrap_or(&[]);
                    if let Ok(mut guard) = cap_clone.lock() {
                        guard.push(slice);
                    }
                }
            }
        }
    });
    (handle, capture)
}

async fn drain_bounded_reader(
    mut handle: tokio::task::JoinHandle<()>,
    capture: std::sync::Arc<std::sync::Mutex<BoundedCapture>>,
    grace: Duration,
) -> String {
    if tokio::time::timeout(grace, &mut handle).await.is_err() {
        handle.abort();
    }
    capture
        .lock()
        .map(|guard| guard.render())
        .unwrap_or_default()
}

async fn kill_process_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
    if let Some(p) = pid {
        let _ = Command::new("pkill")
            .arg("-KILL")
            .arg("-P")
            .arg(p.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = child.kill().await;
}

fn atomic_write(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".forge-acp-tmp-{}-{seq}", std::process::id());
    let tmp_path = parent.join(tmp_name);
    fs::write(&tmp_path, bytes)?;
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

const SNAPSHOT_SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".svelte-kit",
    ".next",
    "dist",
    "build",
    ".venv",
    "__pycache__",
];

fn list_dir_entries_compact(dir: &Path, limit: usize) -> Vec<String> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<String> = Vec::new();
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if SNAPSHOT_SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let is_dir = entry.file_type().is_ok_and(|ft| ft.is_dir());
        if is_dir {
            entries.push(format!("{name}/"));
        } else {
            entries.push(name);
        }
    }
    entries.sort();
    entries.truncate(limit);
    entries
}

pub(crate) fn workspace_layout_snapshot(cwd: &Path) -> String {
    let root_entries = list_dir_entries_compact(cwd, 24);
    if root_entries.is_empty() {
        return String::new();
    }
    let mut lines = vec![format!("- Root: {}", root_entries.join(", "))];
    let src_dir = cwd.join("src");
    if src_dir.is_dir() {
        let src_entries: Vec<String> = list_dir_entries_compact(&src_dir, 16)
            .into_iter()
            .map(|e| format!("src/{e}"))
            .collect();
        if !src_entries.is_empty() {
            lines.push(format!("- src: {}", src_entries.join(", ")));
        }
        let routes_dir = src_dir.join("routes");
        if routes_dir.is_dir() {
            let route_entries: Vec<String> = list_dir_entries_compact(&routes_dir, 12)
                .into_iter()
                .map(|e| format!("src/routes/{e}"))
                .collect();
            if !route_entries.is_empty() {
                lines.push(format!("- routes: {}", route_entries.join(", ")));
            }
        }
    }
    lines.join("\n")
}

const MAX_GLOB_EXPANSIONS: usize = 32;

fn find_first_brace_group(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut start: Option<usize> = None;
    let mut depth = 0_usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            if depth == 0 {
                start = Some(i);
            }
            depth = depth.saturating_add(1);
        } else if b == b'}' && depth > 0 {
            depth = depth.saturating_sub(1);
            if depth == 0
                && let Some(st) = start
            {
                if i > st.saturating_add(1) {
                    return Some((st, i));
                }
                start = None;
            }
        }
    }
    None
}

fn expand_glob_braces(pattern: &str) -> Vec<String> {
    let mut queue: Vec<String> = vec![pattern.to_string()];
    for _ in 0..16 {
        let mut next: Vec<String> = Vec::new();
        let mut expanded_any = false;
        for item in queue {
            if let Some((open, close)) = find_first_brace_group(&item) {
                expanded_any = true;
                let prefix = item.get(..open).unwrap_or("");
                let inner = item.get(open.saturating_add(1)..close).unwrap_or("");
                let suffix = item.get(close.saturating_add(1)..).unwrap_or("");
                for alt in inner.split(',') {
                    if next.len() >= MAX_GLOB_EXPANSIONS {
                        break;
                    }
                    next.push(format!("{prefix}{alt}{suffix}"));
                }
            } else if next.len() < MAX_GLOB_EXPANSIONS {
                next.push(item);
            }
            if next.len() >= MAX_GLOB_EXPANSIONS {
                break;
            }
        }
        queue = next;
        if !expanded_any {
            break;
        }
    }
    queue
}

fn wildcard_match_segment(text: &str, pat: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    let (mut ti, mut pi) = (0_usize, 0_usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0_usize;
    while ti < t.len() {
        if let Some(&pc) = p.get(pi)
            && (pc == '?' || Some(&pc) == t.get(ti))
        {
            ti = ti.saturating_add(1);
            pi = pi.saturating_add(1);
        } else if p.get(pi) == Some(&'*') {
            star_pi = Some(pi);
            star_ti = ti;
            pi = pi.saturating_add(1);
        } else if let Some(sp) = star_pi {
            pi = sp.saturating_add(1);
            star_ti = star_ti.saturating_add(1);
            ti = star_ti;
        } else {
            return false;
        }
    }
    while p.get(pi) == Some(&'*') {
        pi = pi.saturating_add(1);
    }
    pi == p.len()
}

fn glob_match_path_segments(path_segs: &[&str], pat_segs: &[&str]) -> bool {
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    let mut visited: Vec<bool> = vec![false; (path_segs.len() + 1) * (pat_segs.len() + 1)];
    let stride = pat_segs.len().saturating_add(1);
    while let Some((pi, qi)) = stack.pop() {
        if pi == path_segs.len() && qi == pat_segs.len() {
            return true;
        }
        let key = pi.saturating_mul(stride).saturating_add(qi);
        if visited.get(key).copied().unwrap_or(true) {
            continue;
        }
        if let Some(slot) = visited.get_mut(key) {
            *slot = true;
        }
        let Some(&pseg) = pat_segs.get(qi) else {
            continue;
        };
        if pseg == "**" {
            // Match zero segments
            stack.push((pi, qi.saturating_add(1)));
            // Match one or more segments
            if pi < path_segs.len() {
                stack.push((pi.saturating_add(1), qi));
            }
        } else if let Some(&hseg) = path_segs.get(pi)
            && wildcard_match_segment(hseg, pseg)
        {
            stack.push((pi.saturating_add(1), qi.saturating_add(1)));
        }
    }
    false
}

fn glob_or_substr_match(haystack: &str, pattern: &str) -> bool {
    let trimmed = pattern.trim();
    if trimmed.is_empty() || trimmed == "*" || trimmed == "**" || trimmed == "**/*" {
        return true;
    }
    let variants = expand_glob_braces(trimmed);
    let file_name = Path::new(haystack)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(haystack);

    for raw_var in variants {
        let var = raw_var.trim().trim_start_matches("./");
        if var.is_empty() || var == "*" || var == "**" || var == "**/*" {
            return true;
        }
        if !var.contains('*') && !var.contains('?') {
            if haystack.contains(var) || file_name.contains(var) {
                return true;
            }
            continue;
        }
        if var.contains('/') {
            let h_segs: Vec<&str> = haystack.split('/').filter(|s| !s.is_empty()).collect();
            let p_segs: Vec<&str> = var.split('/').filter(|s| !s.is_empty()).collect();
            if glob_match_path_segments(&h_segs, &p_segs) {
                return true;
            }
        } else if wildcard_match_segment(file_name, var) || wildcard_match_segment(haystack, var) {
            return true;
        }
    }
    false
}

fn build_unified_diff(display_path: &str, old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines.get(prefix) == new_lines.get(prefix)
    {
        prefix = prefix.saturating_add(1);
    }

    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines.get(old_end.saturating_sub(1)) == new_lines.get(new_end.saturating_sub(1))
    {
        old_end = old_end.saturating_sub(1);
        new_end = new_end.saturating_sub(1);
    }

    let ctx_start = prefix.saturating_sub(2);
    let old_ctx_end = old_end.saturating_add(2).min(old_lines.len());
    let new_ctx_end = new_end.saturating_add(2).min(new_lines.len());

    let mut diff = format!(
        "--- a/{display_path}\n+++ b/{display_path}\n@@ -{},{} +{},{} @@\n",
        ctx_start.saturating_add(1),
        old_ctx_end.saturating_sub(ctx_start),
        ctx_start.saturating_add(1),
        new_ctx_end.saturating_sub(ctx_start)
    );

    for line in old_lines.get(ctx_start..prefix).unwrap_or(&[]) {
        diff.push_str(&format!(" {line}\n"));
    }
    for line in old_lines.get(prefix..old_end).unwrap_or(&[]) {
        diff.push_str(&format!("-{line}\n"));
    }
    for line in new_lines.get(prefix..new_end).unwrap_or(&[]) {
        diff.push_str(&format!("+{line}\n"));
    }
    for line in old_lines.get(old_end..old_ctx_end).unwrap_or(&[]) {
        diff.push_str(&format!(" {line}\n"));
    }
    diff
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::{expand_glob_braces, glob_or_substr_match, run_find_files};

    #[test]
    fn glob_matches_recursive_brace_extensions() {
        let pat = "**/*.{html,css,js,ts,svelte}";
        assert!(glob_or_substr_match("index.html", pat));
        assert!(glob_or_substr_match("src/routes/+page.svelte", pat));
        assert!(glob_or_substr_match("src/app.css", pat));
        assert!(glob_or_substr_match("src/lib/util.ts", pat));
        assert!(glob_or_substr_match("static/app.js", pat));
        assert!(!glob_or_substr_match("cargo.toml", pat));
        assert!(!glob_or_substr_match("readme.md", pat));
    }

    #[test]
    fn glob_matches_basename_brace_extensions_and_globstar_zero_dirs() {
        let pat = "*.{ts,svelte,css,json,toml}";
        assert!(glob_or_substr_match("frontend/src/routes/+page.svelte", pat));
        assert!(glob_or_substr_match("backend/cargo.toml", pat));
        assert!(!glob_or_substr_match("backend/src/main.rs", pat));

        let nested = "src/**/*.{ts,svelte}";
        assert!(glob_or_substr_match("src/a.ts", nested));
        assert!(glob_or_substr_match("src/lib/components/hero.svelte", nested));
        assert!(!glob_or_substr_match("tests/a.ts", nested));
    }

    #[test]
    fn glob_supports_question_mark_and_substring_fallback() {
        assert!(glob_or_substr_match("src/a1.ts", "src/a?.ts"));
        assert!(!glob_or_substr_match("src/a12.ts", "src/a?.ts"));
        assert!(glob_or_substr_match("src/routes/+page.svelte", "routes"));
    }

    #[test]
    fn glob_handles_malformed_and_adversarial_braces_safely() {
        assert!(!glob_or_substr_match("src/a.ts", "{ts,svelte"));
        assert!(!glob_or_substr_match("src/a.ts", "{}"));
        let expanded = expand_glob_braces("{a,b}{c,d}{e,f}{g,h}{i,j}{k,l}");
        assert!(expanded.len() <= 32);
        assert!(!expanded.is_empty());
    }

    #[test]
    fn run_find_files_matches_svelte_brace_glob_and_reports_non_empty_hint()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::create_dir_all(dir.path().join("src/routes"))?;
        fs::write(dir.path().join("src/routes/+page.svelte"), "<h1>Hello</h1>")?;
        fs::write(dir.path().join("src/app.css"), "body {}")?;
        fs::write(dir.path().join("package.json"), "{}")?;

        let cancel = tokio_util::sync::CancellationToken::new();
        let ui = run_find_files(
            dir.path(),
            &json!({ "pattern": "**/*.{html,css,js,ts,svelte}" }),
            "find_files".to_string(),
            &cancel,
        );
        assert!(ui.ok);
        assert!(ui.output.contains("src/routes/+page.svelte"));
        assert!(ui.output.contains("src/app.css"));
        assert!(!ui.output.contains("package.json"));

        let miss = run_find_files(
            dir.path(),
            &json!({ "pattern": "**/*.rs" }),
            "find_files".to_string(),
            &cancel,
        );
        assert!(miss.ok);
        assert!(miss.output.contains("workspace is NOT empty"));
        assert!(miss.output.contains("src/"));
        assert!(miss.output.contains("package.json"));

        let missing_read = super::run_read_file(
            dir.path(),
            &json!({ "path": "src/pages/index.html" }),
            "read_file".to_string(),
        );
        assert!(!missing_read.ok);
        assert!(missing_read.output.contains("Workspace is NOT empty"));
        assert!(missing_read.output.contains("+page.svelte"));
        assert!(missing_read.output.contains("find_files"));
        Ok(())
    }

    #[tokio::test]
    async fn run_command_with_background_child_holding_pipe_does_not_hang()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cancel = tokio_util::sync::CancellationToken::new();
        let start = std::time::Instant::now();
        // Spawns a detached background child that intentionally inherits stdout/stderr pipe FDs.
        // Previously this hung forever on `stdout_task.await` even after `sh` exited.
        let outcome = super::run_command_tool(
            dir.path(),
            &json!({
                "command": "(sleep 15 &) && echo READY_PIPE_TEST",
                "background": false,
                "timeout_secs": 10
            }),
            "run_command".to_string(),
            cancel,
        )
        .await;
        let elapsed = start.elapsed();
        assert!(outcome.ok, "expected exit 0, got: {}", outcome.output);
        assert!(outcome.output.contains("READY_PIPE_TEST"), "output={}", outcome.output);
        assert!(
            elapsed < std::time::Duration::from_secs(3),
            "run_command hung waiting on background child pipe FD: {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    fn run_edit_file_rejects_noop_identical_search_and_replace()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let target = dir.path().join("main.rs");
        fs::write(&target, "fn main() { println!(\"hi\"); }\n")?;
        let outcome = super::run_edit_file(
            dir.path(),
            &json!({
                "path": "main.rs",
                "search": "println!(\"hi\");",
                "replace": "println!(\"hi\");"
            }),
            "edit_file".to_string(),
        );
        assert!(!outcome.ok, "expected no-op edit_file to fail");
        assert!(
            outcome.output.contains("no-op edit") && outcome.output.contains("identical"),
            "unexpected error output: {}",
            outcome.output
        );
        assert_eq!(
            fs::read_to_string(&target)?,
            "fn main() { println!(\"hi\"); }\n"
        );
        Ok(())
    }
}
