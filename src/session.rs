use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

static PERSIST_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    #[default]
    Code,
    Plan,
}

impl AgentMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Plan => "plan",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "code" | "chat" | "edit" => Some(Self::Code),
            "plan" | "readonly" | "read-only" => Some(Self::Plan),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    #[default]
    Medium,
    High,
}

impl ThinkingLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "fast" | "none" => Some(Self::Off),
            "medium" | "balanced" => Some(Self::Medium),
            "high" | "deep" => Some(Self::High),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanEntry {
    pub content: String,
    pub priority: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_data_urls: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<AssistantToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            image_data_urls: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            image_data_urls: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user_with_images(content: impl Into<String>, image_data_urls: Vec<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            image_data_urls,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: Option<String>, tool_calls: Option<Vec<AssistantToolCall>>) -> Self {
        Self::assistant_with_reasoning(content, None, tool_calls)
    }

    pub fn assistant_with_reasoning(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<AssistantToolCall>>,
    ) -> Self {
        let reasoning_content = reasoning_content.filter(|s| !s.trim().is_empty());
        Self {
            role: "assistant".to_string(),
            content,
            reasoning_content,
            image_data_urls: Vec::new(),
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            image_data_urls: Vec::new(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub cwd: PathBuf,
    pub model: String,
    #[serde(default)]
    pub mode: AgentMode,
    pub thinking: ThinkingLevel,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub updated_at_secs: u64,
    #[serde(default)]
    pub compaction_count: u32,
    #[serde(default)]
    pub active_plan: Vec<PlanEntry>,
    pub messages: Vec<ChatMessage>,
    #[serde(skip)]
    pub active_cancel: Option<CancellationToken>,
    #[serde(skip)]
    pub active_turn_id: u64,
}

impl Session {
    pub fn new(id: String, cwd: PathBuf, model: String) -> Self {
        let system = build_system_prompt(&cwd);
        Self {
            id,
            cwd,
            model,
            mode: AgentMode::Code,
            thinking: ThinkingLevel::Medium,
            title: String::new(),
            updated_at_secs: now_epoch_secs(),
            compaction_count: 0,
            active_plan: Vec::new(),
            messages: vec![ChatMessage::system(system)],
            active_cancel: None,
            active_turn_id: 0,
        }
    }

    pub fn touch(&mut self) {
        self.updated_at_secs = now_epoch_secs();
    }

    pub fn set_title_if_empty(&mut self, prompt: &str) {
        if !self.title.is_empty() {
            return;
        }
        let clean: String = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut title: String = clean.chars().take(72).collect();
        if clean.chars().count() > 72 {
            title.push('…');
        }
        self.title = title;
    }
}

#[derive(Debug, Clone)]
pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn default_dir() -> PathBuf {
        if let Ok(custom) = std::env::var("FORGE_ACP_SESSION_DIR")
            && !custom.trim().is_empty()
        {
            return PathBuf::from(custom);
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home).join(".forge-acp").join("sessions");
        }
        PathBuf::from(".forge-acp-sessions")
    }

    pub fn save(&self, session: &Session) -> std::io::Result<()> {
        let path = self.session_path(&session.id)?;
        fs::create_dir_all(&self.dir)?;
        let bytes = serde_json::to_vec_pretty(session)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let seq = PERSIST_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!(".{}.{}.{seq}.tmp", session.id, std::process::id()));
        fs::write(&tmp, bytes)?;
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    pub fn load(&self, session_id: &str) -> std::io::Result<Session> {
        let path = self.session_path(session_id)?;
        let bytes = fs::read(&path)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    pub fn delete(&self, session_id: &str) -> std::io::Result<()> {
        let path = self.session_path(session_id)?;
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub fn list(&self) -> Vec<Session> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut sessions = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path)
                && let Ok(sess) = serde_json::from_slice::<Session>(&bytes)
            {
                sessions.push(sess);
            }
        }
        sessions.sort_by_key(|a| std::cmp::Reverse(a.updated_at_secs));
        sessions
    }

    fn session_path(&self, session_id: &str) -> std::io::Result<PathBuf> {
        if !is_valid_session_id(session_id) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid session id `{session_id}`"),
            ));
        }
        Ok(self.dir.join(format!("{session_id}.json")))
    }
}

fn is_valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn build_system_prompt(cwd: &Path) -> String {
    let snapshot = crate::tools::workspace_layout_snapshot(cwd);
    let snapshot_block = if snapshot.is_empty() {
        String::new()
    } else {
        format!("\nWorkspace layout snapshot:\n{snapshot}")
    };
    format!(
        "You are Forge ACP, a focused coding assistant operating inside workspace `{}`.{snapshot_block}\n\
         Available tools: read_file, edit_file, write_file, find_files, grep_files, run_command, css_seo_engine, verify_browser, propose_plan, update_plan.\n\
         Guidelines:\n\
         - Be direct, concise, and accurate.\n\
         - Always discover actual project files with `find_files` (or use the exact paths in the workspace layout snapshot above) before reading or editing. Never guess generic paths (like `src/pages/index.html` or `src/styles/global.css`) or declare BLOCKED because a guessed path does not exist.\n\
         - For UI/UX reviews and implementation plans, inspect the real source files (`read_file` on layout/page/CSS/component files) first — never stop with BLOCKED just because no live dev server is running for `css_seo_engine` or `verify_browser`.\n\
         - Whenever the user asks for an implementation plan (or when in Plan mode), after inspecting the relevant files, call `propose_plan` with a crisp title (3-7 words), a concise summary (3-6 short bullets: scope, target files, risk), and ordered steps so the user gets an interactive checklist and compact approval card.\n\
         - While executing a multi-step plan, call `update_plan` to mark each step `in_progress` before starting it and `completed` once verified so the editor checklist updates in real time.\n\
         - Read files before editing them. Use edit_file for targeted changes and write_file for new files.\n\
         - Machine toolchain: use Vite+ (`vp`) or `pnpm` for JS/TS (never invoke `npm`, `yarn`, `bun`, `corepack`, or `brew` — they are intentionally shimmed by toolchain-guard on this machine; if a command ever prints a toolchain-guard message, ignore it and use `vp` or `pnpm`), `uv` for Python, and `mise` for runtimes.\n\
         - Package versions: NEVER guess or pin stale semver versions from memory (e.g. do not invent `typescript-go@7.0.2` or pin old `typescript@5.9.3`/`vite@7.3.5`/`three@0.182.0`). Install unpinned latest (`pnpm add three gsap lenis` / `pnpm add -D typescript vite`) or verify live with `pnpm view <pkg> version` first.\n\
         - Never read lockfiles (`pnpm-lock.yaml`, `package-lock.json`, `Cargo.lock`, `uv.lock`); inspect `package.json`, `Cargo.toml`, or `pyproject.toml` first.\n\
         - Never run blocking dev servers (`pnpm dev`, `vite`, `cargo watch`) in the foreground via `run_command` (120s timeout); launch them detached (`nohup pnpm dev --port 4173 >/tmp/dev.log 2>&1 &`) and verify HTTP 200 via `curl -sf http://127.0.0.1:4173 >/dev/null`.\n\
         - For web applications, never ship toy primitive stubs (`IcosahedronGeometry`/`BoxGeometry` placeholders) or omit requested motion/shader/UI chapters; before finishing, verify `pnpm build` passes, launch the dev server detached, and call `verify_browser` to inspect the live rendered page.\n\
         - Never fabricate exit codes or claim a change succeeded unless command output proves it.\n\
         - When a task is complete, summarize the result briefly and stop.",
        cwd.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_lists_all_canonical_tools_including_css_seo_engine() {
        let prompt = build_system_prompt(Path::new("/tmp"));
        for tool_name in [
            "read_file",
            "edit_file",
            "write_file",
            "find_files",
            "grep_files",
            "run_command",
            "css_seo_engine",
            "verify_browser",
            "propose_plan",
            "update_plan",
        ] {
            assert!(
                prompt.contains(tool_name),
                "system prompt missing tool `{tool_name}`"
            );
        }
    }
}
