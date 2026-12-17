use std::collections::BTreeMap;
use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::session::{AssistantToolCall, ChatMessage, ThinkingLevel, ToolCallFunction};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const READ_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Error)]
pub enum OmlxError {
    #[error("failed to build HTTP client: {0}")]
    ClientBuild(#[source] reqwest::Error),
    #[error("oMLX request failed: {0}")]
    Http(#[source] reqwest::Error),
    #[error("oMLX returned HTTP {0}: {1}")]
    Status(u16, String),
    #[error("oMLX returned invalid JSON: {0}")]
    Json(#[source] serde_json::Error),
    #[error("no live models available at {0}")]
    NoModels(String),
    #[error("selected model `{0}` is no longer available on oMLX (live: {1})")]
    ModelUnavailable(String, String),
    #[error("request cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub model_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Vec<ModelInfo>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Thought(String),
    Text(String),
}

#[derive(Debug, Clone)]
pub struct ChatTurnResult {
    pub text: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<AssistantToolCall>,
    pub usage_tokens: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct OmlxClient {
    base_url: String,
    http: reqwest::Client,
}

impl OmlxClient {
    pub fn new(base_url: impl Into<String>) -> Result<Self, OmlxError> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .build()
            .map_err(OmlxError::ClientBuild)?;
        Ok(Self {
            base_url: trimmed,
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub async fn list_models(&self) -> Result<Vec<ModelInfo>, OmlxError> {
        let url = format!("{}/models", self.base_url);
        let resp = self.http.get(&url).send().await.map_err(OmlxError::Http)?;
        let status = resp.status();
        let body = resp.text().await.map_err(OmlxError::Http)?;
        if !status.is_success() {
            return Err(OmlxError::Status(status.as_u16(), body));
        }
        let parsed: ModelsResponse = serde_json::from_str(&body).map_err(OmlxError::Json)?;
        if parsed.data.is_empty() {
            return Err(OmlxError::NoModels(url));
        }
        Ok(parsed.data)
    }

    pub async fn stream_chat<F>(
        &self,
        model: &str,
        thinking: ThinkingLevel,
        messages: &[ChatMessage],
        tools: &[Value],
        cancel: CancellationToken,
        mut on_event: F,
    ) -> Result<ChatTurnResult, OmlxError>
    where
        F: FnMut(StreamEvent) + Send,
    {
        // Fail-closed: verify selected model is still live before streaming.
        let live_models = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(OmlxError::Cancelled),
            res = self.list_models() => res?,
        };
        let Some(selected_model) = live_models.iter().find(|m| m.id == model) else {
            let names: Vec<&str> = live_models.iter().map(|m| m.id.as_str()).collect();
            return Err(OmlxError::ModelUnavailable(
                model.to_string(),
                names.join(", "),
            ));
        };
        let is_vlm = selected_model
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("vlm"));
        let wire_messages = encode_omlx_messages(messages, is_vlm);
        let payload = build_chat_payload(model, &wire_messages, tools, thinking);

        let url = format!("{}/chat/completions", self.base_url);
        let resp = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(OmlxError::Cancelled),
            res = self.http.post(&url).json(&payload).send() => res.map_err(OmlxError::Http)?,
        };

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            return Err(OmlxError::Status(
                status.as_u16(),
                format_status_error(status.as_u16(), &err_body),
            ));
        }

        let mut stream = resp.bytes_stream();
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut visible_text = String::new();
        let mut reasoning_text = String::new();
        let mut think_parser = ThinkTagParser::default();
        let mut tool_acc: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut usage_tokens: Option<usize> = None;

        loop {
            let next_chunk = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(OmlxError::Cancelled),
                chunk = stream.next() => chunk,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let bytes = chunk_res.map_err(OmlxError::Http)?;
            byte_buf.extend_from_slice(&bytes);

            while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = byte_buf.drain(..=pos).collect();
                process_sse_line(
                    &raw_line,
                    &mut think_parser,
                    &mut visible_text,
                    &mut reasoning_text,
                    &mut tool_acc,
                    &mut usage_tokens,
                    &mut on_event,
                );
            }
        }

        // Flush any trailing SSE line not terminated by `\n`.
        if !byte_buf.is_empty() {
            process_sse_line(
                &byte_buf,
                &mut think_parser,
                &mut visible_text,
                &mut reasoning_text,
                &mut tool_acc,
                &mut usage_tokens,
                &mut on_event,
            );
        }

        for event in think_parser.finish() {
            match event {
                StreamEvent::Text(ref t) => visible_text.push_str(t),
                StreamEvent::Thought(ref t) => reasoning_text.push_str(t),
            }
            on_event(event);
        }

        let tool_calls = tool_acc
            .into_iter()
            .filter_map(|(idx, tc)| {
                if tc.name.is_empty() {
                    return None;
                }
                let id = if tc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id
                };
                Some(AssistantToolCall {
                    id,
                    kind: "function".to_string(),
                    function: ToolCallFunction {
                        name: tc.name,
                        arguments: tc.arguments,
                    },
                })
            })
            .collect();

        let reasoning_content = if reasoning_text.trim().is_empty() {
            None
        } else {
            Some(reasoning_text)
        };

        Ok(ChatTurnResult {
            text: visible_text,
            reasoning_content,
            tool_calls,
            usage_tokens,
        })
    }
}

fn build_chat_payload(
    model: &str,
    wire_messages: &[Value],
    tools: &[Value],
    thinking: ThinkingLevel,
) -> Value {
    let enable_thinking = thinking != ThinkingLevel::Off;
    // Delegate sampling parameters (temperature, top_p, top_k, penalties) to oMLX's
    // per-model `~/.omlx/model_settings.json` so each model uses its verified config
    // instead of being clobbered by a single hardcoded client override.
    let mut payload = json!({
        "model": model,
        "messages": wire_messages,
        "tools": tools,
        "stream": true,
        "stream_options": {
            "include_usage": true
        },
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "preserve_thinking": false
        }
    });
    if let Some(obj) = payload.as_object_mut() {
        match thinking {
            ThinkingLevel::Medium => {
                obj.insert("reasoning_effort".to_string(), json!("medium"));
            }
            ThinkingLevel::High => {
                obj.insert("reasoning_effort".to_string(), json!("xhigh"));
            }
            ThinkingLevel::Off => {}
        }
    }
    payload
}

fn format_status_error(status: u16, body: &str) -> String {
    let collapsed: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut preview: String = collapsed.chars().take(400).collect();
    if collapsed.chars().count() > 400 {
        preview.push('…');
    }
    match status {
        507 => format!(
            "oMLX memory ceiling exceeded (HTTP 507): {preview}. Compact the session or switch to a smaller model."
        ),
        503 => format!("oMLX server temporarily unavailable (HTTP 503): {preview}"),
        _ => preview,
    }
}

fn encode_omlx_messages(messages: &[ChatMessage], is_vlm: bool) -> Vec<Value> {
    let last_user_idx = messages.iter().rposition(|m| m.role == "user");
    messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), Value::String(msg.role.clone()));
            if !msg.image_data_urls.is_empty() && msg.role == "user" {
                if is_vlm {
                    let mut parts = Vec::with_capacity(msg.image_data_urls.len().saturating_add(1));
                    if let Some(ref text) = msg.content
                        && !text.is_empty()
                    {
                        parts.push(json!({ "type": "text", "text": text }));
                    }
                    for url in &msg.image_data_urls {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": url }
                        }));
                    }
                    obj.insert("content".to_string(), Value::Array(parts));
                } else {
                    let mut text = msg.content.clone().unwrap_or_default();
                    let count = msg.image_data_urls.len();
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&format!(
                        "[note: {count} attached image(s) omitted because active model is text-only; switch to a VLM model to inspect images]"
                    ));
                    obj.insert("content".to_string(), Value::String(text));
                }
            } else if let Some(ref content) = msg.content {
                obj.insert("content".to_string(), Value::String(content.clone()));
            }
            if msg.role == "assistant"
                && last_user_idx.is_some_and(|u_idx| idx > u_idx)
                && let Some(ref reasoning) = msg.reasoning_content
                && !reasoning.trim().is_empty()
            {
                obj.insert(
                    "reasoning_content".to_string(),
                    Value::String(reasoning.clone()),
                );
            }
            if let Some(ref calls) = msg.tool_calls
                && let Ok(val) = serde_json::to_value(calls)
            {
                obj.insert("tool_calls".to_string(), val);
            }
            if let Some(ref tc_id) = msg.tool_call_id {
                obj.insert("tool_call_id".to_string(), Value::String(tc_id.clone()));
            }
            Value::Object(obj)
        })
        .collect()
}

fn process_sse_line<F>(
    raw_line: &[u8],
    think_parser: &mut ThinkTagParser,
    visible_text: &mut String,
    reasoning_text: &mut String,
    tool_acc: &mut BTreeMap<usize, PartialToolCall>,
    usage_tokens: &mut Option<usize>,
    on_event: &mut F,
) where
    F: FnMut(StreamEvent),
{
    let line = String::from_utf8_lossy(raw_line);
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return;
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(data) else {
        return;
    };
    process_sse_chunk(
        &val,
        think_parser,
        visible_text,
        reasoning_text,
        tool_acc,
        usage_tokens,
        on_event,
    );
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn process_sse_chunk<F>(
    val: &Value,
    think_parser: &mut ThinkTagParser,
    visible_text: &mut String,
    reasoning_text: &mut String,
    tool_acc: &mut BTreeMap<usize, PartialToolCall>,
    usage_tokens: &mut Option<usize>,
    on_event: &mut F,
) where
    F: FnMut(StreamEvent),
{
    if let Some(usage) = val.get("usage")
        && let Some(total) = usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .or_else(|| {
                let p = usage.get("prompt_tokens").and_then(Value::as_u64)?;
                let c = usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0);
                Some(p.saturating_add(c))
            })
        && let Ok(n) = usize::try_from(total)
        && n > 0
    {
        *usage_tokens = Some(n);
    }

    let Some(delta) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
    else {
        return;
    };

    if let Some(reasoning) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
        && !reasoning.is_empty()
    {
        reasoning_text.push_str(reasoning);
        on_event(StreamEvent::Thought(reasoning.to_string()));
    }

    if let Some(content) = delta.get("content").and_then(Value::as_str)
        && !content.is_empty()
    {
        for event in think_parser.push(content) {
            match event {
                StreamEvent::Text(ref t) => visible_text.push_str(t),
                StreamEvent::Thought(ref t) => reasoning_text.push_str(t),
            }
            on_event(event);
        }
    }

    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
        for (fallback_idx, item) in calls.iter().enumerate() {
            let idx = item
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(fallback_idx);
            let entry = tool_acc.entry(idx).or_default();
            if let Some(id) = item.get("id").and_then(Value::as_str)
                && !id.is_empty()
            {
                entry.id = id.to_string();
            }
            if let Some(func) = item.get("function") {
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    entry.name.push_str(name);
                }
                if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                    entry.arguments.push_str(args);
                }
            }
        }
    }
}

/// Streaming parser that splits `<think>...</think>` blocks from visible text
/// even when tags are split across SSE chunks.
#[derive(Default)]
struct ThinkTagParser {
    in_think: bool,
    pending: String,
}

impl ThinkTagParser {
    fn push(&mut self, chunk: &str) -> Vec<StreamEvent> {
        const OPEN: &str = "<think>";
        const CLOSE: &str = "</think>";

        self.pending.push_str(chunk);
        let mut out = Vec::new();

        loop {
            let tag = if self.in_think { CLOSE } else { OPEN };
            if let Some(pos) = self.pending.find(tag) {
                let prefix = self.pending.drain(..pos).collect::<String>();
                if !prefix.is_empty() {
                    out.push(self.emit(prefix));
                }
                let _ = self.pending.drain(..tag.len());
                self.in_think = !self.in_think;
                continue;
            }

            let keep = trailing_partial_tag_len(&self.pending, tag);
            let flush_len = self.pending.len().saturating_sub(keep);
            if flush_len > 0 {
                // Ensure UTF-8 char boundary.
                let mut safe_len = flush_len;
                while safe_len > 0 && !self.pending.is_char_boundary(safe_len) {
                    safe_len = safe_len.saturating_sub(1);
                }
                if safe_len > 0 {
                    let flushed = self.pending.drain(..safe_len).collect::<String>();
                    out.push(self.emit(flushed));
                }
            }
            break;
        }

        out
    }

    fn finish(&mut self) -> Vec<StreamEvent> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let rest = std::mem::take(&mut self.pending);
        vec![self.emit(rest)]
    }

    fn emit(&self, text: String) -> StreamEvent {
        if self.in_think {
            StreamEvent::Thought(text)
        } else {
            StreamEvent::Text(text)
        }
    }
}

fn trailing_partial_tag_len(buf: &str, tag: &str) -> usize {
    let max = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max).rev() {
        let start = buf.len().saturating_sub(len);
        if buf.is_char_boundary(start)
            && tag.is_char_boundary(len)
            && buf.get(start..) == tag.get(..len)
        {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{PartialToolCall, StreamEvent, ThinkTagParser, process_sse_line};

    #[test]
    fn sse_byte_buffer_preserves_multibyte_utf8_across_chunk_splits() {
        // Multi-byte UTF-8 (em-dash `—` = E2 80 94, arrow `→` = E2 86 92) split mid-character across TCP chunks
        let full_line = "data: {\"choices\":[{\"delta\":{\"content\":\"Plan — step 1 → done\"}}]}\n";
        let bytes = full_line.as_bytes();
        let split_at = full_line.find('—').map(|i| i + 1).unwrap_or(10);

        let mut byte_buf = Vec::new();
        let mut think_parser = ThinkTagParser::default();
        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut tool_acc: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut usage_tokens: Option<usize> = None;
        let mut events = Vec::new();

        if let Some(first) = bytes.get(..split_at) {
            byte_buf.extend_from_slice(first);
        }
        assert!(!byte_buf.contains(&b'\n'));
        if let Some(second) = bytes.get(split_at..) {
            byte_buf.extend_from_slice(second);
        }
        while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = byte_buf.drain(..=pos).collect();
            process_sse_line(
                &raw,
                &mut think_parser,
                &mut visible,
                &mut reasoning,
                &mut tool_acc,
                &mut usage_tokens,
                &mut |ev| {
                    events.push(ev);
                },
            );
        }
        for ev in think_parser.finish() {
            match ev {
                StreamEvent::Text(ref t) => visible.push_str(t),
                StreamEvent::Thought(ref t) => reasoning.push_str(t),
            }
            events.push(ev);
        }

        assert_eq!(visible, "Plan — step 1 → done");
        assert!(reasoning.is_empty());
        assert!(!visible.contains('\u{FFFD}'));
    }

    #[test]
    fn sse_usage_chunk_and_vlm_encoding_work_cleanly() {
        let mut think_parser = ThinkTagParser::default();
        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut tool_acc: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut usage_tokens: Option<usize> = None;
        let line = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":340,\"total_tokens\":1540}}\n";
        process_sse_line(
            line,
            &mut think_parser,
            &mut visible,
            &mut reasoning,
            &mut tool_acc,
            &mut usage_tokens,
            &mut |_| {},
        );
        assert_eq!(usage_tokens, Some(1540));

        let msg = crate::session::ChatMessage::user_with_images(
            "Inspect this mockup",
            vec!["data:image/png;base64,iVBORw0KGgo=".to_string()],
        );
        let vlm_wire = super::encode_omlx_messages(std::slice::from_ref(&msg), true);
        assert_eq!(
            vlm_wire.first().and_then(|v| v.pointer("/content/1/type")).and_then(|v| v.as_str()),
            Some("image_url")
        );
        let llm_wire = super::encode_omlx_messages(&[msg], false);
        assert!(
            llm_wire
                .first()
                .and_then(|v| v.get("content"))
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.contains("omitted because active model is text-only"))
        );
    }

    #[test]
    fn think_tag_parser_handles_split_tags_without_leaking() {
        let mut parser = ThinkTagParser::default();
        let mut thoughts = String::new();
        let mut texts = String::new();
        for chunk in ["<th", "ink>step ", "1</th", "ink>Hello ", "world"] {
            for ev in parser.push(chunk) {
                match ev {
                    StreamEvent::Thought(t) => thoughts.push_str(&t),
                    StreamEvent::Text(t) => texts.push_str(&t),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamEvent::Thought(t) => thoughts.push_str(&t),
                StreamEvent::Text(t) => texts.push_str(&t),
            }
        }
        assert_eq!(thoughts, "step 1");
        assert_eq!(texts, "Hello world");
    }

    #[test]
    fn sse_captures_reasoning_and_encodes_only_active_tool_loop_turns() {
        let mut think_parser = ThinkTagParser::default();
        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut tool_acc: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut usage_tokens: Option<usize> = None;
        let line1 = b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Inspect workspace first. \"}}]}\n";
        let line2 = b"data: {\"choices\":[{\"delta\":{\"content\":\"<think>Check Cargo.toml.</think>Done.\"}}]}\n";
        for raw in [line1.as_slice(), line2.as_slice()] {
            process_sse_line(
                raw,
                &mut think_parser,
                &mut visible,
                &mut reasoning,
                &mut tool_acc,
                &mut usage_tokens,
                &mut |_| {},
            );
        }
        assert_eq!(reasoning, "Inspect workspace first. Check Cargo.toml.");
        assert_eq!(visible, "Done.");

        let history = vec![
            crate::session::ChatMessage::user("First request"),
            crate::session::ChatMessage::assistant_with_reasoning(
                Some("Old reply".to_string()),
                Some("Old turn thought".to_string()),
                None,
            ),
            crate::session::ChatMessage::user("Second request"),
            crate::session::ChatMessage::assistant_with_reasoning(
                None,
                Some("Active tool-loop thought".to_string()),
                None,
            ),
            crate::session::ChatMessage::tool("call_0", "ok"),
        ];
        let encoded = super::encode_omlx_messages(&history, true);
        assert!(
            encoded
                .get(1)
                .and_then(|v| v.get("reasoning_content"))
                .is_none()
        );
        assert_eq!(
            encoded
                .get(3)
                .and_then(|v| v.get("reasoning_content"))
                .and_then(|v| v.as_str()),
            Some("Active tool-loop thought")
        );
    }

    #[test]
    fn chat_payload_sets_preserve_thinking_false_and_xhigh_effort() {
        use crate::session::ThinkingLevel;
        let msgs = super::encode_omlx_messages(&[crate::session::ChatMessage::user("hi")], true);
        let high = super::build_chat_payload("forge-design", &msgs, &[], ThinkingLevel::High);
        assert_eq!(
            high.pointer("/chat_template_kwargs/enable_thinking").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            high.pointer("/chat_template_kwargs/preserve_thinking").and_then(|v| v.as_bool()),
            Some(false)
        );
        assert_eq!(
            high.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("xhigh")
        );

        let med = super::build_chat_payload("forge-design", &msgs, &[], ThinkingLevel::Medium);
        assert_eq!(
            med.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("medium")
        );
        assert_eq!(
            med.pointer("/chat_template_kwargs/preserve_thinking").and_then(|v| v.as_bool()),
            Some(false)
        );

        let off = super::build_chat_payload("forge-design", &msgs, &[], ThinkingLevel::Off);
        assert_eq!(
            off.pointer("/chat_template_kwargs/enable_thinking").and_then(|v| v.as_bool()),
            Some(false)
        );
        assert!(off.get("reasoning_effort").is_none());
        // Sampling parameters must be omitted so oMLX per-model settings govern.
        for p in [&high, &med, &off] {
            assert!(p.get("temperature").is_none());
            assert!(p.get("top_p").is_none());
            assert!(p.get("presence_penalty").is_none());
        }
    }
}
