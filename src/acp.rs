use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::compact::{
    COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS, compact_if_needed, estimate_messages_tokens,
};
use crate::omlx::{ModelInfo, OmlxClient, OmlxError, StreamEvent};
use crate::policy::is_read_only_prompt;
use crate::session::{AgentMode, ChatMessage, PlanEntry, Session, SessionStore, ThinkingLevel};
use crate::tools::{
    ToolOutcome, compact_plan_title, execute_tool, tool_definitions, tool_kind, tool_title,
    workspace_layout_snapshot,
};

const MAX_TOOL_STEPS: usize = 200;
const MAX_CONSECUTIVE_IDENTICAL_FAILURES: usize = 4;
const MAX_CONSECUTIVE_FAILED_TURNS: usize = 6;
const MAX_CONSECUTIVE_IDENTICAL_CALLS: usize = 3;
const INTERNAL_NUDGE_PREFIX: &str = "[forge-acp] ";
const MAX_MODAL_SUMMARY_LINES: usize = 8;
const MAX_MODAL_SUMMARY_CHARS: usize = 560;
const MAX_UI_PREVIEW_LINES: usize = 30;
const MAX_UI_PREVIEW_CHARS: usize = 2_000;
static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);
static SERVER_REQ_SEQ: AtomicU64 = AtomicU64::new(1);
static TURN_SEQ: AtomicU64 = AtomicU64::new(1);

type SessionMap = Arc<Mutex<HashMap<String, Session>>>;
type PendingRequests = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

pub async fn run_stdio(client: OmlxClient) -> std::io::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_io_with_store(
        stdin,
        stdout,
        client,
        SessionStore::new(SessionStore::default_dir()),
    )
    .await
}

pub async fn run_io<R, W>(reader: R, writer: W, client: OmlxClient) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    run_io_with_store(
        reader,
        writer,
        client,
        SessionStore::new(SessionStore::default_dir()),
    )
    .await
}

pub async fn run_io_with_store<R, W>(
    mut reader: R,
    mut writer: W,
    client: OmlxClient,
    store: SessionStore,
) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let writer_handle = tokio::spawn(async move {
        while let Some(frame) = rx.recv().await {
            if let Ok(mut line) = serde_json::to_string(&frame) {
                line.push('\n');
                if writer.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
                if writer.flush().await.is_err() {
                    break;
                }
            }
        }
    });

    let sessions: SessionMap = Arc::new(Mutex::new(HashMap::new()));
    let pending: PendingRequests = Arc::new(Mutex::new(HashMap::new()));
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let frame: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                warn!("ignoring malformed JSON-RPC frame: {e}");
                continue;
            }
        };

        let Some(method) = frame.get("method").and_then(Value::as_str) else {
            // Route Agent->Client JSON-RPC responses (e.g. `session/request_permission`).
            if let Some(resp_id) = frame.get("id").and_then(Value::as_u64)
                && let Ok(mut map) = pending.lock()
                && let Some(waiter) = map.remove(&resp_id)
            {
                let _ = waiter.send(frame);
            }
            continue;
        };
        let id = frame.get("id").cloned();
        let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));
        debug!("ACP IN method={method}");

        match method {
            "initialize" => {
                if let Some(req_id) = id {
                    send_result(&tx, req_id, initialize_result());
                }
            }
            "session/new" => {
                if let Some(req_id) = id {
                    let client = client.clone();
                    let sessions = Arc::clone(&sessions);
                    let store = store.clone();
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        handle_session_new(req_id, params, client, sessions, store, tx).await;
                    });
                }
            }
            "session/load" | "session/resume" => {
                if let Some(req_id) = id {
                    let client = client.clone();
                    let sessions = Arc::clone(&sessions);
                    let store = store.clone();
                    let tx = tx.clone();
                    let replay = method == "session/load";
                    tokio::spawn(async move {
                        handle_session_load(req_id, params, client, sessions, store, tx, replay)
                            .await;
                    });
                }
            }
            "session/list" => {
                if let Some(req_id) = id {
                    handle_session_list(req_id, &params, &store, &tx);
                }
            }
            "session/delete" => {
                handle_session_delete(&params, &sessions, &store);
                if let Some(req_id) = id {
                    send_result(&tx, req_id, json!({}));
                }
            }
            "session/set_config_option" => {
                if let Some(req_id) = id {
                    let client = client.clone();
                    let sessions = Arc::clone(&sessions);
                    let store = store.clone();
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        handle_set_config_option(req_id, params, client, sessions, store, tx).await;
                    });
                }
            }
            "session/set_mode" => {
                if let Some(req_id) = id {
                    let client = client.clone();
                    let sessions = Arc::clone(&sessions);
                    let store = store.clone();
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        handle_set_mode(req_id, params, client, sessions, store, tx).await;
                    });
                }
            }
            "session/prompt" => {
                if let Some(req_id) = id {
                    let client = client.clone();
                    let sessions = Arc::clone(&sessions);
                    let pending = Arc::clone(&pending);
                    let store = store.clone();
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        handle_session_prompt(
                            req_id, params, client, sessions, pending, store, tx,
                        )
                        .await;
                    });
                }
            }
            "session/cancel" => {
                handle_session_cancel(&params, &sessions);
            }
            "session/close" => {
                handle_session_close(&params, &sessions);
                if let Some(req_id) = id {
                    send_result(&tx, req_id, json!({}));
                }
            }
            other => {
                if let Some(req_id) = id {
                    send_error(&tx, req_id, -32601, format!("method not found: {other}"));
                }
            }
        }
    }

    // Cancel any in-flight sessions and pending permission requests on EOF.
    if let Ok(map) = sessions.lock() {
        for sess in map.values() {
            if let Some(ref token) = sess.active_cancel {
                token.cancel();
            }
        }
    }
    if let Ok(mut map) = pending.lock() {
        map.clear();
    }

    drop(tx);
    let _ = writer_handle.await;
    Ok(())
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": 1,
        "agentInfo": {
            "name": "forge-acp",
            "title": "Forge ACP",
            "version": env!("CARGO_PKG_VERSION")
        },
        "agentCapabilities": {
            "loadSession": true,
            "mcpCapabilities": { "http": false, "sse": false },
            "promptCapabilities": {
                "audio": false,
                "embeddedContext": true,
                "image": true
            },
            "sessionCapabilities": {
                "close": {},
                "delete": {},
                "list": {},
                "options": {},
                "resume": {}
            }
        },
        "authMethods": []
    })
}

fn format_model_display_name(id: &str) -> String {
    id.split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let is_size_tag = part.len() <= 4
                && part.bytes().next().is_some_and(|b| b.is_ascii_digit())
                && part.bytes().last().is_some_and(|b| b.eq_ignore_ascii_case(&b'b'));
            if is_size_tag {
                part.to_ascii_uppercase()
            } else {
                let mut chars = part.chars();
                match chars.next() {
                    Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_config_options(
    models: &[ModelInfo],
    current_model: &str,
    thinking: ThinkingLevel,
    mode: AgentMode,
) -> Value {
    let model_opts: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "value": m.id,
                "name": format_model_display_name(&m.id)
            })
        })
        .collect();

    json!([
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": current_model,
            "options": model_opts
        },
        {
            "id": "thinking",
            "name": "Thinking",
            "category": "thought_level",
            "type": "select",
            "currentValue": thinking.as_str(),
            "options": [
                { "value": "off", "name": "Off" },
                { "value": "medium", "name": "Medium" },
                { "value": "high", "name": "High" }
            ]
        },
        {
            "id": "mode",
            "name": "Mode",
            "category": "mode",
            "type": "select",
            "currentValue": mode.as_str(),
            "options": [
                { "value": "code", "name": "Code" },
                { "value": "plan", "name": "Plan" }
            ]
        }
    ])
}

fn build_modes(mode: AgentMode) -> Value {
    json!({
        "currentModeId": mode.as_str(),
        "availableModes": [
            { "id": "code", "name": "Code" },
            { "id": "plan", "name": "Plan" }
        ]
    })
}

async fn handle_session_new(
    req_id: Value,
    params: Value,
    client: OmlxClient,
    sessions: SessionMap,
    store: SessionStore,
    tx: mpsc::UnboundedSender<Value>,
) {
    let cwd = params
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));

    let models = match client.list_models().await {
        Ok(m) => m,
        Err(e) => {
            send_error(&tx, req_id, -32000, e.to_string());
            return;
        }
    };

    let Some(first_model) = models.first() else {
        send_error(&tx, req_id, -32000, "no live oMLX models available");
        return;
    };

    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let session_id = format!("forge_acp_{}_{seq}", std::process::id());
    let session = Session::new(session_id.clone(), cwd, first_model.id.clone());
    let config_options =
        build_config_options(&models, &session.model, session.thinking, session.mode);
    let modes = build_modes(session.mode);

    if let Err(e) = store.save(&session) {
        warn!(session_id = %session_id, "failed to persist new session: {e}");
    }
    if let Ok(mut map) = sessions.lock() {
        map.insert(session_id.clone(), session);
    }

    send_result(
        &tx,
        req_id,
        json!({
            "sessionId": session_id,
            "configOptions": config_options,
            "modes": modes
        }),
    );
}

async fn handle_session_load(
    req_id: Value,
    params: Value,
    client: OmlxClient,
    sessions: SessionMap,
    store: SessionStore,
    tx: mpsc::UnboundedSender<Value>,
    replay: bool,
) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `sessionId`");
        return;
    };

    let models = match client.list_models().await {
        Ok(m) => m,
        Err(e) => {
            send_error(&tx, req_id, -32000, e.to_string());
            return;
        }
    };

    let mut session = match store.load(session_id) {
        Ok(s) => s,
        Err(e) => {
            send_error(
                &tx,
                req_id,
                -32001,
                format!("failed to load session `{session_id}`: {e}"),
            );
            return;
        }
    };

    if !models.iter().any(|m| m.id == session.model)
        && let Some(first) = models.first()
    {
        warn!(
            session_id = %session_id,
            old_model = %session.model,
            new_model = %first.id,
            "saved model unavailable on load; switching to live model"
        );
        session.model = first.id.clone();
    }

    if replay {
        for msg in &session.messages {
            let Some(ref text) = msg.content else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            match msg.role.as_str() {
                "user" => {
                    if text.starts_with(INTERNAL_NUDGE_PREFIX) {
                        continue;
                    }
                    send_session_update(
                        &tx,
                        session_id,
                        json!({
                            "sessionUpdate": "user_message_chunk",
                            "content": { "type": "text", "text": text }
                        }),
                    );
                }
                "assistant" => {
                    send_session_update(
                        &tx,
                        session_id,
                        json!({
                            "sessionUpdate": "agent_message_chunk",
                            "content": { "type": "text", "text": text }
                        }),
                    );
                }
                _ => {}
            }
        }
        if !session.active_plan.is_empty() {
            emit_plan_update(&tx, session_id, &session.active_plan);
        }
    }

    let used_tokens = estimate_messages_tokens(&session.messages);
    send_usage_update(&tx, session_id, used_tokens);

    let config_options =
        build_config_options(&models, &session.model, session.thinking, session.mode);
    let modes = build_modes(session.mode);
    if let Ok(mut map) = sessions.lock() {
        map.insert(session_id.to_string(), session);
    }

    send_result(
        &tx,
        req_id,
        json!({ "configOptions": config_options, "modes": modes }),
    );
}

fn handle_session_list(
    req_id: Value,
    params: &Value,
    store: &SessionStore,
    tx: &mpsc::UnboundedSender<Value>,
) {
    let cwd_filter = params
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let p = PathBuf::from(s);
            std::fs::canonicalize(&p).unwrap_or(p)
        });

    let items: Vec<Value> = store
        .list()
        .into_iter()
        .filter(|s| {
            let Some(ref filter) = cwd_filter else {
                return true;
            };
            let sess_cwd = std::fs::canonicalize(&s.cwd).unwrap_or_else(|_| s.cwd.clone());
            &sess_cwd == filter
        })
        .map(|s| {
            json!({
                "sessionId": s.id,
                "cwd": s.cwd.to_string_lossy(),
                "title": if s.title.is_empty() { "Untitled session".to_string() } else { s.title },
                "updatedAt": format_rfc3339_utc(s.updated_at_secs)
            })
        })
        .collect();
    send_result(tx, req_id, json!({ "sessions": items }));
}

fn handle_session_delete(params: &Value, sessions: &SessionMap, store: &SessionStore) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return;
    };
    handle_session_close(params, sessions);
    if let Err(e) = store.delete(session_id) {
        warn!(session_id = %session_id, "failed to delete session file: {e}");
    }
}

async fn handle_set_config_option(
    req_id: Value,
    params: Value,
    client: OmlxClient,
    sessions: SessionMap,
    store: SessionStore,
    tx: mpsc::UnboundedSender<Value>,
) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `sessionId`");
        return;
    };
    let Some(config_id) = params.get("configId").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `configId`");
        return;
    };
    let Some(value) = params.get("value").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `value`");
        return;
    };

    let live_models = client.list_models().await;
    if config_id == "model"
        && let Err(e) = &live_models
    {
        send_error(&tx, req_id, -32000, e.to_string());
        return;
    }

    let (result, snapshot) = {
        let Ok(mut map) = sessions.lock() else {
            send_error(&tx, req_id, -32000, "session state lock poisoned");
            return;
        };
        let Some(sess) = map.get_mut(session_id) else {
            send_error(
                &tx,
                req_id,
                -32001,
                format!("unknown session `{session_id}`"),
            );
            return;
        };
        let models = match live_models {
            Ok(m) => m,
            Err(_) => vec![ModelInfo {
                id: sess.model.clone(),
                model_type: None,
            }],
        };

        let res = match config_id {
            "model" => {
                if !models.iter().any(|m| m.id == value) {
                    Err(format!("model `{value}` is not live on oMLX"))
                } else {
                    sess.model = value.to_string();
                    sess.touch();
                    Ok((
                        build_config_options(&models, &sess.model, sess.thinking, sess.mode),
                        None,
                    ))
                }
            }
            "thinking" | "thought_level" => match ThinkingLevel::parse(value) {
                Some(level) => {
                    sess.thinking = level;
                    sess.touch();
                    Ok((
                        build_config_options(&models, &sess.model, sess.thinking, sess.mode),
                        None,
                    ))
                }
                None => Err(format!("invalid thinking level `{value}`")),
            },
            "mode" => match AgentMode::parse(value) {
                Some(mode) => {
                    sess.mode = mode;
                    sess.touch();
                    Ok((
                        build_config_options(&models, &sess.model, sess.thinking, sess.mode),
                        Some(mode),
                    ))
                }
                None => Err(format!(
                    "invalid mode `{value}` (expected `code` or `plan`)"
                )),
            },
            other => Err(format!("unknown config option `{other}`")),
        };
        let snap = res.is_ok().then(|| sess.clone());
        (res, snap)
    };

    if let Some(sess) = snapshot
        && let Err(e) = store.save(&sess)
    {
        warn!(session_id = %session_id, "failed to persist config change: {e}");
    }

    match result {
        Ok((config_options, new_mode)) => {
            if let Some(mode) = new_mode {
                send_session_update(
                    &tx,
                    session_id,
                    json!({
                        "sessionUpdate": "current_mode_update",
                        "currentModeId": mode.as_str()
                    }),
                );
            }
            send_result(&tx, req_id, json!({ "configOptions": config_options }));
        }
        Err(msg) => send_error(&tx, req_id, -32602, msg),
    }
}

async fn handle_set_mode(
    req_id: Value,
    params: Value,
    client: OmlxClient,
    sessions: SessionMap,
    store: SessionStore,
    tx: mpsc::UnboundedSender<Value>,
) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `sessionId`");
        return;
    };
    let Some(mode_raw) = params
        .get("modeId")
        .or_else(|| params.get("mode"))
        .and_then(Value::as_str)
    else {
        send_error(&tx, req_id, -32602, "missing `modeId`");
        return;
    };
    let Some(mode) = AgentMode::parse(mode_raw) else {
        send_error(
            &tx,
            req_id,
            -32602,
            format!("invalid mode `{mode_raw}` (expected `code` or `plan`)"),
        );
        return;
    };

    let live_models = client.list_models().await;

    let (config_options, snapshot) = {
        let Ok(mut map) = sessions.lock() else {
            send_error(&tx, req_id, -32000, "session state lock poisoned");
            return;
        };
        let Some(sess) = map.get_mut(session_id) else {
            send_error(
                &tx,
                req_id,
                -32001,
                format!("unknown session `{session_id}`"),
            );
            return;
        };
        let models = match live_models {
            Ok(m) => m,
            Err(_) => vec![ModelInfo {
                id: sess.model.clone(),
                model_type: None,
            }],
        };
        sess.mode = mode;
        sess.touch();
        (
            build_config_options(&models, &sess.model, sess.thinking, sess.mode),
            sess.clone(),
        )
    };

    if let Err(e) = store.save(&snapshot) {
        warn!(session_id = %session_id, "failed to persist mode change: {e}");
    }

    send_session_update(
        &tx,
        session_id,
        json!({
            "sessionUpdate": "current_mode_update",
            "currentModeId": mode.as_str()
        }),
    );
    send_result(
        &tx,
        req_id,
        json!({
            "configOptions": config_options,
            "modes": build_modes(mode)
        }),
    );
}

fn handle_session_cancel(params: &Value, sessions: &SessionMap) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return;
    };
    if let Ok(map) = sessions.lock()
        && let Some(sess) = map.get(session_id)
        && let Some(ref token) = sess.active_cancel
    {
        token.cancel();
    }
}

fn handle_session_close(params: &Value, sessions: &SessionMap) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return;
    };
    if let Ok(mut map) = sessions.lock()
        && let Some(sess) = map.remove(session_id)
        && let Some(token) = sess.active_cancel
    {
        token.cancel();
    }
}

async fn handle_session_prompt(
    req_id: Value,
    params: Value,
    client: OmlxClient,
    sessions: SessionMap,
    pending: PendingRequests,
    store: SessionStore,
    tx: mpsc::UnboundedSender<Value>,
) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        send_error(&tx, req_id, -32602, "missing `sessionId`");
        return;
    };
    let (prompt_text, prompt_images) = extract_prompt_parts(&params);
    if prompt_text.trim().is_empty() && prompt_images.is_empty() {
        send_error(&tx, req_id, -32602, "empty prompt");
        return;
    }

    let cancel = CancellationToken::new();
    let turn_id = TURN_SEQ.fetch_add(1, Ordering::Relaxed);
    let (cwd, model, mut mode, thinking, mut messages, mut active_plan) = {
        let Ok(mut map) = sessions.lock() else {
            send_error(&tx, req_id, -32000, "session state lock poisoned");
            return;
        };
        let Some(sess) = map.get_mut(session_id) else {
            send_error(
                &tx,
                req_id,
                -32001,
                format!("unknown session `{session_id}`"),
            );
            return;
        };
        if let Some(prev) = sess.active_cancel.replace(cancel.clone()) {
            prev.cancel();
        }
        sess.active_turn_id = turn_id;
        sess.set_title_if_empty(if prompt_text.trim().is_empty() {
            "Image prompt"
        } else {
            &prompt_text
        });
        let user_msg = if prompt_images.is_empty() {
            ChatMessage::user(prompt_text.clone())
        } else {
            ChatMessage::user_with_images(prompt_text.clone(), prompt_images)
        };
        sess.messages.push(user_msg);
        (
            sess.cwd.clone(),
            sess.model.clone(),
            sess.mode,
            sess.thinking,
            sess.messages.clone(),
            sess.active_plan.clone(),
        )
    };

    let mut read_only = is_read_only_prompt(&prompt_text);
    let tools = tool_definitions();
    let mut stop_reason = "end_turn";
    let mut compactions_this_turn = 0_u32;
    let mut completed_normally = false;
    let mut plan_approved_needs_edits = false;
    let mut post_approval_nudges: usize = 0;
    let mut blocked_nudges: usize = 0;
    let mut wrote_frontend_app = false;
    let mut called_verify_browser = false;
    let mut web_verify_nudges: usize = 0;
    let mut last_reported_usage: Option<usize> = None;
    let mut last_failed_call: Option<(String, String)> = None;
    let mut consecutive_identical_failures: usize = 0;
    let mut consecutive_failed_turns: usize = 0;
    let mut last_tool_turn_sig: Option<Vec<(String, Value, String)>> = None;
    let mut consecutive_identical_tool_turns: usize = 0;
    let mut recent_tool_turn_sigs: Vec<Vec<(String, Value, String)>> = Vec::new();
    let mut consecutive_empty_find_files: usize = 0;
    let mut consecutive_update_plan_only_turns: usize = 0;

    for _step in 0..MAX_TOOL_STEPS {
        if cancel.is_cancelled() {
            stop_reason = "cancelled";
            break;
        }

        let report = compact_if_needed(&mut messages, COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS);
        if report.compacted {
            compactions_this_turn = compactions_this_turn.saturating_add(1);
            info!(
                session_id = %session_id,
                tokens_before = report.tokens_before,
                tokens_after = report.tokens_after,
                messages_compacted = report.messages_compacted,
                "quiet auto-compaction applied"
            );
            send_usage_update(&tx, session_id, report.tokens_after);
        }

        let outbound = outbound_messages_for_mode(&messages, mode);
        let active_tools = outbound_tools_for_mode(&tools, mode);
        let tx_stream = tx.clone();
        let sid_stream = session_id.to_string();
        let turn_res = client
            .stream_chat(
                &model,
                thinking,
                &outbound,
                &active_tools,
                cancel.clone(),
                move |ev| match ev {
                    StreamEvent::Thought(text) => {
                        send_session_update(
                            &tx_stream,
                            &sid_stream,
                            json!({
                                "sessionUpdate": "agent_thought_chunk",
                                "content": { "type": "text", "text": text }
                            }),
                        );
                    }
                    StreamEvent::Text(text) => {
                        send_session_update(
                            &tx_stream,
                            &sid_stream,
                            json!({
                                "sessionUpdate": "agent_message_chunk",
                                "content": { "type": "text", "text": text }
                            }),
                        );
                    }
                },
            )
            .await;

        let turn = match turn_res {
            Ok(t) => t,
            Err(OmlxError::Cancelled) => {
                stop_reason = "cancelled";
                break;
            }
            Err(e) => {
                finish_turn(
                    &sessions,
                    &store,
                    session_id,
                    turn_id,
                    messages,
                    active_plan,
                    compactions_this_turn,
                );
                send_error(&tx, req_id, -32000, e.to_string());
                return;
            }
        };

        if let Some(used) = turn.usage_tokens {
            last_reported_usage = Some(used);
            send_usage_update(&tx, session_id, used);
        }

        let assistant_content = if turn.text.is_empty()
            || (!turn.tool_calls.is_empty() && turn.text.trim().is_empty())
        {
            None
        } else {
            Some(turn.text.clone())
        };
        let assistant_reasoning = turn
            .reasoning_content
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let assistant_calls = if turn.tool_calls.is_empty() {
            None
        } else {
            Some(turn.tool_calls.clone())
        };
        messages.push(ChatMessage::assistant_with_reasoning(
            assistant_content,
            assistant_reasoning,
            assistant_calls,
        ));

        if turn.tool_calls.is_empty() {
            if plan_approved_needs_edits && post_approval_nudges < 2 {
                post_approval_nudges = post_approval_nudges.saturating_add(1);
                messages.push(ChatMessage::user(format!(
                    "{INTERNAL_NUDGE_PREFIX}Do not stop after narrating the next action. Emit an `edit_file` or `write_file` tool call right now to implement Step 1 of the approved plan."
                )));
                continue;
            }
            if blocked_nudges == 0 && looks_like_premature_blocked(&turn.text) {
                let snapshot = workspace_layout_snapshot(&cwd);
                if !snapshot.is_empty() {
                    blocked_nudges = 1;
                    messages.push(ChatMessage::user(format!(
                        "{INTERNAL_NUDGE_PREFIX}Workspace is NOT empty and source files exist on disk:\n{snapshot}\nDo not stop with BLOCKED — call `find_files` or `read_file` on the actual paths above to proceed."
                    )));
                    continue;
                }
            }
            if mode == AgentMode::Code
                && wrote_frontend_app
                && !called_verify_browser
                && web_verify_nudges == 0
                && prompt_text.len() >= 250
                && cwd.join("package.json").is_file()
                && cwd.join("index.html").is_file()
            {
                web_verify_nudges = 1;
                messages.push(ChatMessage::user(format!(
                    "{INTERNAL_NUDGE_PREFIX}Before finishing this web application, ensure `pnpm build` passes, launch the dev server detached (`nohup pnpm dev --port 4173 >/tmp/dev.log 2>&1 &`), verify HTTP 200 (`curl -sf http://127.0.0.1:4173 >/dev/null`), and call `verify_browser` to visually inspect the rendered app against every requested section (fix any missing features, primitive stubs, or layout/console errors before stopping)."
                )));
                continue;
            }
            completed_normally = true;
            break;
        }

        let mut cancelled_in_tool = false;
        let mut doom_loop_tool: Option<String> = None;
        let mut turn_had_success = false;
        let mut turn_sigs: Vec<(String, Value, String)> = Vec::with_capacity(turn.tool_calls.len());
        let mut turn_tool_names: Vec<String> = Vec::with_capacity(turn.tool_calls.len());
        for tc in turn.tool_calls {
            let parsed_args: Value =
                serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));

            let outcome = if tc.function.name == "propose_plan" {
                if mode == AgentMode::Code {
                    ToolOutcome {
                        ok: false,
                        title: tool_title("propose_plan", &parsed_args),
                        kind: "switch_mode",
                        output: "propose_plan is disabled in Code mode; you are already in Code mode — implement directly now using write_file, edit_file, or run_command.".to_string(),
                        locations: Vec::new(),
                        diff: None,
                        cancelled: false,
                    }
                } else {
                    let out = handle_propose_plan(
                        &tx,
                        &pending,
                        &sessions,
                        &store,
                        session_id,
                        &tc.id,
                        &parsed_args,
                        &mut mode,
                        &mut read_only,
                        &mut active_plan,
                        cancel.clone(),
                    )
                    .await;
                    plan_approved_needs_edits = out.ok && mode == AgentMode::Code;
                    out
                }
            } else if tc.function.name == "update_plan" {
                handle_update_plan(&tx, session_id, &tc.id, &parsed_args, &mut active_plan)
            } else {
                let title = tool_title(&tc.function.name, &parsed_args);
                let kind = tool_kind(&tc.function.name);

                send_session_update(
                    &tx,
                    session_id,
                    json!({
                        "sessionUpdate": "tool_call",
                        "toolCallId": tc.id,
                        "name": tc.function.name,
                        "kind": kind,
                        "status": "in_progress",
                        "title": title,
                        "rawInput": compact_raw_input(&tc.function.name, &parsed_args)
                    }),
                );

                let out = execute_tool(
                    &cwd,
                    &tc.function.name,
                    &parsed_args,
                    mode,
                    read_only,
                    cancel.clone(),
                )
                .await;

                emit_tool_update(&tx, session_id, &tc.id, &out);
                out
            };

            if outcome.cancelled {
                cancelled_in_tool = true;
                break;
            }
            if outcome.ok {
                turn_had_success = true;
                if matches!(tc.function.name.as_str(), "edit_file" | "write_file") {
                    plan_approved_needs_edits = false;
                    if let Some(p) = parsed_args.get("path").and_then(Value::as_str) {
                        let pl = p.to_ascii_lowercase();
                        if pl.ends_with(".html")
                            || pl.ends_with(".svelte")
                            || pl.ends_with(".css")
                            || pl.ends_with(".ts")
                        {
                            wrote_frontend_app = true;
                        }
                    }
                } else if tc.function.name == "verify_browser" {
                    called_verify_browser = true;
                }
                last_failed_call = None;
                consecutive_identical_failures = 0;
            } else {
                let sig = (tc.function.name.clone(), tc.function.arguments.clone());
                if last_failed_call.as_ref() == Some(&sig) {
                    consecutive_identical_failures =
                        consecutive_identical_failures.saturating_add(1);
                } else {
                    last_failed_call = Some(sig);
                    consecutive_identical_failures = 1;
                }
                if consecutive_identical_failures >= MAX_CONSECUTIVE_IDENTICAL_FAILURES {
                    doom_loop_tool = Some(tc.function.name.clone());
                }
            }
            turn_sigs.push((
                tc.function.name.clone(),
                parsed_args,
                outcome.output.clone(),
            ));
            turn_tool_names.push(tc.function.name.clone());
            messages.push(ChatMessage::tool(tc.id, outcome.output));
            if doom_loop_tool.is_some() {
                break;
            }
        }

        if cancelled_in_tool {
            stop_reason = "cancelled";
            break;
        }
        if let Some(loop_name) = doom_loop_tool {
            let notice = format!(
                "\n\nPaused: `{loop_name}` failed {MAX_CONSECUTIVE_IDENTICAL_FAILURES} identical times in a row. Review the error above or tell me how to proceed."
            );
            send_session_update(
                &tx,
                session_id,
                json!({
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": notice }
                }),
            );
            messages.push(ChatMessage::assistant(Some(notice), None));
            completed_normally = true;
            break;
        }

        // Detect repeated tool loops even when `outcome.ok == true`:
        // 1. Identical consecutive turns (e.g. `find_files` x45 in 53838_1 or `update_plan` x36 in 53838_2)
        // 2. Repeated `find_files` returning `(no matching files)` across varying args
        // 3. Repeated `update_plan`-only turns with no intervening work
        // 4. Alternating 2-step or 3-step no-op cycles (A -> B -> A -> B -> A -> B)
        if !turn_sigs.is_empty() {
            if turn_had_success {
                consecutive_failed_turns = 0;
            } else {
                consecutive_failed_turns = consecutive_failed_turns.saturating_add(1);
            }

            let is_identical_repeat = last_tool_turn_sig.as_ref() == Some(&turn_sigs);
            if is_identical_repeat {
                consecutive_identical_tool_turns =
                    consecutive_identical_tool_turns.saturating_add(1);
            } else {
                last_tool_turn_sig = Some(turn_sigs.clone());
                consecutive_identical_tool_turns = 1;
            }

            let all_empty_find = turn_sigs
                .iter()
                .all(|(name, _, out)| name == "find_files" && out.trim() == "(no matching files)");
            if all_empty_find {
                consecutive_empty_find_files = consecutive_empty_find_files.saturating_add(1);
            } else {
                consecutive_empty_find_files = 0;
            }

            let all_update_plan = turn_sigs.iter().all(|(name, _, _)| name == "update_plan");
            if all_update_plan {
                consecutive_update_plan_only_turns =
                    consecutive_update_plan_only_turns.saturating_add(1);
            } else {
                consecutive_update_plan_only_turns = 0;
            }

            recent_tool_turn_sigs.push(turn_sigs);
            if recent_tool_turn_sigs.len() > 18 {
                let excess = recent_tool_turn_sigs.len() - 18;
                recent_tool_turn_sigs.drain(..excess);
            }
            let cyclic_period = detect_repeating_turn_cycle(&recent_tool_turn_sigs);

            let repeated_desc = turn_tool_names.join(", ");
            let pause_reason = if consecutive_failed_turns >= MAX_CONSECUTIVE_FAILED_TURNS {
                Some(format!(
                    "{MAX_CONSECUTIVE_FAILED_TURNS} consecutive tool turns failed without any successful step (last: `{repeated_desc}`)"
                ))
            } else if consecutive_identical_tool_turns >= MAX_CONSECUTIVE_IDENTICAL_CALLS
            {
                Some(format!(
                    "repeated identical tool call(s) `{repeated_desc}` {MAX_CONSECUTIVE_IDENTICAL_CALLS} times in a row with unchanged output"
                ))
            } else if consecutive_empty_find_files >= MAX_CONSECUTIVE_IDENTICAL_CALLS {
                Some(format!(
                    "repeated `find_files` on an empty workspace {MAX_CONSECUTIVE_IDENTICAL_CALLS} times in a row with `(no matching files)`"
                ))
            } else if consecutive_update_plan_only_turns >= MAX_CONSECUTIVE_IDENTICAL_CALLS {
                Some(format!(
                    "repeated `update_plan` {MAX_CONSECUTIVE_IDENTICAL_CALLS} consecutive turns without intervening edits or commands"
                ))
            } else {
                cyclic_period.map(|p| {
                    format!(
                        "detected a repeating {p}-step tool cycle (`{repeated_desc}`) with unchanged output"
                    )
                })
            };

            if let Some(reason) = pause_reason {
                let notice = format!(
                    "\n\nPaused: {reason}. Tell me how you would like to proceed."
                );
                send_session_update(
                    &tx,
                    session_id,
                    json!({
                        "sessionUpdate": "agent_message_chunk",
                        "content": { "type": "text", "text": notice }
                    }),
                );
                messages.push(ChatMessage::assistant(Some(notice), None));
                completed_normally = true;
                break;
            } else if (consecutive_identical_tool_turns == 2
                || consecutive_empty_find_files == 2
                || consecutive_update_plan_only_turns == 2)
                && let Some(last_msg) = messages.last_mut()
                && last_msg.role == "tool"
                && let Some(ref mut content) = last_msg.content
            {
                let mode_hint = if mode == AgentMode::Plan {
                    " In Plan mode on an empty workspace, call `propose_plan` now."
                } else if all_update_plan {
                    " Do NOT call `update_plan` again — execute the next edit/command, or summarize and stop if done."
                } else {
                    ""
                };
                content.push_str(&format!(
                    "\n\n{INTERNAL_NUDGE_PREFIX}This exact tool call already returned the identical output above. Do NOT repeat it — move to the next step or provide your response.{mode_hint}"
                ));
            }
        }
    }

    if !completed_normally && stop_reason != "cancelled" {
        let notice = format!(
            "\n\nPaused after {MAX_TOOL_STEPS} tool steps in this turn. Type `continue` to resume from where I left off."
        );
        send_session_update(
            &tx,
            session_id,
            json!({
                "sessionUpdate": "agent_message_chunk",
                "content": { "type": "text", "text": notice }
            }),
        );
        messages.push(ChatMessage::assistant(Some(notice), None));
    }

    let post_report = compact_if_needed(&mut messages, COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS);
    if post_report.compacted {
        compactions_this_turn = compactions_this_turn.saturating_add(1);
        send_usage_update(&tx, session_id, post_report.tokens_after);
    } else {
        let final_used = last_reported_usage.unwrap_or_else(|| estimate_messages_tokens(&messages));
        send_usage_update(&tx, session_id, final_used);
    }

    finish_turn(
        &sessions,
        &store,
        session_id,
        turn_id,
        messages,
        active_plan,
        compactions_this_turn,
    );
    send_result(&tx, req_id, json!({ "stopReason": stop_reason }));
}

fn outbound_tools_for_mode(tools: &[Value], mode: AgentMode) -> Vec<Value> {
    if mode != AgentMode::Code {
        return tools.to_vec();
    }
    tools
        .iter()
        .filter(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                != Some("propose_plan")
        })
        .cloned()
        .collect()
}

const PLAN_MODE_DIRECTIVE: &str = "MODE: PLAN (STRICT READ-ONLY).\n\
 - You may inspect files using read_file, find_files, grep_files, and read-only commands.\n\
 - edit_file, write_file, and mutating commands are mechanically locked.\n\
 - If `find_files` returns `(no matching files)` (empty greenfield workspace), do NOT repeat `find_files` — immediately call `propose_plan` with your greenfield steps.\n\
 - Once you have inspected the relevant files, call `propose_plan` with a crisp title (3-7 words), concise summary (3-6 short bullets), and ordered steps so the user receives a live checklist and compact approval card.";

fn outbound_messages_for_mode(messages: &[ChatMessage], mode: AgentMode) -> Vec<ChatMessage> {
    if mode != AgentMode::Plan {
        return messages.to_vec();
    }
    let mut out = messages.to_vec();
    if let Some(first) = out.first_mut()
        && first.role == "system"
    {
        let existing = first.content.as_deref().unwrap_or("").trim();
        let merged = if existing.is_empty() {
            PLAN_MODE_DIRECTIVE.to_string()
        } else {
            format!("{existing}\n\n{PLAN_MODE_DIRECTIVE}")
        };
        first.content = Some(merged);
    } else {
        out.insert(0, ChatMessage::system(PLAN_MODE_DIRECTIVE));
    }
    out
}

fn finish_turn(
    sessions: &SessionMap,
    store: &SessionStore,
    session_id: &str,
    turn_id: u64,
    messages: Vec<ChatMessage>,
    active_plan: Vec<PlanEntry>,
    compactions: u32,
) {
    let snapshot = if let Ok(mut map) = sessions.lock()
        && let Some(sess) = map.get_mut(session_id)
        && sess.active_turn_id == turn_id
    {
        sess.messages = messages;
        sess.active_plan = active_plan;
        sess.active_cancel = None;
        sess.compaction_count = sess.compaction_count.saturating_add(compactions);
        sess.touch();
        Some(sess.clone())
    } else {
        None
    };

    if let Some(sess) = snapshot
        && let Err(e) = store.save(&sess)
    {
        warn!(session_id = %session_id, "failed to persist session: {e}");
    }
}

fn send_usage_update(tx: &mpsc::UnboundedSender<Value>, session_id: &str, used_tokens: usize) {
    send_session_update(
        tx,
        session_id,
        json!({
            "sessionUpdate": "usage_update",
            "size": COMPACT_THRESHOLD_TOKENS,
            "used": used_tokens
        }),
    );
}

fn emit_tool_update(
    tx: &mpsc::UnboundedSender<Value>,
    session_id: &str,
    tool_call_id: &str,
    outcome: &ToolOutcome,
) {
    let locations: Vec<Value> = outcome
        .locations
        .iter()
        .map(|loc| match loc.line {
            Some(line) => json!({ "path": loc.path.to_string_lossy(), "line": line }),
            None => json!({ "path": loc.path.to_string_lossy() }),
        })
        .collect();

    let mut content = Vec::new();
    if let Some(ref diff) = outcome.diff {
        content.push(json!({
            "type": "diff",
            "path": diff.path,
            "oldText": diff.old_text,
            "newText": diff.new_text
        }));
    }
    let preview = compact_tool_preview(outcome);
    content.push(json!({
        "type": "content",
        "content": { "type": "text", "text": preview }
    }));

    let status = if outcome.ok { "completed" } else { "failed" };
    send_session_update(
        tx,
        session_id,
        json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "status": status,
            "title": outcome.title,
            "locations": locations,
            "content": content
        }),
    );
}

fn compact_raw_input(name: &str, args: &Value) -> Value {
    match name {
        "write_file" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            let bytes = args
                .get("content")
                .and_then(Value::as_str)
                .map(str::len)
                .unwrap_or(0);
            json!({ "path": path, "bytes": bytes })
        }
        "edit_file" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            json!({ "path": path })
        }
        "propose_plan" => {
            let title = compact_plan_title(args);
            let steps = extract_json_array_field(args, "steps")
                .or_else(|| extract_json_array_field(args, "entries"))
                .map(|arr| arr.len())
                .unwrap_or(0);
            json!({ "title": title, "steps": steps })
        }
        _ => match args.as_object() {
            Some(map) => {
                let mut compact = serde_json::Map::new();
                for (k, v) in map {
                    if let Some(s) = v.as_str()
                        && s.chars().count() > 240
                    {
                        let mut cut: String = s.chars().take(240).collect();
                        cut.push('…');
                        compact.insert(k.clone(), Value::String(cut));
                    } else {
                        compact.insert(k.clone(), v.clone());
                    }
                }
                Value::Object(compact)
            }
            None => args.clone(),
        },
    }
}

fn compact_tool_preview(outcome: &ToolOutcome) -> String {
    if let Some(ref diff) = outcome.diff {
        let mut added = 0_usize;
        let mut removed = 0_usize;
        for line in diff.unified.lines() {
            if line.starts_with('+') && !line.starts_with("+++") {
                added = added.saturating_add(1);
            } else if line.starts_with('-') && !line.starts_with("---") {
                removed = removed.saturating_add(1);
            }
        }
        return format!("{} (+{added} / -{removed} lines)", outcome.title);
    }

    let lines: Vec<&str> = outcome.output.lines().collect();
    let total_lines = lines.len();
    let mut out = String::new();
    let mut shown_lines = 0_usize;
    for line in &lines {
        if shown_lines >= MAX_UI_PREVIEW_LINES {
            break;
        }
        let next_len = out.len().saturating_add(line.len()).saturating_add(1);
        if next_len > MAX_UI_PREVIEW_CHARS && !out.is_empty() {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        if line.chars().count() > 240 {
            let cut: String = line.chars().take(240).collect();
            out.push_str(&cut);
            out.push('…');
        } else {
            out.push_str(line);
        }
        shown_lines = shown_lines.saturating_add(1);
    }
    if shown_lines < total_lines {
        let hidden = total_lines.saturating_sub(shown_lines);
        out.push_str(&format!("\n… (+{hidden} more lines)"));
    } else if out.is_empty() && !outcome.output.is_empty() {
        let mut cut: String = outcome.output.chars().take(MAX_UI_PREVIEW_CHARS).collect();
        if outcome.output.chars().count() > MAX_UI_PREVIEW_CHARS {
            cut.push('…');
        }
        out = cut;
    }
    out
}

fn looks_like_premature_blocked(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let upper = trimmed.to_ascii_uppercase();
    upper.starts_with("BLOCKED")
        || upper.contains("STATUS: BLOCKED")
        || upper.contains("WORKSPACE IS EMPTY")
        || upper.contains("NO SOURCE FILES FOUND")
}

fn extract_prompt_parts(params: &Value) -> (String, Vec<String>) {
    let mut parts = Vec::new();
    let mut images = Vec::new();
    if let Some(items) = params.get("prompt").and_then(Value::as_array) {
        for item in items {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if item_type == "image"
                && let Some(data) = item.get("data").and_then(Value::as_str)
                && !data.is_empty()
            {
                let mime = item
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .filter(|m| !m.is_empty())
                    .unwrap_or("image/png");
                images.push(format!("data:{mime};base64,{data}"));
                continue;
            }
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                parts.push(text.to_string());
            } else if let Some(res) = item.get("resource")
                && let Some(res_text) = res.get("text").and_then(Value::as_str)
            {
                if let Some(uri) = res.get("uri").and_then(Value::as_str).filter(|u| !u.is_empty()) {
                    parts.push(format!("[File: {uri}]\n{res_text}"));
                } else {
                    parts.push(res_text.to_string());
                }
            }
        }
    }
    (parts.join("\n"), images)
}

fn send_session_update(tx: &mpsc::UnboundedSender<Value>, session_id: &str, update: Value) {
    let _ = tx.send(json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": update
        }
    }));
}

fn send_result(tx: &mpsc::UnboundedSender<Value>, id: Value, result: Value) {
    let _ = tx.send(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }));
}

fn send_error(tx: &mpsc::UnboundedSender<Value>, id: Value, code: i64, message: impl Into<String>) {
    let _ = tx.send(json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    }));
}

fn detect_repeating_turn_cycle<T: PartialEq>(history: &[T]) -> Option<usize> {
    let n = history.len();
    for period in 2_usize..=5 {
        let needed = period.saturating_mul(3);
        let Some(start) = n.checked_sub(needed) else {
            continue;
        };
        let Some(tail) = history.get(start..) else {
            continue;
        };
        let (Some(a), Some(b), Some(c)) = (
            tail.get(..period),
            tail.get(period..period * 2),
            tail.get(period * 2..needed),
        ) else {
            continue;
        };
        if a == b && a == c {
            return Some(period);
        }
    }
    None
}

fn extract_json_array_field(args: &Value, key: &str) -> Option<Vec<Value>> {
    let val = args.get(key)?;
    if let Some(arr) = val.as_array() {
        return Some(arr.clone());
    }
    if let Some(raw) = val.as_str() {
        let trimmed = raw.trim();
        if trimmed.starts_with('[')
            && let Ok(parsed) = serde_json::from_str::<Vec<Value>>(trimmed)
        {
            return Some(parsed);
        }
    }
    None
}

fn parse_plan_entries(arr: &[Value]) -> Vec<PlanEntry> {
    arr.iter()
        .filter_map(|item| {
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())?
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if content.is_empty() {
                return None;
            }
            let priority = match item.get("priority").and_then(Value::as_str) {
                Some("high") => "high",
                Some("low") => "low",
                _ => "medium",
            };
            let status = match item.get("status").and_then(Value::as_str) {
                Some("in_progress") => "in_progress",
                Some("completed") => "completed",
                _ => "pending",
            };
            Some(PlanEntry {
                content,
                priority: priority.to_string(),
                status: status.to_string(),
            })
        })
        .collect()
}

fn emit_plan_update(tx: &mpsc::UnboundedSender<Value>, session_id: &str, entries: &[PlanEntry]) {
    if entries.is_empty() {
        return;
    }
    let json_entries: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "content": e.content,
                "priority": e.priority,
                "status": e.status
            })
        })
        .collect();
    send_session_update(
        tx,
        session_id,
        json!({
            "sessionUpdate": "plan",
            "entries": json_entries
        }),
    );
}

fn truncate_word_boundary(text: &str, max_chars: usize) -> (String, bool) {
    if text.chars().count() <= max_chars {
        return (text.to_string(), false);
    }
    let cut: String = text.chars().take(max_chars).collect();
    let trimmed = if let Some(last_ws) = cut.rfind(char::is_whitespace)
        && last_ws >= cut.len() / 2
    {
        cut.get(..last_ws).unwrap_or(&cut).trim_end()
    } else {
        cut.trim_end()
    };
    (format!("{trimmed}…"), true)
}

fn compact_plan_summary(raw: &str, step_count: usize) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut total_chars = 0_usize;
    let mut omitted_content = false;

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            omitted_content = true;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }
        if lines.len() >= MAX_MODAL_SUMMARY_LINES {
            omitted_content = true;
            break;
        }
        let (line, _) = truncate_word_boundary(trimmed, 120);
        let next_chars = total_chars.saturating_add(line.chars().count()).saturating_add(1);
        if next_chars > MAX_MODAL_SUMMARY_CHARS && !lines.is_empty() {
            omitted_content = true;
            break;
        }
        total_chars = next_chars;
        lines.push(line);
    }

    if lines.is_empty() {
        return if step_count > 0 {
            format!("Ready to execute {step_count} planned step(s). Full checklist shown above.")
        } else {
            "Implementation plan ready for review.".to_string()
        };
    }

    let mut out = lines.join("\n");
    if omitted_content {
        out.push_str("\n… (full checklist shown above)");
    }
    out
}

fn handle_update_plan(
    tx: &mpsc::UnboundedSender<Value>,
    session_id: &str,
    tool_call_id: &str,
    args: &Value,
    active_plan: &mut Vec<PlanEntry>,
) -> ToolOutcome {
    let title = tool_title("update_plan", args);
    send_session_update(
        tx,
        session_id,
        json!({
            "sessionUpdate": "tool_call",
            "toolCallId": tool_call_id,
            "name": "update_plan",
            "kind": "think",
            "status": "in_progress",
            "title": title,
            "rawInput": compact_raw_input("update_plan", args)
        }),
    );

    let outcome = if let Some(arr) = extract_json_array_field(args, "entries") {
        let parsed = parse_plan_entries(&arr);
        if parsed.is_empty() {
            ToolOutcome {
                ok: false,
                title,
                kind: "think",
                output: "`entries` must contain at least one non-empty step".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        } else {
            *active_plan = parsed;
            emit_plan_update(tx, session_id, active_plan);
            let done = active_plan.iter().filter(|e| e.status == "completed").count();
            ToolOutcome {
                ok: true,
                title,
                kind: "think",
                output: format!("Updated plan checklist ({done}/{} completed).", active_plan.len()),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        }
    } else if let Some(step_index) = args
        .get("step_index")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
    {
        let status = match args.get("status").and_then(Value::as_str) {
            Some("pending") => Some("pending"),
            Some("in_progress") => Some("in_progress"),
            Some("completed") => Some("completed"),
            _ => None,
        };
        let Some(new_status) = status else {
            let out = ToolOutcome {
                ok: false,
                title,
                kind: "think",
                output: "missing or invalid `status` (expected `pending`, `in_progress`, or `completed`)".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            };
            emit_tool_update(tx, session_id, tool_call_id, &out);
            return out;
        };
        let zero_idx = step_index.saturating_sub(1);
        if step_index == 0 || zero_idx >= active_plan.len() {
            ToolOutcome {
                ok: false,
                title,
                kind: "think",
                output: format!(
                    "invalid `step_index` {step_index} (active plan has {} step(s))",
                    active_plan.len()
                ),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        } else {
            if let Some(entry) = active_plan.get_mut(zero_idx) {
                entry.status = new_status.to_string();
            }
            emit_plan_update(tx, session_id, active_plan);
            let done = active_plan.iter().filter(|e| e.status == "completed").count();
            ToolOutcome {
                ok: true,
                title,
                kind: "think",
                output: format!(
                    "Step {step_index} marked `{new_status}` ({done}/{} completed).",
                    active_plan.len()
                ),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        }
    } else {
        ToolOutcome {
            ok: false,
            title,
            kind: "think",
            output: "provide either `entries` or `step_index` + `status`".to_string(),
            locations: Vec::new(),
            diff: None,
            cancelled: false,
        }
    };

    emit_tool_update(tx, session_id, tool_call_id, &outcome);
    outcome
}

#[allow(clippy::too_many_arguments)]
async fn handle_propose_plan(
    tx: &mpsc::UnboundedSender<Value>,
    pending: &PendingRequests,
    sessions: &SessionMap,
    store: &SessionStore,
    session_id: &str,
    tool_call_id: &str,
    args: &Value,
    mode: &mut AgentMode,
    read_only: &mut bool,
    active_plan: &mut Vec<PlanEntry>,
    cancel: CancellationToken,
) -> ToolOutcome {
    let title = compact_plan_title(args);
    let raw_summary = args
        .get("summary")
        .and_then(Value::as_str)
        .unwrap_or("Implementation plan ready for review.");

    let entries = extract_json_array_field(args, "steps")
        .or_else(|| extract_json_array_field(args, "entries"))
        .map(|arr| parse_plan_entries(&arr))
        .unwrap_or_default();

    let summary = compact_plan_summary(raw_summary, entries.len());

    if !entries.is_empty() {
        *active_plan = entries;
        emit_plan_update(tx, session_id, active_plan);
    }

    let plan_content = vec![json!({
        "type": "content",
        "content": { "type": "text", "text": summary }
    })];

    send_session_update(
        tx,
        session_id,
        json!({
            "sessionUpdate": "tool_call",
            "toolCallId": tool_call_id,
            "name": "propose_plan",
            "kind": "switch_mode",
            "status": "pending",
            "title": title,
            "rawInput": compact_raw_input("propose_plan", args),
            "content": plan_content
        }),
    );

    let req_params = json!({
        "sessionId": session_id,
        "toolCall": {
            "toolCallId": tool_call_id,
            "title": title,
            "kind": "switch_mode",
            "status": "pending",
            "content": plan_content
        },
        "options": [
            {
                "optionId": "implement",
                "name": "Implement plan",
                "kind": "allow_once"
            },
            {
                "optionId": "revise",
                "name": "Revise plan",
                "kind": "reject_once"
            }
        ]
    });

    let decision = request_client_permission(tx, pending, req_params, cancel).await;

    let outcome = match decision {
        PermissionDecision::Selected(opt_id) if opt_id == "implement" => {
            *mode = AgentMode::Code;
            *read_only = false;
            persist_mode_change(sessions, store, session_id, AgentMode::Code);
            send_session_update(
                tx,
                session_id,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": AgentMode::Code.as_str()
                }),
            );
            // Automatically mark Step 1 `in_progress` so the checklist visibly transitions immediately.
            if !active_plan.is_empty()
                && !active_plan.iter().any(|e| e.status == "in_progress")
                && let Some(first_pending) = active_plan.iter_mut().find(|e| e.status == "pending")
            {
                first_pending.status = "in_progress".to_string();
                emit_plan_update(tx, session_id, active_plan);
            }
            let step_msg = if active_plan.is_empty() {
                "Mode switched to Code."
            } else {
                "Mode switched to Code and Step 1 is now `in_progress`."
            };
            ToolOutcome {
                ok: true,
                title,
                kind: "switch_mode",
                output: format!(
                    "User approved the plan (`Implement plan`). {step_msg} Do NOT stop or narrate a 'Next action' summary — immediately emit your first `edit_file` or `write_file` tool call now, and call `update_plan` as you complete each step."
                ),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        }
        PermissionDecision::Selected(opt_id) => {
            if *mode != AgentMode::Plan {
                *mode = AgentMode::Plan;
                persist_mode_change(sessions, store, session_id, AgentMode::Plan);
                send_session_update(
                    tx,
                    session_id,
                    json!({
                        "sessionUpdate": "current_mode_update",
                        "currentModeId": AgentMode::Plan.as_str()
                    }),
                );
            }
            ToolOutcome {
                ok: true,
                title,
                kind: "switch_mode",
                output: format!(
                    "User selected `{opt_id}` (Revise plan). Mode remains Plan (read-only). Do NOT edit any files; ask the user what they would like to change in the plan and stop."
                ),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            }
        }
        PermissionDecision::Cancelled => ToolOutcome {
            ok: false,
            title,
            kind: "switch_mode",
            output: "Plan approval cancelled by user.".to_string(),
            locations: Vec::new(),
            diff: None,
            cancelled: true,
        },
    };

    emit_tool_update(tx, session_id, tool_call_id, &outcome);
    outcome
}

enum PermissionDecision {
    Selected(String),
    Cancelled,
}

async fn request_client_permission(
    tx: &mpsc::UnboundedSender<Value>,
    pending: &PendingRequests,
    params: Value,
    cancel: CancellationToken,
) -> PermissionDecision {
    let req_id = SERVER_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let (resp_tx, resp_rx) = oneshot::channel::<Value>();
    if let Ok(mut map) = pending.lock() {
        map.insert(req_id, resp_tx);
    }

    let send_ok = tx
        .send(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/request_permission",
            "params": params
        }))
        .is_ok();
    if !send_ok {
        if let Ok(mut map) = pending.lock() {
            map.remove(&req_id);
        }
        return PermissionDecision::Cancelled;
    }

    let frame = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            if let Ok(mut map) = pending.lock() {
                map.remove(&req_id);
            }
            return PermissionDecision::Cancelled;
        }
        res = resp_rx => match res {
            Ok(v) => v,
            Err(_) => return PermissionDecision::Cancelled,
        }
    };

    if frame.get("error").is_some() {
        return PermissionDecision::Cancelled;
    }

    let outcome = frame.pointer("/result/outcome");
    let kind = outcome
        .and_then(|o| o.get("outcome"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if kind == "selected"
        && let Some(opt_id) = outcome
            .and_then(|o| o.get("optionId"))
            .and_then(Value::as_str)
    {
        return PermissionDecision::Selected(opt_id.to_string());
    }
    PermissionDecision::Cancelled
}

fn persist_mode_change(
    sessions: &SessionMap,
    store: &SessionStore,
    session_id: &str,
    new_mode: AgentMode,
) {
    let snapshot = if let Ok(mut map) = sessions.lock()
        && let Some(sess) = map.get_mut(session_id)
    {
        sess.mode = new_mode;
        sess.touch();
        Some(sess.clone())
    } else {
        None
    };
    if let Some(sess) = snapshot
        && let Err(e) = store.save(&sess)
    {
        warn!(session_id = %session_id, "failed to persist plan mode transition: {e}");
    }
}

/// Formats a Unix epoch timestamp (seconds) as RFC3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
fn format_rfc3339_utc(epoch_secs: u64) -> String {
    let secs_of_day = epoch_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (exact for all proleptic Gregorian dates).
    let z = (epoch_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outbound_messages_plan_mode_folds_into_leading_system_message() {
        let msgs = vec![
            ChatMessage::system("You are Forge ACP."),
            ChatMessage::user("Plan this refactor."),
        ];
        let out = outbound_messages_for_mode(&msgs, AgentMode::Plan);
        assert_eq!(out.len(), 2);
        let first = out.first();
        assert_eq!(first.map(|m| m.role.as_str()), Some("system"));
        let sys = first.and_then(|m| m.content.as_deref()).unwrap_or("");
        assert!(sys.contains("You are Forge ACP."));
        assert!(sys.contains("MODE: PLAN (STRICT READ-ONLY)."));
        assert!(
            out.get(1..)
                .is_some_and(|rest| rest.iter().all(|m| m.role != "system"))
        );
    }

    #[test]
    fn outbound_messages_plan_mode_prepends_when_no_leading_system() {
        let msgs = vec![ChatMessage::user("Plan this refactor.")];
        let out = outbound_messages_for_mode(&msgs, AgentMode::Plan);
        assert_eq!(out.len(), 2);
        let first = out.first();
        assert_eq!(first.map(|m| m.role.as_str()), Some("system"));
        assert!(
            first
                .and_then(|m| m.content.as_deref())
                .unwrap_or("")
                .contains("MODE: PLAN (STRICT READ-ONLY).")
        );
        assert_eq!(out.get(1).map(|m| m.role.as_str()), Some("user"));
    }

    #[test]
    fn outbound_messages_code_mode_unchanged() {
        let msgs = vec![
            ChatMessage::system("You are Forge ACP."),
            ChatMessage::user("Fix bug."),
        ];
        let out = outbound_messages_for_mode(&msgs, AgentMode::Code);
        assert_eq!(out.len(), 2);
        assert_eq!(
            out.first().and_then(|m| m.content.as_deref()),
            Some("You are Forge ACP.")
        );
    }

    #[test]
    fn detect_repeating_turn_cycle_catches_periods_2_through_5() {
        let p4 = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        assert_eq!(detect_repeating_turn_cycle(&p4), Some(4));
        let p5 = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
        assert_eq!(detect_repeating_turn_cycle(&p5), Some(5));
        let non_cyclic = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!(detect_repeating_turn_cycle(&non_cyclic), None);
    }
}
