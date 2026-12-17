use std::collections::VecDeque;
use std::error::Error;
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use forge_acp::acp::run_io_with_store;
use forge_acp::compact::{
    COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS, compact_if_needed, estimate_messages_tokens,
};
use forge_acp::mcp::run_mcp_io;
use forge_acp::omlx::OmlxClient;
use forge_acp::policy::{is_mutating_command, is_read_only_prompt, resolve_workspace_path};
use forge_acp::session::{
    AgentMode, AssistantToolCall, ChatMessage, Session, SessionStore, ToolCallFunction,
};
use forge_acp::tools::execute_tool;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, DuplexStream, duplex};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone)]
enum MockChatAction {
    SseChunks(Vec<String>),
    SlowStream { chunk: String, delay: Duration },
}

struct MockState {
    models: Vec<String>,
    actions: VecDeque<MockChatAction>,
}

async fn spawn_mock_omlx(
    state: Arc<Mutex<MockState>>,
) -> TestResult<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}/v1");

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let mut buf = vec![0_u8; 16384];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let req = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[]));
                let first_line = req.lines().next().unwrap_or("");

                if first_line.starts_with("GET /v1/models") {
                    let models = state.lock().map(|s| s.models.clone()).unwrap_or_default();
                    let data: Vec<Value> = models
                        .into_iter()
                        .map(|id| json!({ "id": id, "object": "model", "model_type": "llm" }))
                        .collect();
                    let body = json!({ "object": "list", "data": data }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }

                if first_line.starts_with("POST /v1/chat/completions") {
                    let action = state.lock().ok().and_then(|mut s| s.actions.pop_front());
                    let header = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n";
                    if socket.write_all(header.as_bytes()).await.is_err() {
                        return;
                    }
                    match action {
                        Some(MockChatAction::SseChunks(chunks)) => {
                            for chunk in chunks {
                                let line = format!("data: {chunk}\n\n");
                                if socket.write_all(line.as_bytes()).await.is_err() {
                                    return;
                                }
                            }
                            let _ = socket.write_all(b"data: [DONE]\n\n").await;
                        }
                        Some(MockChatAction::SlowStream { chunk, delay }) => {
                            let line = format!("data: {chunk}\n\n");
                            if socket.write_all(line.as_bytes()).await.is_err() {
                                return;
                            }
                            let _ = socket.flush().await;
                            tokio::time::sleep(delay).await;
                            let _ = socket.write_all(b"data: [DONE]\n\n").await;
                        }
                        None => {
                            let _ = socket.write_all(b"data: [DONE]\n\n").await;
                        }
                    }
                }
            });
        }
    });

    Ok((base_url, handle))
}

struct AcpHarness {
    writer: DuplexStream,
    reader: BufReader<DuplexStream>,
    _store_dir: Option<TempDir>,
    _server_task: tokio::task::JoinHandle<()>,
}

impl AcpHarness {
    fn start(base_url: String) -> TestResult<Self> {
        let store_dir = TempDir::new()?;
        let store = SessionStore::new(store_dir.path().to_path_buf());
        Self::start_with_store(base_url, store, Some(store_dir))
    }

    fn start_with_store(
        base_url: String,
        store: SessionStore,
        owned_dir: Option<TempDir>,
    ) -> TestResult<Self> {
        let (client_write, server_read) = duplex(64 * 1024);
        let (server_write, client_read) = duplex(64 * 1024);
        let client = OmlxClient::new(base_url)?;
        let server_task = tokio::spawn(async move {
            let _ =
                run_io_with_store(BufReader::new(server_read), server_write, client, store).await;
        });
        Ok(Self {
            writer: client_write,
            reader: BufReader::new(client_read),
            _store_dir: owned_dir,
            _server_task: server_task,
        })
    }

    async fn send(&mut self, frame: &Value) -> TestResult {
        let mut s = serde_json::to_string(frame)?;
        s.push('\n');
        self.writer.write_all(s.as_bytes()).await?;
        self.writer.flush().await?;
        Ok(())
    }

    async fn read_frame(&mut self) -> TestResult<Value> {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(5), self.reader.read_line(&mut line))
            .await??;
        if n == 0 {
            return Err("unexpected EOF from ACP server".into());
        }
        Ok(serde_json::from_str(line.trim())?)
    }

    async fn read_until_id(&mut self, target_id: &str) -> TestResult<(Vec<Value>, Value)> {
        let mut updates = Vec::new();
        loop {
            let frame = self.read_frame().await?;
            if frame.get("id").and_then(Value::as_str) == Some(target_id) {
                return Ok((updates, frame));
            }
            updates.push(frame);
        }
    }
}

#[tokio::test]
async fn e2e_initialize_stream_think_tools_and_end_turn() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(
        tmp.path().join("hello.txt"),
        "line one\nold value\nline three\n",
    )?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string(), "forge-9b-mighty".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"<thi"}}]}).to_string(),
                json!({"choices":[{"delta":{"content":"nk>Inspecting file</think>"}}]}).to_string(),
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"hello.txt\"}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_2","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"hello.txt\",\"search\":\"old value\",\"replace\":\"new value\"}"}}]}}]}).to_string(),
                json!({"choices":[{"delta":{"tool_calls":[{"index":1,"id":"tc_3","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"printf ok\"}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Updated hello.txt and verified."}}]})
                    .to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    // 1. initialize
    acp.send(
        &json!({"jsonrpc":"2.0","id":"req_1","method":"initialize","params":{"protocolVersion":1}}),
    )
    .await?;
    let (_, init_res) = acp.read_until_id("req_1").await?;
    assert_eq!(
        init_res
            .pointer("/result/protocolVersion")
            .and_then(Value::as_i64),
        Some(1)
    );
    assert_eq!(
        init_res
            .pointer("/result/agentInfo/name")
            .and_then(Value::as_str),
        Some("forge-acp")
    );

    // 2. session/new
    acp.send(
        &json!({"jsonrpc":"2.0","id":"req_2","method":"session/new","params":{"cwd":tmp.path()}}),
    )
    .await?;
    let (_, new_res) = acp.read_until_id("req_2").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();
    let config_opts = new_res
        .pointer("/result/configOptions")
        .and_then(Value::as_array)
        .ok_or("missing configOptions")?;
    assert_eq!(config_opts.len(), 3);

    // 3. session/set_config_option (thinking -> high)
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"req_3",
        "method":"session/set_config_option",
        "params":{"sessionId":session_id,"configId":"thinking","value":"high"}
    }))
    .await?;
    let (_, cfg_res) = acp.read_until_id("req_3").await?;
    assert!(cfg_res.get("error").is_none());

    // 4. session/prompt
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"req_4",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Edit hello.txt and run a check"}]}
    }))
    .await?;
    let (updates, prompt_res) = acp.read_until_id("req_4").await?;
    assert_eq!(
        prompt_res
            .pointer("/result/stopReason")
            .and_then(Value::as_str),
        Some("end_turn")
    );

    let mut saw_thought = false;
    let mut saw_message = false;
    let mut saw_edit_diff = false;
    let mut saw_cmd_ok = false;

    for u in &updates {
        let Some(upd) = u.pointer("/params/update") else {
            continue;
        };
        match upd.get("sessionUpdate").and_then(Value::as_str) {
            Some("agent_thought_chunk") => {
                if upd
                    .pointer("/content/text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains("Inspecting"))
                {
                    saw_thought = true;
                }
            }
            Some("agent_message_chunk") => {
                if upd
                    .pointer("/content/text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains("Updated hello.txt"))
                {
                    saw_message = true;
                }
            }
            Some("tool_call_update") => {
                let tc_id = upd.get("toolCallId").and_then(Value::as_str);
                let status = upd.get("status").and_then(Value::as_str);
                if tc_id == Some("tc_2") && status == Some("completed") {
                    let has_diff =
                        upd.get("content")
                            .and_then(Value::as_array)
                            .is_some_and(|arr| {
                                arr.iter()
                                    .any(|c| c.get("type").and_then(Value::as_str) == Some("diff"))
                            });
                    if has_diff {
                        saw_edit_diff = true;
                    }
                }
                if tc_id == Some("tc_3") && status == Some("completed") {
                    saw_cmd_ok = true;
                }
            }
            _ => {}
        }
    }

    assert!(saw_thought, "expected agent_thought_chunk from <think>");
    assert!(saw_message, "expected agent_message_chunk");
    assert!(saw_edit_diff, "expected structured diff on edit_file");
    assert!(saw_cmd_ok, "expected run_command completed");

    let edited = fs::read_to_string(tmp.path().join("hello.txt"))?;
    assert!(edited.contains("new value"));

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_cancel_mid_stream_under_200ms() -> TestResult {
    let tmp = TempDir::new()?;
    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![MockChatAction::SlowStream {
            chunk: json!({"choices":[{"delta":{"content":"Starting..."}}]}).to_string(),
            delay: Duration::from_secs(10),
        }]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(
        &json!({"jsonrpc":"2.0","id":"s1","method":"session/new","params":{"cwd":tmp.path()}}),
    )
    .await?;
    let (_, new_res) = acp.read_until_id("s1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Explain this repo"}]}
    }))
    .await?;

    let first = acp.read_frame().await?;
    assert_eq!(
        first
            .pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str),
        Some("agent_message_chunk")
    );

    let start = Instant::now();
    acp.send(&json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":session_id}}))
        .await?;
    let (_, res) = acp.read_until_id("p1").await?;
    let elapsed = start.elapsed();

    assert_eq!(
        res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("cancelled")
    );
    assert!(
        elapsed < Duration::from_millis(200),
        "mid-stream cancel took {elapsed:?}, expected < 200ms"
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_cancel_mid_run_command_under_200ms() -> TestResult {
    let tmp = TempDir::new()?;
    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![MockChatAction::SseChunks(vec![
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_sleep","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"sleep 30\"}"}}]}}]}).to_string(),
        ])]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(
        &json!({"jsonrpc":"2.0","id":"s1","method":"session/new","params":{"cwd":tmp.path()}}),
    )
    .await?;
    let (_, new_res) = acp.read_until_id("s1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Run a long command"}]}
    }))
    .await?;

    let tc_frame = acp.read_frame().await?;
    assert_eq!(
        tc_frame
            .pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str),
        Some("tool_call")
    );

    let start = Instant::now();
    acp.send(&json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":session_id}}))
        .await?;
    let (_, res) = acp.read_until_id("p1").await?;
    let elapsed = start.elapsed();

    assert_eq!(
        res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("cancelled")
    );
    assert!(
        elapsed < Duration::from_millis(200),
        "mid-command cancel took {elapsed:?}, expected < 200ms"
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_missing_model_fails_closed_and_read_only_guard_blocks_writes() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("TODO.md"), "- task 1\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_bad","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"TODO.md\",\"content\":\"hacked\"}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Done reading."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(Arc::clone(&state)).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(
        &json!({"jsonrpc":"2.0","id":"s1","method":"session/new","params":{"cwd":tmp.path()}}),
    )
    .await?;
    let (_, new_res) = acp.read_until_id("s1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"bad_model",
        "method":"session/set_config_option",
        "params":{"sessionId":session_id,"configId":"model","value":"stale-nonexistent-model"}
    }))
    .await?;
    let (_, bad_res) = acp.read_until_id("bad_model").await?;
    assert!(
        bad_res.get("error").is_some(),
        "expected error for stale model"
    );

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"ro_prompt",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Read TODO.md"}]}
    }))
    .await?;
    let (updates, ro_res) = acp.read_until_id("ro_prompt").await?;
    assert_eq!(
        ro_res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("end_turn")
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("TODO.md"))?,
        "- task 1\n"
    );
    let blocked = updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("tool_call_update")
            && u.pointer("/params/update/status").and_then(Value::as_str) == Some("failed")
    });
    assert!(blocked, "expected write_file to fail under read-only guard");

    if let Ok(mut guard) = state.lock() {
        guard.models = vec!["other-live-model".to_string()];
    }
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"gone_model",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Hello"}]}
    }))
    .await?;
    let (_, gone_res) = acp.read_until_id("gone_model").await?;
    assert!(
        gone_res.get("error").is_some(),
        "expected fail-closed error when selected model disappears"
    );

    mock_handle.abort();
    Ok(())
}

#[test]
fn policy_rejects_path_traversal_and_detects_read_only() -> TestResult {
    let tmp = TempDir::new()?;
    let root = tmp.path();
    fs::write(root.join("ok.txt"), "hello")?;

    assert!(resolve_workspace_path(root, "ok.txt", true).is_ok());
    assert!(resolve_workspace_path(root, "../outside.txt", false).is_err());
    assert!(resolve_workspace_path(root, "sub/../../outside.txt", false).is_err());
    assert!(resolve_workspace_path(root, "/etc/hosts", true).is_err());

    assert!(is_read_only_prompt("Read TODO.md"));
    assert!(is_read_only_prompt(
        "Inspect src/main.rs and explain how it works"
    ));
    assert!(!is_read_only_prompt("Read TODO.md and update item 2"));
    assert!(!is_read_only_prompt("Fix the bug in src/acp.rs"));
    assert!(!is_read_only_prompt(
        "Please find and copy skills /tmp/x and clone https://example.com/"
    ));
    Ok(())
}

#[tokio::test]
async fn e2e_session_persistence_and_load_replays_history() -> TestResult {
    let tmp = TempDir::new()?;
    let store_dir = TempDir::new()?;
    let store = SessionStore::new(store_dir.path().to_path_buf());

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"First turn reply."}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Second turn after reload."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;

    // Instance 1: create session, change thinking -> high, run turn 1
    let session_id = {
        let mut acp1 = AcpHarness::start_with_store(base_url.clone(), store.clone(), None)?;
        acp1.send(
            &json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}),
        )
        .await?;
        let (_, new_res) = acp1.read_until_id("n1").await?;
        let sid = new_res
            .pointer("/result/sessionId")
            .and_then(Value::as_str)
            .ok_or("missing sessionId")?
            .to_string();

        acp1.send(&json!({
            "jsonrpc":"2.0",
            "id":"c1",
            "method":"session/set_config_option",
            "params":{"sessionId":sid,"configId":"thinking","value":"high"}
        }))
        .await?;
        let (_, cfg_res) = acp1.read_until_id("c1").await?;
        assert!(cfg_res.get("error").is_none());

        acp1.send(&json!({
            "jsonrpc":"2.0",
            "id":"p1",
            "method":"session/prompt",
            "params":{"sessionId":sid,"prompt":[{"type":"text","text":"Explain the workspace"}]}
        }))
        .await?;
        let (_, p1_res) = acp1.read_until_id("p1").await?;
        assert_eq!(
            p1_res.pointer("/result/stopReason").and_then(Value::as_str),
            Some("end_turn")
        );
        sid
    };

    // Instance 2: list, load (verifying replay), and continue prompting
    let mut acp2 = AcpHarness::start_with_store(base_url, store, None)?;
    acp2.send(&json!({"jsonrpc":"2.0","id":"l1","method":"session/list","params":{}}))
        .await?;
    let (_, list_res) = acp2.read_until_id("l1").await?;
    let listed = list_res
        .pointer("/result/sessions")
        .and_then(Value::as_array)
        .ok_or("missing sessions")?;
    assert!(
        listed
            .iter()
            .any(|s| { s.get("sessionId").and_then(Value::as_str) == Some(session_id.as_str()) })
    );

    acp2.send(&json!({
        "jsonrpc":"2.0",
        "id":"ld1",
        "method":"session/load",
        "params":{"sessionId":session_id,"cwd":tmp.path()}
    }))
    .await?;
    let (replay_updates, load_res) = acp2.read_until_id("ld1").await?;
    assert!(load_res.get("error").is_none());
    let saw_user_replay = replay_updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("user_message_chunk")
    });
    let saw_agent_replay = replay_updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("agent_message_chunk")
    });
    let saw_usage = replay_updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("usage_update")
    });
    assert!(saw_user_replay, "expected user_message_chunk replay");
    assert!(saw_agent_replay, "expected agent_message_chunk replay");
    assert!(saw_usage, "expected usage_update on session/load");

    acp2.send(&json!({
        "jsonrpc":"2.0",
        "id":"p2",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Follow up question"}]}
    }))
    .await?;
    let (_, p2_res) = acp2.read_until_id("p2").await?;
    assert_eq!(
        p2_res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("end_turn")
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_40k_token_auto_compaction_preserves_file_state_and_last_4_turns() -> TestResult {
    let tmp = TempDir::new()?;
    let store_dir = TempDir::new()?;
    let store = SessionStore::new(store_dir.path().to_path_buf());

    // Build a realistic 40K+ token multi-turn session (7 turns: 3 older heavy turns + 4 recent turns)
    let mut sess = Session::new(
        "forge_acp_40k_test".to_string(),
        tmp.path().to_path_buf(),
        "forge-mighty".to_string(),
    );
    let large_payload = "fn sample_line() { let x = 42; }\n".repeat(1_800); // ~59KB (~15K tokens)

    // Turn 1 (older): read src/auth.rs
    sess.messages.push(ChatMessage::user(
        "Refactor auth token validation in src/auth.rs",
    ));
    sess.messages.push(ChatMessage::assistant(
        None,
        Some(vec![AssistantToolCall {
            id: "old_1".to_string(),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: "read_file".to_string(),
                arguments: r#"{"path":"src/auth.rs"}"#.to_string(),
            },
        }]),
    ));
    sess.messages
        .push(ChatMessage::tool("old_1", large_payload.clone()));
    sess.messages.push(ChatMessage::assistant(
        Some("Reviewed src/auth.rs.".to_string()),
        None,
    ));

    // Turn 2 (older): edit src/auth.rs and write src/db.rs
    sess.messages
        .push(ChatMessage::user("Update src/auth.rs and create src/db.rs"));
    sess.messages.push(ChatMessage::assistant(
        None,
        Some(vec![
            AssistantToolCall {
                id: "old_2".to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: "edit_file".to_string(),
                    arguments: r#"{"path":"src/auth.rs","search":"a","replace":"b"}"#.to_string(),
                },
            },
            AssistantToolCall {
                id: "old_3".to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: "write_file".to_string(),
                    arguments: r#"{"path":"src/db.rs","content":"pub fn ok() {}"}"#.to_string(),
                },
            },
        ]),
    ));
    sess.messages
        .push(ChatMessage::tool("old_2", large_payload.clone()));
    sess.messages
        .push(ChatMessage::tool("old_3", large_payload));
    sess.messages.push(ChatMessage::assistant(
        Some("Applied edits.".to_string()),
        None,
    ));

    // Turn 3 (older): run cargo test
    sess.messages.push(ChatMessage::user("Run cargo test"));
    sess.messages.push(ChatMessage::assistant(
        None,
        Some(vec![AssistantToolCall {
            id: "old_4".to_string(),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: "run_command".to_string(),
                arguments: r#"{"command":"cargo test"}"#.to_string(),
            },
        }]),
    ));
    sess.messages.push(ChatMessage::tool(
        "old_4",
        "exit_code: 0\nstdout:\ntest result: ok\nstderr:\n",
    ));
    sess.messages.push(ChatMessage::assistant(
        Some("Tests pass.".to_string()),
        None,
    ));

    // Turns 4..7 (last 4 turns — must remain verbatim!)
    for idx in 4..=7 {
        sess.messages
            .push(ChatMessage::user(format!("Verbatim recent turn {idx}")));
        sess.messages.push(ChatMessage::assistant(
            Some(format!("Verbatim reply {idx}")),
            None,
        ));
    }

    let initial_tokens = estimate_messages_tokens(&sess.messages);
    assert!(
        initial_tokens > 40_000,
        "expected > 40K tokens before compaction, got {initial_tokens}"
    );

    // Direct compaction unit verification
    let mut unit_msgs = sess.messages.clone();
    let report = compact_if_needed(&mut unit_msgs, COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS);
    assert!(report.compacted);
    assert!(report.tokens_after < COMPACT_THRESHOLD_TOKENS);
    let summary_text = unit_msgs
        .get(1)
        .and_then(|m| m.content.as_deref())
        .ok_or("missing compacted state block")?;
    assert!(summary_text.contains("src/auth.rs"));
    assert!(summary_text.contains("src/db.rs"));
    assert!(summary_text.contains("[PASS] `cargo test`"));
    for idx in 4..=7 {
        let needle = format!("Verbatim recent turn {idx}");
        assert!(
            unit_msgs
                .iter()
                .any(|m| m.role == "user" && m.content.as_deref() == Some(needle.as_str())),
            "missing verbatim recent turn {idx}"
        );
    }

    // End-to-end ACP verification: save 40K session -> load -> prompt -> verify quiet compaction
    store.save(&sess)?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![MockChatAction::SseChunks(vec![
            json!({"choices":[{"delta":{"content":"Ready for the next step."}}]}).to_string(),
        ])]),
    }));
    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start_with_store(base_url, store.clone(), None)?;

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"load40k",
        "method":"session/load",
        "params":{"sessionId":"forge_acp_40k_test","cwd":tmp.path()}
    }))
    .await?;
    let (_, load_res) = acp.read_until_id("load40k").await?;
    assert!(load_res.get("error").is_none());

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"next_turn",
        "method":"session/prompt",
        "params":{"sessionId":"forge_acp_40k_test","prompt":[{"type":"text","text":"What is the next step?"}]}
    }))
    .await?;
    let (updates, next_res) = acp.read_until_id("next_turn").await?;
    assert_eq!(
        next_res
            .pointer("/result/stopReason")
            .and_then(Value::as_str),
        Some("end_turn")
    );

    let saw_compacted_usage = updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("usage_update")
            && u.pointer("/params/update/used")
                .and_then(Value::as_u64)
                .is_some_and(|used| used < 32_000)
    });
    assert!(saw_compacted_usage, "expected quiet usage_update < 32K");

    let persisted = store.load("forge_acp_40k_test")?;
    assert!(persisted.compaction_count >= 1);
    assert!(estimate_messages_tokens(&persisted.messages) < COMPACT_THRESHOLD_TOKENS);

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_plan_mode_blocks_every_write_and_code_mode_executes_cleanly() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("app.txt"), "version = 1\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            // Turn 1 (Plan mode): model tries read_file (ok), edit_file (blocked), write_file (blocked),
            // mutating run_command (blocked), and safe read-only ls (ok)
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"p_read","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"app.txt\"}"}},
                    {"index":1,"id":"p_edit","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"app.txt\",\"search\":\"version = 1\",\"replace\":\"version = 2\"}"}},
                    {"index":2,"id":"p_write","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"new.txt\",\"content\":\"created\"}"}},
                    {"index":3,"id":"p_cmd_mut","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"echo hacked > app.txt\"}"}},
                    {"index":4,"id":"p_cmd_ro","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"ls\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Plan: 1) Update app.txt to version = 2. 2) Create new.txt. Switch to Code mode to execute."}}]}).to_string(),
            ]),
            // Turn 2 (Code mode): execute the approved plan
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"c_edit","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"app.txt\",\"search\":\"version = 1\",\"replace\":\"version = 2\"}"}},
                    {"index":1,"id":"c_write","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"new.txt\",\"content\":\"created\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Executed the plan cleanly."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(
        &json!({"jsonrpc":"2.0","id":"s1","method":"session/new","params":{"cwd":tmp.path()}}),
    )
    .await?;
    let (_, new_res) = acp.read_until_id("s1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();
    assert_eq!(
        new_res
            .pointer("/result/modes/currentModeId")
            .and_then(Value::as_str),
        Some("code")
    );

    // Switch to Plan mode via session/set_config_option
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"m_plan",
        "method":"session/set_config_option",
        "params":{"sessionId":session_id,"configId":"mode","value":"plan"}
    }))
    .await?;
    let (mode_updates, plan_cfg_res) = acp.read_until_id("m_plan").await?;
    assert!(plan_cfg_res.get("error").is_none());
    assert!(mode_updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate")
            .and_then(Value::as_str)
            == Some("current_mode_update")
            && u.pointer("/params/update/currentModeId")
                .and_then(Value::as_str)
                == Some("plan")
    }));

    // Run a mutating prompt in Plan mode -> 0 disk writes possible!
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p_plan",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Update app.txt and create new.txt"}]}
    }))
    .await?;
    let (plan_updates, plan_res) = acp.read_until_id("p_plan").await?;
    assert_eq!(
        plan_res
            .pointer("/result/stopReason")
            .and_then(Value::as_str),
        Some("end_turn")
    );

    let status_for = |updates: &[Value], id: &str| -> Option<String> {
        updates.iter().find_map(|u| {
            let upd = u.pointer("/params/update")?;
            if upd.get("sessionUpdate").and_then(Value::as_str) == Some("tool_call_update")
                && upd.get("toolCallId").and_then(Value::as_str) == Some(id)
            {
                upd.get("status").and_then(Value::as_str).map(String::from)
            } else {
                None
            }
        })
    };

    assert_eq!(
        status_for(&plan_updates, "p_read").as_deref(),
        Some("completed")
    );
    assert_eq!(
        status_for(&plan_updates, "p_cmd_ro").as_deref(),
        Some("completed")
    );
    assert_eq!(
        status_for(&plan_updates, "p_edit").as_deref(),
        Some("failed")
    );
    assert_eq!(
        status_for(&plan_updates, "p_write").as_deref(),
        Some("failed")
    );
    assert_eq!(
        status_for(&plan_updates, "p_cmd_mut").as_deref(),
        Some("failed")
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("app.txt"))?,
        "version = 1\n"
    );
    assert!(!tmp.path().join("new.txt").exists());

    // Switch back to Code mode via session/set_mode and execute the approved plan
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"m_code",
        "method":"session/set_mode",
        "params":{"sessionId":session_id,"modeId":"code"}
    }))
    .await?;
    let (_, code_res) = acp.read_until_id("m_code").await?;
    assert!(code_res.get("error").is_none());

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p_exec",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Execute the approved plan"}]}
    }))
    .await?;
    let (exec_updates, exec_res) = acp.read_until_id("p_exec").await?;
    assert_eq!(
        exec_res
            .pointer("/result/stopReason")
            .and_then(Value::as_str),
        Some("end_turn")
    );
    assert_eq!(
        status_for(&exec_updates, "c_edit").as_deref(),
        Some("completed")
    );
    assert_eq!(
        status_for(&exec_updates, "c_write").as_deref(),
        Some("completed")
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("app.txt"))?,
        "version = 2\n"
    );
    assert_eq!(fs::read_to_string(tmp.path().join("new.txt"))?, "created");

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn m4a_css_seo_engine_validates_subcommand_and_runs_help() -> TestResult {
    let tmp = TempDir::new()?;

    let bad = execute_tool(
        tmp.path(),
        "css_seo_engine",
        &json!({ "subcommand": "rm -rf /" }),
        AgentMode::Plan,
        false,
        CancellationToken::new(),
    )
    .await;
    assert!(!bad.ok);
    assert!(bad.output.contains("invalid subcommand"));

    let ok = execute_tool(
        tmp.path(),
        "css_seo_engine",
        &json!({ "subcommand": "css-type-verify", "args": ["--help"] }),
        AgentMode::Plan,
        false,
        CancellationToken::new(),
    )
    .await;
    assert!(
        ok.ok,
        "expected css-type-verify --help to succeed: {}",
        ok.output
    );
    assert!(ok.output.contains("exit_code: 0"));
    Ok(())
}

#[tokio::test]
async fn m4b_verify_browser_validates_url_and_inspects_local_page_via_cdp() -> TestResult {
    let tmp = TempDir::new()?;

    let bad = execute_tool(
        tmp.path(),
        "verify_browser",
        &json!({ "url": "file:///etc/hosts" }),
        AgentMode::Plan,
        false,
        CancellationToken::new(),
    )
    .await;
    assert!(!bad.ok);
    assert!(bad.output.contains("http://"));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let page_server = tokio::spawn(async move {
        let html = "<!doctype html><html><head><title>Forge CDP Proof</title></head><body><h1>Hello Headless CDP</h1></body></html>";
        let resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/html; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{html}",
            html.len()
        );
        for _ in 0..4 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut req_buf = [0_u8; 2048];
            let _ = sock.read(&mut req_buf).await;
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let outcome = execute_tool(
        tmp.path(),
        "verify_browser",
        &json!({
            "url": format!("http://{addr}/"),
            "viewport": "desktop",
            "wait_ms": 300
        }),
        AgentMode::Plan,
        false,
        CancellationToken::new(),
    )
    .await;

    page_server.abort();
    assert!(outcome.ok, "verify_browser failed: {}", outcome.output);
    assert!(outcome.output.contains("title: Forge CDP Proof"));
    assert!(outcome.output.contains("horizontal_overflow: false"));
    assert!(outcome.output.contains("console_errors: 0"));
    assert!(outcome.output.contains("Hello Headless CDP"));
    Ok(())
}

#[tokio::test]
async fn m4c_mcp_bridge_lists_all_tools_and_executes_safely() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("README.md"), "# Forge ACP\n")?;

    let (mut client_w, server_r) = duplex(64 * 1024);
    let (server_w, client_r) = duplex(64 * 1024);
    let cwd = tmp.path().to_path_buf();
    let mcp_task = tokio::spawn(async move {
        let _ = run_mcp_io(BufReader::new(server_r), server_w, cwd).await;
    });
    let mut reader = BufReader::new(client_r);

    async fn send_recv(
        w: &mut DuplexStream,
        r: &mut BufReader<DuplexStream>,
        msg: Value,
    ) -> TestResult<Value> {
        let mut s = serde_json::to_string(&msg)?;
        s.push('\n');
        w.write_all(s.as_bytes()).await?;
        w.flush().await?;
        let mut line = String::new();
        r.read_line(&mut line).await?;
        Ok(serde_json::from_str(line.trim())?)
    }

    let init = send_recv(
        &mut client_w,
        &mut reader,
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
    )
    .await?;
    assert_eq!(
        init.pointer("/result/serverInfo/name")
            .and_then(Value::as_str),
        Some("forge-acp")
    );

    let list = send_recv(
        &mut client_w,
        &mut reader,
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
    )
    .await?;
    let tools = list
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .ok_or("missing mcp tools")?;
    assert_eq!(tools.len(), 8);

    let read_ok = send_recv(
        &mut client_w,
        &mut reader,
        json!({
            "jsonrpc":"2.0",
            "id":3,
            "method":"tools/call",
            "params":{"name":"read_file","arguments":{"path":"README.md"}}
        }),
    )
    .await?;
    assert_eq!(
        read_ok.pointer("/result/isError").and_then(Value::as_bool),
        Some(false)
    );
    assert!(
        read_ok
            .pointer("/result/content/0/text")
            .and_then(Value::as_str)
            .is_some_and(|t| t.contains("# Forge ACP"))
    );

    let escape = send_recv(
        &mut client_w,
        &mut reader,
        json!({
            "jsonrpc":"2.0",
            "id":4,
            "method":"tools/call",
            "params":{"name":"read_file","arguments":{"path":"../outside.txt"}}
        }),
    )
    .await?;
    assert_eq!(
        escape.pointer("/result/isError").and_then(Value::as_bool),
        Some(true)
    );

    drop(client_w);
    let _ = mcp_task.await;
    Ok(())
}

#[tokio::test]
async fn e2e_propose_plan_emits_plan_card_requests_permission_and_switches_to_code() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("page.svelte"), "<h1>Old</h1>\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            // Step 1: in Plan mode, model proposes an interactive plan
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"plan_1","type":"function","function":{"name":"propose_plan","arguments":"{\"title\":\"UI Modernization\",\"summary\":\"Upgrade heading in page.svelte\",\"steps\":[{\"content\":\"Update heading in page.svelte\",\"priority\":\"high\"}]}"}}
                ]}}]}).to_string(),
            ]),
            // Step 2: model narrates "Next action" with 0 tool calls — harness must nudge it to emit the edit!
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Next action: Apply Step 1 edits to page.svelte."}}]}).to_string(),
            ]),
            // Step 3: after automatic nudge, model emits the real edit_file call and succeeds in same turn
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"edit_1","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"page.svelte\",\"search\":\"<h1>Old</h1>\",\"replace\":\"<h1>New</h1>\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Implemented the approved plan."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    // Switch to Plan mode first
    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":session_id,"modeId":"plan"}}))
        .await?;
    let _ = acp.read_until_id("m1").await?;

    // Send prompt and interactively approve the permission request
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Plan UI improvements"}]}
    }))
    .await?;

    let mut saw_plan_update = false;
    let mut saw_permission_req = false;
    let mut saw_mode_switch_to_code = false;
    loop {
        let frame = acp.read_frame().await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            saw_permission_req = true;
            let perm_id = frame.get("id").cloned().ok_or("missing permission id")?;
            let options = frame
                .pointer("/params/options")
                .and_then(Value::as_array)
                .ok_or("missing permission options")?;
            assert!(
                options
                    .iter()
                    .any(|o| o.get("optionId").and_then(Value::as_str) == Some("implement"))
            );
            assert!(
                options
                    .iter()
                    .any(|o| o.get("optionId").and_then(Value::as_str) == Some("revise"))
            );
            acp.send(&json!({
                "jsonrpc": "2.0",
                "id": perm_id,
                "result": {
                    "outcome": {
                        "outcome": "selected",
                        "optionId": "implement"
                    }
                }
            }))
            .await?;
            continue;
        }
        if frame.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("plan") {
            let entries = frame
                .pointer("/params/update/entries")
                .and_then(Value::as_array)
                .ok_or("missing plan entries")?;
            assert_eq!(entries.len(), 1);
            saw_plan_update = true;
        }
        if frame.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
            == Some("current_mode_update")
            && frame
                .pointer("/params/update/currentModeId")
                .and_then(Value::as_str)
                == Some("code")
        {
            saw_mode_switch_to_code = true;
        }
        if frame.get("id").and_then(Value::as_str) == Some("p1") {
            assert_eq!(
                frame.pointer("/result/stopReason").and_then(Value::as_str),
                Some("end_turn")
            );
            break;
        }
    }

    assert!(saw_plan_update, "expected sessionUpdate: plan");
    assert!(saw_permission_req, "expected session/request_permission");
    assert!(
        saw_mode_switch_to_code,
        "expected current_mode_update -> code"
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("page.svelte"))?,
        "<h1>New</h1>\n"
    );

    // Also verify session/list emits RFC3339 updatedAt string
    acp.send(&json!({"jsonrpc":"2.0","id":"l1","method":"session/list","params":{}}))
        .await?;
    let (_, list_res) = acp.read_until_id("l1").await?;
    let updated_at = list_res
        .pointer("/result/sessions/0/updatedAt")
        .and_then(Value::as_str)
        .ok_or("expected RFC3339 updatedAt string")?;
    assert!(updated_at.contains('T') && updated_at.ends_with('Z'));

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_compact_permission_modal_and_live_plan_status_transitions() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("page.svelte"), "<h1>Old</h1>\n")?;
    fs::write(tmp.path().join("app.css"), "body { color: black; }\n")?;

    // Deliberately bloated summary with code fences and >12 lines to verify strict modal budgeting
    let bloated_summary = [
        "- Scope: Modernize hero typography and palette",
        "- Files: page.svelte, app.css",
        "- Risk: Low, reversible CSS/HTML update",
        "```css",
        "body { background: #111; color: #fff; }",
        "h1 { font-size: clamp(2rem, 5vw, 4rem); }",
        "```",
        "- Line 4 extra detail",
        "- Line 5 extra detail",
        "- Line 6 extra detail",
        "- Line 7 extra detail",
        "- Line 8 extra detail",
        "- Line 9 extra detail",
        "- Line 10 extra detail",
        "- Line 11 extra detail",
    ]
    .join("\n");

    let propose_args = json!({
        "title": "UI Modernization",
        "summary": bloated_summary,
        "steps": [
            { "content": "Update heading in page.svelte", "priority": "high" },
            { "content": "Refine color token in app.css", "priority": "medium" }
        ]
    })
    .to_string();

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"plan_1","type":"function","function":{"name":"propose_plan","arguments":propose_args}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"edit_1","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"page.svelte\",\"search\":\"<h1>Old</h1>\",\"replace\":\"<h1>Modern</h1>\"}"}},
                    {"index":1,"id":"up_1","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}},
                    {"index":2,"id":"up_2","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":2,\"status\":\"in_progress\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"edit_2","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"app.css\",\"search\":\"color: black;\",\"replace\":\"color: oklch(0.2 0 0);\"}"}},
                    {"index":1,"id":"up_3","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":2,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"All planned steps completed."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":session_id,"modeId":"plan"}}))
        .await?;
    let _ = acp.read_until_id("m1").await?;

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Plan UI modernization"}]}
    }))
    .await?;

    let mut plan_snapshots: Vec<Vec<String>> = Vec::new();
    let mut saw_compact_modal = false;
    loop {
        let frame = acp.read_frame().await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            let title = frame
                .pointer("/params/toolCall/title")
                .and_then(Value::as_str)
                .unwrap_or("");
            assert_eq!(title, "Plan · UI Modernization (2 steps)");

            let modal_text = frame
                .pointer("/params/toolCall/content/0/content/text")
                .and_then(Value::as_str)
                .unwrap_or("");
            assert!(
                !modal_text.contains("```"),
                "permission modal must strip fenced code blocks: {modal_text}"
            );
            assert!(
                modal_text.lines().count() <= 10,
                "permission modal must be compact (<= 10 lines), got {}",
                modal_text.lines().count()
            );
            assert!(
                modal_text.chars().count() <= 640,
                "permission modal must be compact (<= 640 chars), got {}",
                modal_text.chars().count()
            );

            let options = frame
                .pointer("/params/options")
                .and_then(Value::as_array)
                .ok_or("missing permission options")?;
            assert_eq!(
                options.first().and_then(|o| o.get("name")).and_then(Value::as_str),
                Some("Implement plan")
            );
            assert_eq!(
                options.get(1).and_then(|o| o.get("name")).and_then(Value::as_str),
                Some("Revise plan")
            );
            saw_compact_modal = true;

            let perm_id = frame.get("id").cloned().ok_or("missing permission id")?;
            acp.send(&json!({
                "jsonrpc": "2.0",
                "id": perm_id,
                "result": { "outcome": { "outcome": "selected", "optionId": "implement" } }
            }))
            .await?;
            continue;
        }
        if frame.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("plan")
            && let Some(entries) = frame.pointer("/params/update/entries").and_then(Value::as_array)
        {
            let statuses: Vec<String> = entries
                .iter()
                .filter_map(|e| e.get("status").and_then(Value::as_str).map(String::from))
                .collect();
            plan_snapshots.push(statuses);
        }
        if frame.get("id").and_then(Value::as_str) == Some("p1") {
            assert_eq!(
                frame.pointer("/result/stopReason").and_then(Value::as_str),
                Some("end_turn")
            );
            break;
        }
    }

    assert!(saw_compact_modal, "expected compact permission modal");
    // Expected progression:
    // 1. [pending, pending] (propose_plan)
    // 2. [in_progress, pending] (auto-promoted on Implement plan)
    // 3. [completed, pending] (update_plan step 1)
    // 4. [completed, in_progress] (update_plan step 2)
    // 5. [completed, completed] (update_plan step 2 done)
    assert_eq!(
        plan_snapshots,
        vec![
            vec!["pending".to_string(), "pending".to_string()],
            vec!["in_progress".to_string(), "pending".to_string()],
            vec!["completed".to_string(), "pending".to_string()],
            vec!["completed".to_string(), "in_progress".to_string()],
            vec!["completed".to_string(), "completed".to_string()],
        ]
    );
    assert_eq!(fs::read_to_string(tmp.path().join("page.svelte"))?, "<h1>Modern</h1>\n");
    assert_eq!(
        fs::read_to_string(tmp.path().join("app.css"))?,
        "body { color: oklch(0.2 0 0); }\n"
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_revise_plan_stays_locked_and_cancel_permission_under_200ms() -> TestResult {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("notes.txt"), "original\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            // Turn 1: propose plan -> user clicks Revise -> model attempts write (must be blocked!)
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"plan_rev","type":"function","function":{"name":"propose_plan","arguments":"{\"title\":\"Update notes\",\"summary\":\"Edit notes.txt\",\"steps\":[{\"content\":\"Edit notes.txt\"}]}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"bad_edit","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"notes.txt\",\"content\":\"clobbered\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"What would you like to revise in the plan?"}}]}).to_string(),
            ]),
            // Turn 2: propose plan -> user cancels permission modal -> must abort <200ms
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"plan_cancel","type":"function","function":{"name":"propose_plan","arguments":"{\"title\":\"Second plan\",\"summary\":\"Edit notes.txt\",\"steps\":[{\"content\":\"Edit notes.txt\"}]}"}}
                ]}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start(base_url)?;

    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":session_id,"modeId":"plan"}}))
        .await?;
    let _ = acp.read_until_id("m1").await?;

    // Turn 1: Revise plan
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Plan notes update"}]}
    }))
    .await?;

    let mut saw_blocked_write = false;
    loop {
        let frame = acp.read_frame().await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            let perm_id = frame.get("id").cloned().ok_or("missing perm id")?;
            acp.send(&json!({
                "jsonrpc": "2.0",
                "id": perm_id,
                "result": { "outcome": { "outcome": "selected", "optionId": "revise" } }
            }))
            .await?;
            continue;
        }
        if frame.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
            == Some("tool_call_update")
            && frame.pointer("/params/update/toolCallId").and_then(Value::as_str)
                == Some("bad_edit")
            && frame.pointer("/params/update/status").and_then(Value::as_str) == Some("failed")
        {
            saw_blocked_write = true;
        }
        if frame.get("id").and_then(Value::as_str) == Some("p1") {
            break;
        }
    }
    assert!(saw_blocked_write, "write_file must stay blocked after Revise plan");
    assert_eq!(fs::read_to_string(tmp.path().join("notes.txt"))?, "original\n");

    // Turn 2: Cancel while waiting on permission modal
    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p2",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Try again"}]}
    }))
    .await?;

    loop {
        let frame = acp.read_frame().await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            let start = Instant::now();
            acp.send(&json!({
                "jsonrpc":"2.0",
                "method":"session/cancel",
                "params":{"sessionId":session_id}
            }))
            .await?;
            let (_, cancel_res) = acp.read_until_id("p2").await?;
            let elapsed = start.elapsed();
            assert_eq!(
                cancel_res.pointer("/result/stopReason").and_then(Value::as_str),
                Some("cancelled")
            );
            assert!(
                elapsed < Duration::from_millis(200),
                "permission cancel took {elapsed:?}, expected < 200ms"
            );
            break;
        }
    }

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_premature_blocked_recovery_and_policy_git_branch_guard() -> TestResult {
    // Verify policy blocks mutating git branch commands while allowing read-only ones
    assert!(!is_mutating_command("git branch --show-current"));
    assert!(!is_mutating_command("git branch -a"));
    assert!(is_mutating_command("git branch -D main"));
    assert!(is_mutating_command("git branch new-feature"));

    let tmp = TempDir::new()?;
    let store_dir = TempDir::new()?;
    let store = SessionStore::new(store_dir.path().to_path_buf());
    fs::write(tmp.path().join("index.html"), "<h1>Hello</h1>\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            // Step 1: Model prematurely claims BLOCKED with 0 tool calls
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"BLOCKED: workspace is empty."}}]}).to_string(),
            ]),
            // Step 2: After automatic recovery nudge, model calls find_files
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"ff_1","type":"function","function":{"name":"find_files","arguments":"{}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Found index.html and reviewed it."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start_with_store(base_url.clone(), store.clone(), None)?;

    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let session_id = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Review index.html"}]}
    }))
    .await?;
    let (updates, p1_res) = acp.read_until_id("p1").await?;
    assert_eq!(
        p1_res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("end_turn")
    );
    assert!(
        updates.iter().any(|u| {
            u.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("tool_call")
                && u.pointer("/params/update/name").and_then(Value::as_str) == Some("find_files")
        }),
        "expected automatic recovery to trigger find_files"
    );

    // Reload session and verify internal recovery nudge is NOT replayed as a user_message_chunk
    let mut acp2 = AcpHarness::start_with_store(base_url, store, None)?;
    acp2.send(&json!({
        "jsonrpc":"2.0",
        "id":"ld1",
        "method":"session/load",
        "params":{"sessionId":session_id,"cwd":tmp.path()}
    }))
    .await?;
    let (replay, _) = acp2.read_until_id("ld1").await?;
    let replayed_internal = replay.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
            == Some("user_message_chunk")
            && u.pointer("/params/update/content/text")
                .and_then(Value::as_str)
                .is_some_and(|t| t.contains("[forge-acp]"))
    });
    assert!(
        !replayed_internal,
        "internal recovery nudges must not be replayed as user_message_chunk"
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn e2e_persisted_plan_replay_real_sse_usage_line_locations_and_images() -> TestResult {
    let tmp = TempDir::new()?;
    let store_dir = TempDir::new()?;
    let store = SessionStore::new(store_dir.path().to_path_buf());
    fs::write(tmp.path().join("demo.rs"), "fn a() {}\nfn target() { old(); }\nfn b() {}\n")?;

    let state = Arc::new(Mutex::new(MockState {
        models: vec!["forge-mighty".to_string()],
        actions: VecDeque::from(vec![
            // Turn 1: create 2-step plan via update_plan + edit line 2 + report real SSE usage 4321
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u1","type":"function","function":{"name":"update_plan","arguments":"{\"entries\":[{\"content\":\"Edit target()\",\"status\":\"in_progress\"},{\"content\":\"Verify build\",\"status\":\"pending\"}]}"}},
                    {"index":1,"id":"e1","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"demo.rs\",\"search\":\"old()\",\"replace\":\"new()\"}"}},
                    {"index":2,"id":"u2","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Step 1 done."}}]}).to_string(),
                json!({"choices":[],"usage":{"prompt_tokens":4000,"completion_tokens":321,"total_tokens":4321}}).to_string(),
            ]),
            // Turn 2 (after restart + session/load): update step 2 on the persisted plan!
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u3","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":2,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"content":"Step 2 completed after reload."}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;

    // Instance 1
    let session_id = {
        let mut acp1 = AcpHarness::start_with_store(base_url.clone(), store.clone(), None)?;
        acp1.send(&json!({"jsonrpc":"2.0","id":"i1","method":"initialize","params":{"protocolVersion":1}}))
            .await?;
        let (_, init_res) = acp1.read_until_id("i1").await?;
        assert_eq!(
            init_res
                .pointer("/result/agentCapabilities/promptCapabilities/image")
                .and_then(Value::as_bool),
            Some(true),
            "expected promptCapabilities.image = true"
        );

        acp1.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
            .await?;
        let (_, new_res) = acp1.read_until_id("n1").await?;
        let sid = new_res
            .pointer("/result/sessionId")
            .and_then(Value::as_str)
            .ok_or("missing sessionId")?
            .to_string();

        acp1.send(&json!({
            "jsonrpc":"2.0",
            "id":"p1",
            "method":"session/prompt",
            "params":{
                "sessionId":sid,
                "prompt":[
                    {"type":"text","text":"Update demo.rs"},
                    {"type":"resource","resource":{"uri":"file:///demo.rs","text":"fn target() { old(); }"}},
                    {"type":"image","mimeType":"image/png","data":"iVBORw0KGgo="}
                ]
            }
        }))
        .await?;
        let (updates, p1_res) = acp1.read_until_id("p1").await?;
        assert_eq!(
            p1_res.pointer("/result/stopReason").and_then(Value::as_str),
            Some("end_turn")
        );

        // Verify line-level location on edit_file (line 2)
        let saw_line_2 = updates.iter().any(|u| {
            u.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
                == Some("tool_call_update")
                && u.pointer("/params/update/toolCallId").and_then(Value::as_str) == Some("e1")
                && u.pointer("/params/update/locations/0/line").and_then(Value::as_u64) == Some(2)
        });
        assert!(saw_line_2, "expected clickable line: 2 on edit_file location");

        // Verify exact server-reported SSE usage (4321)
        let saw_exact_usage = updates.iter().any(|u| {
            u.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
                == Some("usage_update")
                && u.pointer("/params/update/used").and_then(Value::as_u64) == Some(4321)
        });
        assert!(saw_exact_usage, "expected exact server SSE usage_update (4321)");
        sid
    };

    // Instance 2: reload session -> verify persisted plan is replayed AND Turn 2 update_plan works!
    let mut acp2 = AcpHarness::start_with_store(base_url, store, None)?;
    acp2.send(&json!({
        "jsonrpc":"2.0",
        "id":"ld1",
        "method":"session/load",
        "params":{"sessionId":session_id,"cwd":tmp.path()}
    }))
    .await?;
    let (replay, _) = acp2.read_until_id("ld1").await?;
    let replayed_plan = replay.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("plan")
            && u.pointer("/params/update/entries/0/status").and_then(Value::as_str)
                == Some("completed")
            && u.pointer("/params/update/entries/1/status").and_then(Value::as_str)
                == Some("pending")
    });
    assert!(replayed_plan, "expected session/load to replay persisted active_plan");

    acp2.send(&json!({
        "jsonrpc":"2.0",
        "id":"p2",
        "method":"session/prompt",
        "params":{"sessionId":session_id,"prompt":[{"type":"text","text":"Finish step 2"}]}
    }))
    .await?;
    let (p2_updates, p2_res) = acp2.read_until_id("p2").await?;
    assert_eq!(
        p2_res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("end_turn")
    );
    let step2_completed = p2_updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("plan")
            && u.pointer("/params/update/entries/1/status").and_then(Value::as_str)
                == Some("completed")
    });
    assert!(step2_completed, "expected Turn 2 update_plan to complete step 2 on persisted plan");

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn identical_successful_tool_loop_pauses_at_three_and_injects_hint() -> TestResult {
    let tmp = TempDir::new()?;
    let sess_dir = TempDir::new()?;
    let store = SessionStore::new(sess_dir.path().to_path_buf());

    // Simulate the live `forge_acp_53838_1.json` bug: model repeatedly calls `find_files({"max_results": 30})`
    // in an empty workspace in Plan mode (`outcome.ok == true`, output = `(no matching files)`).
    let repeat_action = |idx: usize| {
        MockChatAction::SseChunks(vec![
            json!({"choices":[{"delta":{"reasoning_content":"\nDiscover files with find_files.\n","content":"\n\n","tool_calls":[
                {"index":0,"id":format!("f{idx}"),"type":"function","function":{"name":"find_files","arguments":"{\"max_results\": 30}"}}
            ]}}]}).to_string(),
        ])
    };
    let state = Arc::new(Mutex::new(MockState {
        models: vec!["sakae-small".to_string()],
        actions: VecDeque::from(vec![
            repeat_action(1),
            repeat_action(2),
            repeat_action(3),
            repeat_action(4),
            repeat_action(5),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start_with_store(base_url, store.clone(), None)?;
    acp.send(&json!({"jsonrpc":"2.0","id":"i1","method":"initialize","params":{"protocolVersion":1}}))
        .await?;
    let _ = acp.read_until_id("i1").await?;

    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let sid = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();

    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":sid,"modeId":"plan"}}))
        .await?;
    let _ = acp.read_until_id("m1").await?;

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"p1",
        "method":"session/prompt",
        "params":{"sessionId":sid,"prompt":[{"type":"text","text":"Build the greenfield app"}]}
    }))
    .await?;
    let (updates, p1_res) = acp.read_until_id("p1").await?;
    assert_eq!(
        p1_res.pointer("/result/stopReason").and_then(Value::as_str),
        Some("end_turn")
    );

    let tool_calls: Vec<&Value> = updates
        .iter()
        .filter(|u| {
            u.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("tool_call")
        })
        .collect();
    assert_eq!(
        tool_calls.len(),
        3,
        "must stop identical successful tool-call loop at 3 instead of looping 45-200 times"
    );

    let saw_pause = updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
            == Some("agent_message_chunk")
            && u.pointer("/params/update/content/text")
                .and_then(Value::as_str)
                .is_some_and(|t| t.contains("Paused: repeated identical tool call(s)"))
    });
    assert!(saw_pause, "expected clear pause notice on repeated identical tool loop");

    let saved = store.load(&sid)?;
    let tool_msgs: Vec<&ChatMessage> = saved.messages.iter().filter(|m| m.role == "tool").collect();
    assert_eq!(tool_msgs.len(), 3);
    assert!(
        tool_msgs
            .get(1)
            .and_then(|m| m.content.as_deref())
            .is_some_and(|c| c.contains("Do NOT repeat it") && c.contains("propose_plan")),
        "expected 2nd identical tool turn to inject anti-loop hint"
    );
    // Also verify whitespace-only assistant content was normalized to None and reasoning was trimmed.
    let first_asst = saved
        .messages
        .iter()
        .find(|m| m.role == "assistant")
        .ok_or("missing assistant message")?;
    assert!(first_asst.content.is_none(), "whitespace-only tool turn content should be None");
    assert_eq!(
        first_asst.reasoning_content.as_deref(),
        Some("Discover files with find_files.")
    );

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn propose_plan_stringified_steps_and_update_plan_loop_protection() -> TestResult {
    let tmp = TempDir::new()?;
    let sess_dir = TempDir::new()?;
    let store = SessionStore::new(sess_dir.path().to_path_buf());

    // Exact reproduction of two live failures:
    // 1. `propose_plan` receiving JSON-stringified `steps` (as emitted by Qwen3.5 XML tool parser in task-50)
    //    must populate `active_plan` so `update_plan({"step_index": 1, "status": "completed"})` succeeds.
    // 2. Repeated `update_plan` loop in Code mode (as in `forge_acp_53838_2.json`) must inject hint on #2 and pause on #3.
    let stringified_steps = serde_json::to_string(&json!([
        {"content": "Seed API", "priority": "high", "status": "pending"},
        {"content": "Verify tests", "priority": "medium", "status": "pending"}
    ]))?;
    let propose_args = serde_json::to_string(&json!({
        "title": "Seed and verify repo",
        "summary": "- Create api/Cargo.toml\n- Run cargo test",
        "steps": stringified_steps
    }))?;
    let state = Arc::new(Mutex::new(MockState {
        models: vec!["sakae-small".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"p1","type":"function","function":{"name":"propose_plan","arguments":propose_args}}
                ]}}]}).to_string(),
            ]),
            // 3 consecutive `update_plan` calls without intervening edits (step 1 completed, then 2 identical repeats)
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u1","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u2","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u3","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"u4","type":"function","function":{"name":"update_plan","arguments":"{\"step_index\":1,\"status\":\"completed\"}"}}
                ]}}]}).to_string(),
            ]),
        ]),
    }));

    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start_with_store(base_url, store.clone(), None)?;
    acp.send(&json!({"jsonrpc":"2.0","id":"i1","method":"initialize","params":{"protocolVersion":1}}))
        .await?;
    let _ = acp.read_until_id("i1").await?;
    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}}))
        .await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let sid = new_res
        .pointer("/result/sessionId")
        .and_then(Value::as_str)
        .ok_or("missing sessionId")?
        .to_string();
    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":sid,"modeId":"plan"}}))
        .await?;
    let _ = acp.read_until_id("m1").await?;

    acp.send(&json!({
        "jsonrpc":"2.0",
        "id":"pr1",
        "method":"session/prompt",
        "params":{"sessionId":sid,"prompt":[{"type":"text","text":"Seed and verify"}]}
    }))
    .await?;

    let mut updates = Vec::new();
    let mut approved_steps_count = 0_u64;
    loop {
        let frame = acp.read_frame().await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/request_permission") {
            let req_id = frame.get("id").cloned().unwrap_or(Value::Null);
            acp.send(&json!({
                "jsonrpc":"2.0",
                "id": req_id,
                "result": { "outcome": { "outcome": "selected", "optionId": "implement" } }
            }))
            .await?;
            continue;
        }
        if frame.get("id").and_then(Value::as_str) == Some("pr1") {
            assert_eq!(frame.pointer("/result/stopReason").and_then(Value::as_str), Some("end_turn"));
            break;
        }
        if frame.pointer("/params/update/sessionUpdate").and_then(Value::as_str) == Some("tool_call")
            && frame.pointer("/params/update/name").and_then(Value::as_str) == Some("propose_plan")
        {
            approved_steps_count = frame
                .pointer("/params/update/rawInput/steps")
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
        updates.push(frame);
    }

    assert_eq!(approved_steps_count, 2, "stringified JSON steps must parse to 2 plan entries");
    let saved = store.load(&sid)?;
    assert_eq!(saved.active_plan.len(), 2);
    assert_eq!(
        saved.active_plan.first().map(|e| e.status.as_str()),
        Some("completed")
    );
    let tool_msgs: Vec<&ChatMessage> = saved.messages.iter().filter(|m| m.role == "tool").collect();
    // 1 propose_plan + 3 update_plan (4th must never execute!)
    assert_eq!(tool_msgs.len(), 4);
    assert!(
        tool_msgs
            .get(1)
            .and_then(|m| m.content.as_deref())
            .is_some_and(|c| c.contains("Step 1 marked `completed` (1/2 completed).")),
        "first update_plan step_index=1 must succeed on stringified propose_plan steps"
    );
    assert!(
        tool_msgs
            .get(2)
            .and_then(|m| m.content.as_deref())
            .is_some_and(|c| c.contains("Do NOT call `update_plan` again")),
        "2nd consecutive update_plan must inject Code-mode anti-loop hint"
    );
    let saw_pause = updates.iter().any(|u| {
        u.pointer("/params/update/sessionUpdate").and_then(Value::as_str)
            == Some("agent_message_chunk")
            && u.pointer("/params/update/content/text")
                .and_then(Value::as_str)
                .is_some_and(|t| t.contains("Paused:"))
    });
    assert!(saw_pause, "3rd consecutive update_plan must pause cleanly");

    mock_handle.abort();
    Ok(())
}

#[tokio::test]
async fn varying_arg_empty_find_files_and_alternating_cycle_loops_pause() -> TestResult {
    // Part A: `find_files` with varying args (`{}`, `{"max_results":30}`, `{"pattern":"*"}`) all returning `(no matching files)`
    let tmp = TempDir::new()?;
    let sess_dir = TempDir::new()?;
    let store = SessionStore::new(sess_dir.path().to_path_buf());
    let state = Arc::new(Mutex::new(MockState {
        models: vec!["sakae-small".to_string()],
        actions: VecDeque::from(vec![
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a1","type":"function","function":{"name":"find_files","arguments":"{}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a2","type":"function","function":{"name":"find_files","arguments":"{\"max_results\":30}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a3","type":"function","function":{"name":"find_files","arguments":"{\"pattern\":\"*\"}"}}]}}]}).to_string(),
            ]),
            MockChatAction::SseChunks(vec![
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a4","type":"function","function":{"name":"find_files","arguments":"{\"max_results\":50}"}}]}}]}).to_string(),
            ]),
        ]),
    }));
    let (base_url, mock_handle) = spawn_mock_omlx(state).await?;
    let mut acp = AcpHarness::start_with_store(base_url, store.clone(), None)?;
    acp.send(&json!({"jsonrpc":"2.0","id":"i1","method":"initialize","params":{"protocolVersion":1}})).await?;
    let _ = acp.read_until_id("i1").await?;
    acp.send(&json!({"jsonrpc":"2.0","id":"n1","method":"session/new","params":{"cwd":tmp.path()}})).await?;
    let (_, new_res) = acp.read_until_id("n1").await?;
    let sid = new_res.pointer("/result/sessionId").and_then(Value::as_str).ok_or("sid")?.to_string();
    acp.send(&json!({"jsonrpc":"2.0","id":"m1","method":"session/set_mode","params":{"sessionId":sid,"modeId":"plan"}})).await?;
    let _ = acp.read_until_id("m1").await?;
    acp.send(&json!({"jsonrpc":"2.0","id":"p1","method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"Build app"}]}})).await?;
    let (updates, _) = acp.read_until_id("p1").await?;
    let saved = store.load(&sid)?;
    assert_eq!(saved.messages.iter().filter(|m| m.role == "tool").count(), 3);
    assert!(updates.iter().any(|u| u.pointer("/params/update/content/text").and_then(Value::as_str).is_some_and(|t| t.contains("Paused: repeated `find_files`"))));
    mock_handle.abort();

    // Part B: alternating 2-step cycle A -> B -> A -> B -> A -> B pauses at 6 tool turns (3 cycles)
    fs::write(tmp.path().join("README.md"), "hello\n")?;
    let sess_dir2 = TempDir::new()?;
    let store2 = SessionStore::new(sess_dir2.path().to_path_buf());
    let mut actions = VecDeque::new();
    for i in 0..5 {
        actions.push_back(MockChatAction::SseChunks(vec![
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("r{i}"),"type":"function","function":{"name":"read_file","arguments":"{\"path\":\"README.md\"}"}}]}}]}).to_string(),
        ]));
        actions.push_back(MockChatAction::SseChunks(vec![
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("f{i}"),"type":"function","function":{"name":"find_files","arguments":"{}"}}]}}]}).to_string(),
        ]));
    }
    let state2 = Arc::new(Mutex::new(MockState { models: vec!["sakae-small".to_string()], actions }));
    let (base_url2, mock_handle2) = spawn_mock_omlx(state2).await?;
    let mut acp2 = AcpHarness::start_with_store(base_url2, store2.clone(), None)?;
    acp2.send(&json!({"jsonrpc":"2.0","id":"i2","method":"initialize","params":{"protocolVersion":1}})).await?;
    let _ = acp2.read_until_id("i2").await?;
    acp2.send(&json!({"jsonrpc":"2.0","id":"n2","method":"session/new","params":{"cwd":tmp.path()}})).await?;
    let (_, new_res2) = acp2.read_until_id("n2").await?;
    let sid2 = new_res2.pointer("/result/sessionId").and_then(Value::as_str).ok_or("sid2")?.to_string();
    acp2.send(&json!({"jsonrpc":"2.0","id":"p2","method":"session/prompt","params":{"sessionId":sid2,"prompt":[{"type":"text","text":"Inspect"}]}})).await?;
    let (updates2, _) = acp2.read_until_id("p2").await?;
    let saved2 = store2.load(&sid2)?;
    assert_eq!(saved2.messages.iter().filter(|m| m.role == "tool").count(), 6);
    assert!(updates2.iter().any(|u| u.pointer("/params/update/content/text").and_then(Value::as_str).is_some_and(|t| t.contains("repeating 2-step tool cycle"))));
    mock_handle2.abort();
    Ok(())
}
