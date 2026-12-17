use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::session::AgentMode;
use crate::tools::{execute_tool, tool_definitions};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

pub async fn run_mcp_stdio(cwd: PathBuf) -> std::io::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_mcp_io(stdin, stdout, cwd).await
}

pub async fn run_mcp_io<R, W>(mut reader: R, mut writer: W, cwd: PathBuf) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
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
                warn!("ignoring malformed MCP JSON-RPC frame: {e}");
                continue;
            }
        };

        let Some(method) = frame.get("method").and_then(Value::as_str) else {
            continue;
        };
        let id = frame.get("id").cloned();
        let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));
        debug!("MCP IN method={method}");

        let response = match method {
            "initialize" => id.map(|req_id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": "forge-acp",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                })
            }),
            "notifications/initialized" => None,
            "ping" => id.map(|req_id| json!({ "jsonrpc": "2.0", "id": req_id, "result": {} })),
            "tools/list" => id.map(|req_id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": mcp_tool_list()
                    }
                })
            }),
            "tools/call" => match id {
                Some(req_id) => Some(handle_tool_call(req_id, &params, &cwd).await),
                None => None,
            },
            other => id.map(|req_id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": format!("method not found: {other}")
                    }
                })
            }),
        };

        if let Some(resp) = response
            && let Ok(mut encoded) = serde_json::to_string(&resp)
        {
            encoded.push('\n');
            writer.write_all(encoded.as_bytes()).await?;
            writer.flush().await?;
        }
    }

    Ok(())
}

fn mcp_tool_list() -> Vec<Value> {
    tool_definitions()
        .into_iter()
        .filter_map(|def| {
            let func = def.get("function")?;
            let name = func.get("name")?.as_str()?;
            // `propose_plan` and `update_plan` drive ACP UI widgets and are ACP-only.
            if matches!(name, "propose_plan" | "update_plan") {
                return None;
            }
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let input_schema = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object" }));
            Some(json!({
                "name": name,
                "description": description,
                "inputSchema": input_schema
            }))
        })
        .collect()
}

async fn handle_tool_call(req_id: Value, params: &Value, cwd: &Path) -> Value {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": -32602, "message": "missing tool `name`" }
        });
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let outcome = execute_tool(
        cwd,
        name,
        &args,
        AgentMode::Code,
        false,
        CancellationToken::new(),
    )
    .await;

    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [
                { "type": "text", "text": outcome.output }
            ],
            "isError": !outcome.ok
        }
    })
}
