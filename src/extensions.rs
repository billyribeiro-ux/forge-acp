use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_util::sync::CancellationToken;

use crate::tools::ToolOutcome;

const MAX_EXT_OUTPUT_BYTES: usize = 64 * 1024;
static PROFILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// 4A: Runs native `css-seo-engine` (`css-type-verify`, `seo-verify`, `audit-diff`)
/// directly without shell interpolation.
pub async fn run_css_seo_engine(
    cwd: &Path,
    args: &Value,
    title: String,
    cancel: CancellationToken,
) -> ToolOutcome {
    let Some(subcommand) = args.get("subcommand").and_then(Value::as_str) else {
        return err_ext(
            title,
            "missing required parameter `subcommand` (expected `css-type-verify`, `seo-verify`, or `audit-diff`)",
        );
    };

    if !matches!(subcommand, "css-type-verify" | "seo-verify" | "audit-diff") {
        return err_ext(
            title,
            format!(
                "invalid subcommand `{subcommand}` (expected `css-type-verify`, `seo-verify`, or `audit-diff`)"
            ),
        );
    }

    let cli_args: Vec<String> = args
        .get("args")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(120)
        .clamp(5, 300);

    let mut cmd = if let Some(script_path) = resolve_css_seo_script(subcommand) {
        let mut c = Command::new("node");
        c.arg(script_path);
        c
    } else {
        Command::new(subcommand)
    };

    cmd.args(&cli_args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return err_ext(
                title,
                format!("failed to launch css-seo-engine `{subcommand}`: {e}"),
            );
        }
    };

    let pid = child.id();
    let stdout_task = child.stdout.take().map(spawn_bounded_reader);
    let stderr_task = child.stderr.take().map(spawn_bounded_reader);

    let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs));
    tokio::pin!(timeout);

    enum OutcomeState {
        Exited(std::io::Result<std::process::ExitStatus>),
        TimedOut,
        Cancelled,
    }

    let state = tokio::select! {
        biased;
        () = cancel.cancelled() => OutcomeState::Cancelled,
        () = &mut timeout => OutcomeState::TimedOut,
        status = child.wait() => OutcomeState::Exited(status),
    };

    match state {
        OutcomeState::Cancelled => {
            kill_tree(pid, &mut child).await;
            if let Some(t) = stdout_task {
                t.abort();
            }
            if let Some(t) = stderr_task {
                t.abort();
            }
            ToolOutcome {
                ok: false,
                title,
                kind: "execute",
                output: "css_seo_engine cancelled".to_string(),
                locations: Vec::new(),
                diff: None,
                cancelled: true,
            }
        }
        OutcomeState::TimedOut => {
            kill_tree(pid, &mut child).await;
            if let Some(t) = stdout_task {
                t.abort();
            }
            if let Some(t) = stderr_task {
                t.abort();
            }
            err_ext(
                title,
                format!("css_seo_engine `{subcommand}` timed out after {timeout_secs}s"),
            )
        }
        OutcomeState::Exited(status_res) => {
            let stdout = match stdout_task {
                Some(t) => t.await.unwrap_or_default(),
                None => String::new(),
            };
            let stderr = match stderr_task {
                Some(t) => t.await.unwrap_or_default(),
                None => String::new(),
            };
            let exit_code = status_res.ok().and_then(|s| s.code()).unwrap_or(-1);
            let mut output = format!("exit_code: {exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}");
            if exit_code != 0 && stderr.contains("No running local dev/preview server") {
                output.push_str(
                    "\nHint: No live dev server is required for a static UI/UX or code review. Proceed by inspecting the actual source files with `find_files` and `read_file` (or re-run with `args: [\"--start-server\"]` if a live DOM check is needed).",
                );
            }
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

/// 4B: Headless Chrome DevTools Protocol (CDP) verifier.
/// Navigates to an HTTP/HTTPS URL, checks console/runtime errors, horizontal overflow,
/// viewport dimensions, title, and visible body text.
pub async fn run_verify_browser(
    args: &Value,
    title: String,
    cancel: CancellationToken,
) -> ToolOutcome {
    let Some(url) = args.get("url").and_then(Value::as_str) else {
        return err_ext(title, "missing required parameter `url`");
    };
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return err_ext(
            title,
            "invalid `url`: only http:// and https:// URLs are allowed",
        );
    }

    let wait_ms = args
        .get("wait_ms")
        .and_then(Value::as_u64)
        .unwrap_or(800)
        .clamp(0, 15_000);
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(30)
        .clamp(5, 120);
    let (width, height) = parse_viewport(args.get("viewport").and_then(Value::as_str));

    let Some(chrome_bin) = find_chrome_binary() else {
        return err_ext(
            title,
            "Chrome/Chromium binary not found (set FORGE_ACP_CHROME or install Google Chrome)",
        );
    };

    let Ok(port) = pick_free_port() else {
        return err_ext(title, "failed to allocate local CDP port");
    };

    let seq = PROFILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let profile_dir =
        std::env::temp_dir().join(format!("forge-acp-cdp-{}-{seq}", std::process::id()));

    let mut child = match Command::new(&chrome_bin)
        .arg("--headless=new")
        .arg("--disable-gpu")
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg("--disable-background-networking")
        .arg(format!("--remote-debugging-port={port}"))
        .arg(format!("--window-size={width},{height}"))
        .arg(format!("--user-data-dir={}", profile_dir.display()))
        .arg("about:blank")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return err_ext(title, format!("failed to launch headless Chrome: {e}")),
    };

    let pid = child.id();
    let run_fut = run_cdp_session(port, url, width, height, wait_ms);
    let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs));
    tokio::pin!(timeout);

    let outcome = tokio::select! {
        biased;
        () = cancel.cancelled() => ToolOutcome {
            ok: false,
            title,
            kind: "execute",
            output: "verify_browser cancelled".to_string(),
            locations: Vec::new(),
            diff: None,
            cancelled: true,
        },
        () = &mut timeout => err_ext(title, format!("verify_browser timed out after {timeout_secs}s")),
        res = run_fut => match res {
            Ok(report) => ToolOutcome {
                ok: report.console_errors.is_empty() && report.exceptions.is_empty(),
                title,
                kind: "execute",
                output: format_cdp_report(&report),
                locations: Vec::new(),
                diff: None,
                cancelled: false,
            },
            Err(msg) => err_ext(title, msg),
        },
    };

    kill_tree(pid, &mut child).await;
    let _ = std::fs::remove_dir_all(&profile_dir);
    outcome
}

struct CdpReport {
    url: String,
    title: String,
    viewport_width: u32,
    viewport_height: u32,
    scroll_width: u64,
    horizontal_overflow: bool,
    element_count: u64,
    console_errors: Vec<String>,
    exceptions: Vec<String>,
    text_preview: String,
}

async fn run_cdp_session(
    port: u16,
    url: &str,
    width: u32,
    height: u32,
    wait_ms: u64,
) -> Result<CdpReport, String> {
    let http = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| format!("failed to build CDP HTTP client: {e}"))?;

    let ws_url = wait_for_cdp_page_ws(&http, port).await?;
    let (mut ws, _) = connect_async(&ws_url)
        .await
        .map_err(|e| format!("CDP WebSocket connect failed: {e}"))?;

    let mut next_id = 1_u64;
    let mut console_errors = Vec::new();
    let mut exceptions = Vec::new();

    send_cdp(
        &mut ws,
        &mut next_id,
        "Page.enable",
        json!({}),
        &mut console_errors,
        &mut exceptions,
    )
    .await?;
    send_cdp(
        &mut ws,
        &mut next_id,
        "Runtime.enable",
        json!({}),
        &mut console_errors,
        &mut exceptions,
    )
    .await?;
    send_cdp(
        &mut ws,
        &mut next_id,
        "Emulation.setDeviceMetricsOverride",
        json!({
            "width": width,
            "height": height,
            "deviceScaleFactor": 1,
            "mobile": width <= 480
        }),
        &mut console_errors,
        &mut exceptions,
    )
    .await?;
    let nav_res = send_cdp(
        &mut ws,
        &mut next_id,
        "Page.navigate",
        json!({ "url": url }),
        &mut console_errors,
        &mut exceptions,
    )
    .await?;
    if let Some(err_text) = nav_res
        .pointer("/result/errorText")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Err(format!(
            "navigation to `{url}` failed: {err_text} (is the server running?)"
        ));
    }

    if wait_ms > 0 {
        let deadline = tokio::time::Instant::now() + Duration::from_millis(wait_ms);
        while tokio::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            match tokio::time::timeout(remaining, ws.next()).await {
                Ok(Some(Ok(Message::Text(txt)))) => {
                    collect_cdp_event(&txt, &mut console_errors, &mut exceptions);
                }
                Ok(Some(Ok(Message::Close(_)))) | Ok(None) | Ok(Some(Err(_))) | Err(_) => break,
                Ok(Some(Ok(_))) => continue,
            }
        }
    }

    let eval_expr = r#"(() => ({
        title: document.title || "",
        scrollWidth: document.documentElement ? document.documentElement.scrollWidth : 0,
        innerWidth: window.innerWidth || 0,
        elementCount: document.querySelectorAll("*").length,
        textPreview: (document.body && document.body.innerText ? document.body.innerText : "").trim().slice(0, 500)
    }))()"#;

    let eval_res = send_cdp(
        &mut ws,
        &mut next_id,
        "Runtime.evaluate",
        json!({
            "expression": eval_expr,
            "returnByValue": true
        }),
        &mut console_errors,
        &mut exceptions,
    )
    .await?;

    let val = eval_res
        .pointer("/result/result/value")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let page_title = val
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let scroll_width = val.get("scrollWidth").and_then(Value::as_u64).unwrap_or(0);
    let inner_width = val
        .get("innerWidth")
        .and_then(Value::as_u64)
        .unwrap_or(u64::from(width));
    let element_count = val.get("elementCount").and_then(Value::as_u64).unwrap_or(0);
    let text_preview = val
        .get("textPreview")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    Ok(CdpReport {
        url: url.to_string(),
        title: page_title,
        viewport_width: width,
        viewport_height: height,
        scroll_width,
        horizontal_overflow: scroll_width > inner_width,
        element_count,
        console_errors,
        exceptions,
        text_preview,
    })
}

async fn wait_for_cdp_page_ws(http: &reqwest::Client, port: u16) -> Result<String, String> {
    let endpoint = format!("http://127.0.0.1:{port}/json/list");
    for _ in 0..100 {
        if let Ok(resp) = http.get(&endpoint).send().await
            && let Ok(targets) = resp.json::<Vec<Value>>().await
        {
            for target in targets {
                if target.get("type").and_then(Value::as_str) == Some("page")
                    && let Some(ws) = target.get("webSocketDebuggerUrl").and_then(Value::as_str)
                {
                    return Ok(ws.to_string());
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err(format!(
        "headless Chrome CDP did not respond on port {port}"
    ))
}

async fn send_cdp<S>(
    ws: &mut S,
    next_id: &mut u64,
    method: &str,
    params: Value,
    console_errors: &mut Vec<String>,
    exceptions: &mut Vec<String>,
) -> Result<Value, String>
where
    S: futures_util::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
        + futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin,
{
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    let payload = json!({ "id": id, "method": method, "params": params }).to_string();
    ws.send(Message::Text(payload.into()))
        .await
        .map_err(|e| format!("CDP send `{method}` failed: {e}"))?;

    while let Some(msg) = ws.next().await {
        let msg = msg.map_err(|e| format!("CDP read `{method}` failed: {e}"))?;
        let Message::Text(txt) = msg else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        if val.get("id").and_then(Value::as_u64) == Some(id) {
            return Ok(val);
        }
        collect_cdp_event(&txt, console_errors, exceptions);
    }

    Err(format!("CDP connection closed while awaiting `{method}`"))
}

fn collect_cdp_event(raw: &str, console_errors: &mut Vec<String>, exceptions: &mut Vec<String>) {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    match val.get("method").and_then(Value::as_str) {
        Some("Runtime.consoleAPICalled") => {
            if val.pointer("/params/type").and_then(Value::as_str) == Some("error") {
                let text = val
                    .pointer("/params/args/0/value")
                    .or_else(|| val.pointer("/params/args/0/description"))
                    .and_then(Value::as_str)
                    .unwrap_or("console.error")
                    .to_string();
                console_errors.push(text);
            }
        }
        Some("Runtime.exceptionThrown") => {
            let text = val
                .pointer("/params/exceptionDetails/exception/description")
                .or_else(|| val.pointer("/params/exceptionDetails/text"))
                .and_then(Value::as_str)
                .unwrap_or("uncaught exception")
                .to_string();
            exceptions.push(text);
        }
        _ => {}
    }
}

fn format_cdp_report(r: &CdpReport) -> String {
    format!(
        "url: {}\ntitle: {}\nviewport: {}x{}\nscroll_width: {}\nhorizontal_overflow: {}\nelement_count: {}\nconsole_errors: {}\nexceptions: {}\ntext_preview:\n{}",
        r.url,
        r.title,
        r.viewport_width,
        r.viewport_height,
        r.scroll_width,
        r.horizontal_overflow,
        r.element_count,
        if r.console_errors.is_empty() {
            "0".to_string()
        } else {
            r.console_errors.join(" | ")
        },
        if r.exceptions.is_empty() {
            "0".to_string()
        } else {
            r.exceptions.join(" | ")
        },
        r.text_preview
    )
}

fn resolve_css_seo_script(subcommand: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("CSS_SEO_ENGINE_DIR") {
        let candidate = PathBuf::from(dir)
            .join("dist")
            .join("cli")
            .join("bin")
            .join(format!("{subcommand}.js"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let candidate = PathBuf::from(home)
            .join("css-seo-engine")
            .join("dist")
            .join("cli")
            .join("bin")
            .join(format!("{subcommand}.js"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_chrome_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("FORGE_ACP_CHROME") {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Some(p);
        }
    }
    const CANDIDATES: &[&str] = &[
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ];
    for c in CANDIDATES {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn parse_viewport(raw: Option<&str>) -> (u32, u32) {
    match raw.map(str::trim) {
        Some("mobile") => (390, 844),
        Some("tablet") => (768, 1024),
        Some("desktop") | None => (1440, 900),
        Some(other) => {
            let mut parts = other.split('x');
            let w = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1440)
                .clamp(320, 3840);
            let h = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(900)
                .clamp(320, 2160);
            (w, h)
        }
    }
}

fn pick_free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn err_ext(title: String, msg: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        ok: false,
        title,
        kind: "execute",
        output: msg.into(),
        locations: Vec::new(),
        diff: None,
        cancelled: false,
    }
}

fn spawn_bounded_reader<R>(mut reader: R) -> tokio::task::JoinHandle<String>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut buf = Vec::new();
        let mut chunk = [0_u8; 4096];
        let mut truncated = false;
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let remaining = MAX_EXT_OUTPUT_BYTES.saturating_sub(buf.len());
                    if remaining == 0 {
                        truncated = true;
                        continue;
                    }
                    let take = n.min(remaining);
                    if let Some(slice) = chunk.get(..take) {
                        buf.extend_from_slice(slice);
                    }
                    if take < n {
                        truncated = true;
                    }
                }
            }
        }
        let mut out = String::from_utf8_lossy(&buf).to_string();
        if truncated {
            out.push_str("\n[output truncated]");
        }
        out
    })
}

async fn kill_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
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
