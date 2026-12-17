#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use forge_acp::acp;
use forge_acp::mcp;
use forge_acp::omlx::OmlxClient;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

const DEFAULT_OMLX_URL: &str = "http://127.0.0.1:8000/v1";

enum CliMode {
    Acp { omlx_url: String },
    Mcp { cwd: PathBuf },
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();

    let mode = match parse_cli() {
        Ok(m) => m,
        Err(msg) => {
            error!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    match mode {
        CliMode::Acp { omlx_url } => {
            let client = match OmlxClient::new(omlx_url) {
                Ok(c) => c,
                Err(e) => {
                    error!("failed to initialize oMLX client: {e}");
                    return ExitCode::FAILURE;
                }
            };
            info!(
                omlx_url = client.base_url(),
                "starting forge-acp stdio server"
            );
            if let Err(e) = acp::run_stdio(client).await {
                error!("ACP stdio loop failed: {e}");
                return ExitCode::FAILURE;
            }
        }
        CliMode::Mcp { cwd } => {
            info!(cwd = %cwd.display(), "starting forge-acp MCP stdio bridge");
            if let Err(e) = mcp::run_mcp_stdio(cwd).await {
                error!("MCP stdio loop failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("forge_acp=info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
}

fn parse_cli() -> Result<CliMode, String> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("mcp") {
        let _ = args.next();
        let mut cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--cwd" => {
                    let Some(val) = args.next() else {
                        return Err("missing value for --cwd".to_string());
                    };
                    cwd = PathBuf::from(val);
                }
                other => {
                    if let Some(val) = other.strip_prefix("--cwd=") {
                        cwd = PathBuf::from(val);
                    } else {
                        return Err(format!("unknown mcp argument `{other}`"));
                    }
                }
            }
        }
        return Ok(CliMode::Mcp { cwd });
    }

    let mut url = std::env::var("OMLX_URL").unwrap_or_else(|_| DEFAULT_OMLX_URL.to_string());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--omlx-url" => {
                let Some(val) = args.next() else {
                    return Err("missing value for --omlx-url".to_string());
                };
                url = val;
            }
            other => {
                if let Some(val) = other.strip_prefix("--omlx-url=") {
                    url = val.to_string();
                } else {
                    return Err(format!("unknown argument `{other}`"));
                }
            }
        }
    }

    Ok(CliMode::Acp { omlx_url: url })
}
