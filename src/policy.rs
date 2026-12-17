use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("invalid workspace root `{0}`: {1}")]
    InvalidRoot(PathBuf, std::io::Error),
    #[error("path cannot be empty or contain NUL bytes")]
    InvalidPath,
    #[error("path `{0}` escapes workspace root")]
    OutsideWorkspace(String),
    #[error("path `{0}` does not exist: {1}")]
    NotFound(String, std::io::Error),
}

/// Resolves `raw` relative to `root` (or validates an absolute path) and
/// guarantees the canonical target stays strictly inside `root`.
///
/// ```
/// use forge_acp::policy::is_read_only_prompt;
/// assert!(is_read_only_prompt("Read TODO.md"));
/// assert!(!is_read_only_prompt("Edit TODO.md and add a task"));
/// ```
pub fn resolve_workspace_path(
    root: &Path,
    raw: &str,
    must_exist: bool,
) -> Result<PathBuf, PolicyError> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(PolicyError::InvalidPath);
    }

    let canonical_root =
        fs::canonicalize(root).map_err(|e| PolicyError::InvalidRoot(root.to_path_buf(), e))?;

    let raw_path = Path::new(raw);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        canonical_root.join(raw_path)
    };

    if must_exist {
        let canonical =
            fs::canonicalize(&candidate).map_err(|e| PolicyError::NotFound(raw.to_string(), e))?;
        if !canonical.starts_with(&canonical_root) {
            return Err(PolicyError::OutsideWorkspace(raw.to_string()));
        }
        return Ok(canonical);
    }

    if candidate.exists() {
        let canonical =
            fs::canonicalize(&candidate).map_err(|e| PolicyError::NotFound(raw.to_string(), e))?;
        if !canonical.starts_with(&canonical_root) {
            return Err(PolicyError::OutsideWorkspace(raw.to_string()));
        }
        return Ok(canonical);
    }

    // Walk up until we find an existing ancestor, rejecting any `..` in the missing suffix.
    let mut missing: Vec<OsString> = Vec::new();
    let mut cursor = candidate.as_path();

    while !cursor.exists() {
        let Some(name) = cursor.file_name() else {
            return Err(PolicyError::OutsideWorkspace(raw.to_string()));
        };
        missing.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return Err(PolicyError::OutsideWorkspace(raw.to_string()));
        };
        cursor = parent;
    }

    // Also reject any raw `..` segments that could escape before canonicalization.
    for comp in raw_path.components() {
        if matches!(comp, Component::ParentDir) {
            // Re-verify using lexical resolution on the existing ancestor below.
            let ancestor =
                fs::canonicalize(cursor).map_err(|e| PolicyError::NotFound(raw.to_string(), e))?;
            if !ancestor.starts_with(&canonical_root) {
                return Err(PolicyError::OutsideWorkspace(raw.to_string()));
            }
        }
    }

    let mut resolved =
        fs::canonicalize(cursor).map_err(|e| PolicyError::NotFound(raw.to_string(), e))?;
    if !resolved.starts_with(&canonical_root) {
        return Err(PolicyError::OutsideWorkspace(raw.to_string()));
    }

    for segment in missing.into_iter().rev() {
        if segment == ".." || segment == "." {
            return Err(PolicyError::OutsideWorkspace(raw.to_string()));
        }
        resolved.push(segment);
    }

    if !resolved.starts_with(&canonical_root) {
        return Err(PolicyError::OutsideWorkspace(raw.to_string()));
    }

    Ok(resolved)
}

/// Returns `true` when the user prompt expresses a pure read-only request
/// (e.g. "Read TODO.md", "Inspect src/main.rs") with no mutation intent.
pub fn is_read_only_prompt(prompt: &str) -> bool {
    const MUTATION_VERBS: &[&str] = &[
        "add",
        "apply",
        "build",
        "bump",
        "change",
        "clean",
        "clone",
        "commit",
        "configure",
        "convert",
        "copy",
        "cp",
        "create",
        "delete",
        "deploy",
        "download",
        "edit",
        "execute",
        "export",
        "fetch",
        "fix",
        "format",
        "generate",
        "implement",
        "import",
        "init",
        "install",
        "lint",
        "make",
        "migrate",
        "modify",
        "move",
        "patch",
        "pull",
        "push",
        "refactor",
        "remove",
        "rename",
        "replace",
        "rewrite",
        "run",
        "save",
        "scaffold",
        "setup",
        "start",
        "sync",
        "test",
        "update",
        "upgrade",
        "write",
    ];
    const STRICT_READ_STARTERS: &[&str] = &[
        "cat",
        "describe",
        "explain",
        "inspect",
        "list",
        "print",
        "read",
        "review",
        "show",
        "summarize",
        "view",
        "what",
        "where",
        "which",
        "who",
        "why",
    ];

    let lower = prompt.to_lowercase();
    let explicit_no_edit = lower.contains("read-only")
        || lower.contains("read only")
        || lower.contains("do not edit")
        || lower.contains("don't edit")
        || lower.contains("do not modify")
        || lower.contains("don't modify")
        || lower.contains("without editing")
        || lower.contains("no edits");

    let words: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();

    if words.is_empty() {
        return false;
    }

    if explicit_no_edit {
        return true;
    }

    let has_mutation = words.iter().any(|w| MUTATION_VERBS.contains(&w.as_str()));
    if has_mutation {
        return false;
    }

    let first = words.first().map(String::as_str).unwrap_or("");
    let second = words.get(1).map(String::as_str).unwrap_or("");
    STRICT_READ_STARTERS.contains(&first)
        || (first == "please" && STRICT_READ_STARTERS.contains(&second))
}

/// Returns `true` if invoking `tool_name` can mutate disk or execute commands.
pub fn is_mutating_tool(tool_name: &str) -> bool {
    matches!(tool_name, "edit_file" | "write_file" | "run_command")
}

/// Returns `true` if a shell command is potentially mutating or uses shell
/// metacharacters (`>`, `|`, `;`, `&&`, `||`, `$(`, backticks) and therefore
/// must be mechanically blocked in `Plan` mode.
pub fn is_mutating_command(command: &str) -> bool {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return true;
    }

    // Reject shell redirection, pipelines, command chaining, and command substitution.
    const FORBIDDEN_METACHARS: &[&str] = &[">", "<", "|", ";", "&&", "||", "`", "$(", "\n"];
    if FORBIDDEN_METACHARS.iter().any(|m| trimmed.contains(m)) {
        return true;
    }

    let mut tokens = trimmed.split_whitespace();
    let Some(first) = tokens.next() else {
        return true;
    };

    match first {
        "ls" | "pwd" | "cat" | "head" | "tail" | "wc" | "rg" | "grep" | "which" | "tree" => false,
        "git" => match tokens.next() {
            Some("status" | "diff" | "log" | "show" | "rev-parse") => false,
            Some("branch") => {
                // Allow only read-only `git branch` invocations (no creation/deletion/rename).
                !tokens.all(|arg| {
                    matches!(
                        arg,
                        "-l" | "--list"
                            | "-a"
                            | "--all"
                            | "-r"
                            | "--remotes"
                            | "--show-current"
                            | "-v"
                            | "-vv"
                            | "--verbose"
                    )
                })
            }
            _ => true,
        },
        "cargo" => matches!(tokens.next(), Some("check" | "tree" | "metadata"))
            .then_some(false)
            .unwrap_or(true),
        _ => true,
    }
}
