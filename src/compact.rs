use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::session::ChatMessage;

/// Target compaction threshold (~32K tokens), well below oMLX's 40–53K PLE mmap eviction cliff.
pub const COMPACT_THRESHOLD_TOKENS: usize = 32_000;
/// Number of most recent user turns always preserved verbatim.
pub const KEEP_RECENT_TURNS: usize = 4;
/// Fallback schedule of recent assistant+tool rounds kept verbatim during intra-turn compaction.
const INTRA_TURN_KEEP_ROUNDS: [usize; 3] = [8, 4, 2];

const COMPACT_HEADER: &str = "[Compacted Session State]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionReport {
    pub compacted: bool,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub messages_compacted: usize,
}

/// Fast, deterministic token estimate (~4 chars/token + per-message framing overhead).
pub fn estimate_messages_tokens(messages: &[ChatMessage]) -> usize {
    messages.iter().map(estimate_message_tokens).sum()
}

fn estimate_message_tokens(msg: &ChatMessage) -> usize {
    let mut chars = msg.role.len();
    if let Some(ref content) = msg.content {
        chars = chars.saturating_add(content.len());
    }
    if let Some(ref calls) = msg.tool_calls {
        for call in calls {
            chars = chars
                .saturating_add(call.id.len())
                .saturating_add(call.function.name.len())
                .saturating_add(call.function.arguments.len());
        }
    }
    chars.div_ceil(4).saturating_add(8)
}

/// Quietly compacts older turns into a crisp structured state block when
/// `estimate_messages_tokens(messages) > threshold_tokens`, while preserving
/// the base system prompt and the last `keep_recent_turns` user turns verbatim.
pub fn compact_if_needed(
    messages: &mut Vec<ChatMessage>,
    threshold_tokens: usize,
    keep_recent_turns: usize,
) -> CompactionReport {
    let tokens_before = estimate_messages_tokens(messages);
    if tokens_before <= threshold_tokens {
        return CompactionReport {
            compacted: false,
            tokens_before,
            tokens_after: tokens_before,
            messages_compacted: 0,
        };
    }

    let user_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            (m.role == "user"
                && !m
                    .content
                    .as_deref()
                    .is_some_and(|c| c.starts_with("[forge-acp]")))
            .then_some(i)
        })
        .collect();

    let mut total_compacted: usize = 0;

    if user_indices.len() > keep_recent_turns {
        let split_idx_pos = user_indices.len().saturating_sub(keep_recent_turns);
        if let Some(&split_at) = user_indices.get(split_idx_pos)
            && split_at > 1
            && let Some(base_system) = messages.first().cloned()
        {
            let older = messages.get(1..split_at).unwrap_or(&[]);
            let recent = messages.get(split_at..).unwrap_or(&[]).to_vec();
            let summary_block = build_state_block(older);
            total_compacted = total_compacted.saturating_add(older.len());

            let mut next = Vec::with_capacity(recent.len().saturating_add(2));
            next.push(base_system);
            next.push(ChatMessage::system(summary_block));
            next.extend(recent);
            *messages = next;
        }
    }

    // Intra-turn fallback: if a single long autonomous turn (or the remaining recent turns)
    // still exceeds `threshold_tokens`, compact older assistant+tool rounds while preserving
    // the base system prompt, active user prompt(s), and the most recent tool rounds verbatim.
    if estimate_messages_tokens(messages) > threshold_tokens {
        total_compacted = total_compacted.saturating_add(compact_intra_turn_rounds(
            messages,
            threshold_tokens,
        ));
    }

    let tokens_after = estimate_messages_tokens(messages);
    CompactionReport {
        compacted: total_compacted > 0,
        tokens_before,
        tokens_after,
        messages_compacted: total_compacted,
    }
}

fn compact_intra_turn_rounds(messages: &mut Vec<ChatMessage>, threshold_tokens: usize) -> usize {
    let Some(base_system) = messages.first().cloned() else {
        return 0;
    };

    let Some(last_user_idx) = messages.iter().rposition(|m| {
        m.role == "user"
            && !m
                .content
                .as_deref()
                .is_some_and(|c| c.starts_with("[forge-acp]"))
    }) else {
        return 0;
    };

    // Every assistant message after `last_user_idx` starts an atomic tool round (assistant + its tool replies).
    let assistant_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .skip(last_user_idx.saturating_add(1))
        .filter_map(|(i, m)| (m.role == "assistant").then_some(i))
        .collect();

    let mut chosen_cut: Option<usize> = None;
    for keep_rounds in INTRA_TURN_KEEP_ROUNDS {
        if assistant_indices.len() <= keep_rounds {
            continue;
        }
        let Some(&cut) = assistant_indices.get(assistant_indices.len().saturating_sub(keep_rounds))
        else {
            continue;
        };
        if cut <= last_user_idx.saturating_add(1) {
            continue;
        }
        chosen_cut = Some(cut);
        // Check if keeping this many recent rounds brings us under threshold.
        let recent_tokens: usize = messages
            .get(cut..)
            .unwrap_or(&[])
            .iter()
            .map(estimate_message_tokens)
            .sum();
        let header_tokens: usize = messages
            .get(..=last_user_idx)
            .unwrap_or(&[])
            .iter()
            .map(estimate_message_tokens)
            .sum();
        if header_tokens.saturating_add(recent_tokens).saturating_add(512) <= threshold_tokens {
            break;
        }
    }

    let Some(cut) = chosen_cut else {
        return 0;
    };

    let mut older_for_summary: Vec<ChatMessage> = Vec::new();
    let mut preserved_prefix: Vec<ChatMessage> = Vec::new();

    for msg in messages.get(1..=last_user_idx).unwrap_or(&[]) {
        if msg.role == "system"
            && msg
                .content
                .as_deref()
                .is_some_and(|c| c.starts_with(COMPACT_HEADER))
        {
            older_for_summary.push(msg.clone());
        } else {
            if msg.role == "user" {
                // Feed user prompt to state extractor for Goal extraction, while also keeping it verbatim.
                older_for_summary.push(msg.clone());
            }
            preserved_prefix.push(msg.clone());
        }
    }

    let older_rounds = messages.get(last_user_idx.saturating_add(1)..cut).unwrap_or(&[]);
    if older_rounds.is_empty() {
        return 0;
    }
    older_for_summary.extend_from_slice(older_rounds);

    let summary_block = build_state_block(&older_for_summary);
    let compacted_count = older_rounds.len();
    let recent_tail = messages.get(cut..).unwrap_or(&[]).to_vec();

    let mut next = Vec::with_capacity(preserved_prefix.len() + recent_tail.len() + 2);
    next.push(base_system);
    next.push(ChatMessage::system(summary_block));
    next.extend(preserved_prefix);
    next.extend(recent_tail);

    *messages = next;
    compacted_count
}

#[derive(Default)]
struct ExtractedState {
    goal: Option<String>,
    read_files: BTreeSet<String>,
    modified_files: BTreeSet<String>,
    checks: Vec<String>,
    turn_notes: Vec<String>,
}

fn build_state_block(older: &[ChatMessage]) -> String {
    let mut state = ExtractedState::default();
    let mut cmd_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut write_by_id: BTreeMap<String, String> = BTreeMap::new();

    for msg in older {
        if msg.role == "system"
            && let Some(ref content) = msg.content
            && content.starts_with(COMPACT_HEADER)
        {
            merge_previous_state(content, &mut state);
            continue;
        }

        if msg.role == "user"
            && let Some(ref content) = msg.content
        {
            if content.starts_with("[forge-acp]") {
                continue;
            }
            let snippet = compact_line(content, 160);
            if state.goal.is_none() && !snippet.is_empty() {
                state.goal = Some(snippet.clone());
            }
            if !snippet.is_empty() {
                state.turn_notes.push(format!("User: {snippet}"));
            }
        }

        if msg.role == "assistant" {
            if let Some(ref calls) = msg.tool_calls {
                for call in calls {
                    let args: Value =
                        serde_json::from_str(&call.function.arguments).unwrap_or(Value::Null);
                    match call.function.name.as_str() {
                        "read_file" => {
                            if let Some(p) = args.get("path").and_then(Value::as_str) {
                                state.read_files.insert(p.to_string());
                            }
                        }
                        "edit_file" | "write_file" => {
                            if let Some(p) = args.get("path").and_then(Value::as_str) {
                                state.read_files.insert(p.to_string());
                                write_by_id.insert(call.id.clone(), p.to_string());
                            }
                        }
                        "run_command" => {
                            if let Some(cmd) = args.get("command").and_then(Value::as_str) {
                                cmd_by_id.insert(call.id.clone(), compact_line(cmd, 80));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Some(ref content) = msg.content {
                let snippet = compact_line(content, 160);
                if !snippet.is_empty() {
                    state.turn_notes.push(format!("Assistant: {snippet}"));
                }
            }
        }

        if msg.role == "tool"
            && let Some(ref tc_id) = msg.tool_call_id
            && let Some(ref content) = msg.content
        {
            if let Some(cmd) = cmd_by_id.get(tc_id) {
                let status = if content.contains("exit_code: 0") {
                    "PASS"
                } else {
                    "FAIL"
                };
                state.checks.push(format!("[{status}] `{cmd}`"));
            }
            if let Some(path) = write_by_id.get(tc_id)
                && !is_failed_write_output(content)
            {
                state.modified_files.insert(path.clone());
            }
        }
    }

    let mut out = String::new();
    out.push_str(COMPACT_HEADER);
    out.push('\n');
    out.push_str(&format!(
        "- Goal: {}\n",
        state
            .goal
            .as_deref()
            .unwrap_or("Continue active workspace task")
    ));

    if state.read_files.is_empty() {
        out.push_str("- Touched Files: none\n");
    } else {
        let joined: Vec<&str> = state.read_files.iter().map(String::as_str).collect();
        out.push_str(&format!("- Touched Files: {}\n", joined.join(", ")));
    }

    if state.modified_files.is_empty() {
        out.push_str("- Modified Files: none\n");
    } else {
        let joined: Vec<&str> = state.modified_files.iter().map(String::as_str).collect();
        out.push_str(&format!("- Modified Files: {}\n", joined.join(", ")));
    }

    if state.checks.is_empty() {
        out.push_str("- Checks: none\n");
    } else {
        let keep_start = state.checks.len().saturating_sub(12);
        let recent_checks = state.checks.get(keep_start..).unwrap_or(&[]);
        out.push_str(&format!("- Checks: {}\n", recent_checks.join("; ")));
    }

    if !state.turn_notes.is_empty() {
        out.push_str("- Earlier Summary:\n");
        let keep_start = state.turn_notes.len().saturating_sub(8);
        for note in state.turn_notes.get(keep_start..).unwrap_or(&[]) {
            out.push_str(&format!("  - {note}\n"));
        }
    }

    out.push_str("- Next Step: Continue seamlessly from the verbatim recent turns below.");
    out
}

fn merge_previous_state(prev: &str, state: &mut ExtractedState) {
    for line in prev.lines() {
        if let Some(goal) = line.strip_prefix("- Goal: ")
            && state.goal.is_none()
            && !goal.is_empty()
        {
            state.goal = Some(goal.to_string());
        } else if let Some(files) = line.strip_prefix("- Touched Files: ")
            && files != "none"
        {
            for f in files.split(", ") {
                if !f.is_empty() {
                    state.read_files.insert(f.to_string());
                }
            }
        } else if let Some(files) = line.strip_prefix("- Modified Files: ")
            && files != "none"
        {
            for f in files.split(", ") {
                if !f.is_empty() {
                    state.modified_files.insert(f.to_string());
                    state.read_files.insert(f.to_string());
                }
            }
        } else if let Some(checks) = line.strip_prefix("- Checks: ")
            && checks != "none"
        {
            for c in checks.split("; ") {
                if !c.is_empty() {
                    state.checks.push(c.to_string());
                }
            }
        }
    }
}

fn is_failed_write_output(output: &str) -> bool {
    let trimmed = output.trim_start();
    trimmed.starts_with("blocked:")
        || trimmed.starts_with("STACK_LOCK:")
        || trimmed.starts_with("failed to ")
        || trimmed.starts_with("missing required")
        || trimmed.starts_with("`search`")
        || trimmed.starts_with("path ")
        || trimmed.starts_with("invalid workspace")
}

fn compact_line(text: &str, max_chars: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = collapsed.chars().take(max_chars).collect();
    if collapsed.chars().count() > max_chars {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{AssistantToolCall, ToolCallFunction};

    #[test]
    fn single_turn_long_tool_loop_compacts_without_orphaning_tool_messages() {
        let mut messages = vec![
            ChatMessage::system("BASE SYSTEM PROMPT".to_string()),
            ChatMessage::user("Build Aegis Dispatch SvelteKit 3.4 app".to_string()),
        ];

        // Simulate 30 autonomous tool rounds inside a single user turn (> 45K tokens total).
        let big_output = "x".repeat(6_000);
        for i in 0..30 {
            let call_id = format!("call_{i}");
            messages.push(ChatMessage::assistant(
                Some(format!("Step {i} editing file")),
                Some(vec![AssistantToolCall {
                    id: call_id.clone(),
                    kind: "function".to_string(),
                    function: ToolCallFunction {
                        name: "write_file".to_string(),
                        arguments: format!("{{\"path\":\"src/file_{i}.ts\"}}"),
                    },
                }]),
            ));
            messages.push(ChatMessage::tool(
                call_id,
                format!("wrote 6000 bytes to src/file_{i}.ts\n{big_output}"),
            ));
        }

        let before = estimate_messages_tokens(&messages);
        assert!(before > COMPACT_THRESHOLD_TOKENS);

        let report = compact_if_needed(&mut messages, COMPACT_THRESHOLD_TOKENS, KEEP_RECENT_TURNS);
        assert!(report.compacted, "single-turn tool loop must compact");
        assert!(
            report.tokens_after < report.tokens_before,
            "tokens must shrink: before={} after={}",
            report.tokens_before,
            report.tokens_after
        );
        assert!(
            report.tokens_after <= COMPACT_THRESHOLD_TOKENS,
            "tokens_after={} must be <= threshold {}",
            report.tokens_after,
            COMPACT_THRESHOLD_TOKENS
        );

        // Verify structure: base system, compacted state, verbatim user prompt, then assistant+tool pairs.
        assert_eq!(messages.first().map(|m| m.role.as_str()), Some("system"));
        assert_eq!(
            messages.first().and_then(|m| m.content.as_deref()),
            Some("BASE SYSTEM PROMPT")
        );
        assert_eq!(messages.get(1).map(|m| m.role.as_str()), Some("system"));
        let summary = messages
            .get(1)
            .and_then(|m| m.content.as_deref())
            .unwrap_or("");
        assert!(summary.starts_with(COMPACT_HEADER));
        assert!(summary.contains("src/file_0.ts"));
        assert_eq!(messages.get(2).map(|m| m.role.as_str()), Some("user"));
        assert_eq!(
            messages.get(2).and_then(|m| m.content.as_deref()),
            Some("Build Aegis Dispatch SvelteKit 3.4 app")
        );
        assert_eq!(messages.get(3).map(|m| m.role.as_str()), Some("assistant"));

        // Zero orphaned tool messages: every `tool` must follow an `assistant` with matching tool_call_id.
        let mut active_ids = BTreeSet::new();
        for msg in messages.get(3..).unwrap_or(&[]) {
            match msg.role.as_str() {
                "assistant" => {
                    active_ids.clear();
                    if let Some(ref calls) = msg.tool_calls {
                        for c in calls {
                            active_ids.insert(c.id.clone());
                        }
                    }
                }
                "tool" => {
                    let tid = msg.tool_call_id.as_deref().unwrap_or("");
                    assert!(
                        active_ids.contains(tid),
                        "orphaned tool message for id {tid}"
                    );
                }
                _ => {}
            }
        }
    }
}
