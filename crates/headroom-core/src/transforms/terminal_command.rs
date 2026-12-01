//! Which tool results may get terminal cleanup.
//!
//! [`TerminalCleanup`](super::pipeline::reformats::TerminalCleanup)
//! removes colour codes, and nothing can restore them. That is fine for a
//! build or test run and wrong for a file read, a search hit or a diff,
//! where an escape byte may be the content. The live zone does not know
//! which tool produced a block, so this module recovers it from the
//! request: an Anthropic `tool_result` names its `tool_use_id`, and the
//! matching `tool_use` carries the tool `name` and `input.command`.
//!
//! The rule is an allowlist of (program, subcommand) pairs, kept small on
//! purpose: `cargo build`, `npm test`, `pytest`, ... Anything else (an
//! unknown program or subcommand, `run`/`exec`, a read, search or diff,
//! a subshell, a quoted or computed word, a glob, a `<` redirect, a `make`
//! goal outside the build set) gets no cleanup.
//! A false "no" only leaves colour in place; a false "yes" could change a
//! file's bytes. Python's router calls [`command_allows_cleanup`] through
//! PyO3, so both languages share this one rule; the shared cases live in
//! `tests/fixtures/terminal_cleanup_commands.json`.
//!
//! Size: the live zone runs cleanup at any size, since it has the command.
//! Python's router runs it only on small shell results (`_small_result_fold`):
//! its large path compresses through a content-keyed cache that never sees
//! the command, so above the small-result floor it keeps colour codes.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

/// Tool names of a shell tool whose `input.command` is a shell string.
const SHELL_TOOLS: [&str; 2] = ["Bash", "bash"];

/// Python environment runners: `uv run pytest` is judged as `pytest`.
const RUNNERS: [&str; 4] = ["hatch", "pdm", "poetry", "uv"];

/// `tool_use` ids in `messages` whose result may get terminal cleanup: a
/// shell tool call whose command passes [`command_allows_cleanup`]. An id
/// that more than one `tool_use` carries is left out: its result cannot be
/// tied to one command.
pub fn cleanable_tool_use_ids(messages: &[Value]) -> HashSet<String> {
    let tool_uses: Vec<&Value> = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .collect();
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for id in tool_uses
        .iter()
        .filter_map(|b| b.get("id").and_then(Value::as_str))
    {
        *seen.entry(id).or_default() += 1;
    }
    tool_uses
        .iter()
        .filter(|b| {
            b.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| SHELL_TOOLS.contains(&n))
        })
        .filter(|b| {
            b.pointer("/input/command")
                .and_then(Value::as_str)
                .is_some_and(command_allows_cleanup)
        })
        .filter_map(|b| b.get("id").and_then(Value::as_str))
        .filter(|id| seen.get(id) == Some(&1))
        .map(str::to_string)
        .collect()
}

/// True when every command in `command` is an allowlisted build, test or
/// lint run (after `cd`, env assignments, `time` / `timeout N` and a
/// runner's `run`), and every later pipeline stage only filters its
/// output: `head` / `tail` with a line count, or `grep` / `rg` with plain
/// flags and one pattern, never a file operand.
pub fn command_allows_cleanup(command: &str) -> bool {
    let Some(segments) = split_commands(command) else {
        return false;
    };
    let mut ran_build = false;
    for stages in &segments {
        let words: Vec<&str> = stages[0].split_whitespace().collect();
        match program(&words) {
            Some(("cd", _)) if stages.len() == 1 => {}
            Some((name, args)) if build_run(name, args) => ran_build = true,
            _ => return false,
        }
        let filters_only = stages[1..].iter().all(|stage| {
            let words: Vec<&str> = stage.split_whitespace().collect();
            program(&words).is_some_and(|(name, args)| stdin_filter(name, args))
        });
        if !filters_only {
            return false;
        }
    }
    ran_build
}

/// The allowlisted (program, subcommand) pairs. The subcommand is the
/// first argument that is not a flag (`-x`) or a toolchain (`+nightly`).
fn build_run(program: &str, args: &[&str]) -> bool {
    let mut operands = args
        .iter()
        .copied()
        .filter(|a| !a.starts_with('-') && !a.starts_with('+'));
    let sub = operands.next();
    let one_of = |allowed: &[&str]| sub.is_some_and(|s| allowed.contains(&s));
    match program {
        "cargo" => one_of(&["build", "test", "check", "clippy", "fmt", "bench", "doc"]),
        "npm" | "pnpm" | "yarn" => one_of(&["install", "ci", "test", "build"]),
        "bun" => one_of(&["install", "test"]),
        "go" => one_of(&["build", "test", "vet"]),
        "ruff" => one_of(&["check", "format"]),
        "pip" | "pip3" | "poetry" => one_of(&["install"]),
        "uv" => sub == Some("sync") || (sub == Some("pip") && operands.next() == Some("install")),
        "make" => make_run(args),
        "gradle" | "gradlew" => one_of(&["build", "test", "check", "assemble"]),
        "mvn" => one_of(&["compile", "test", "package", "verify", "install"]),
        "dotnet" => one_of(&["build", "test", "restore"]),
        "swift" => one_of(&["build", "test"]),
        "pytest" | "jest" | "vitest" | "mocha" | "tsc" | "eslint" | "mypy" | "pyright" | "tox"
        | "nox" => true,
        _ => false,
    }
}

/// `make` with no goal or only known build goals, and only flags that take
/// no separate argument. Make runs every goal it is given, so one recipe
/// like `show` in `make test show` could print a file; and a flag such as
/// `-f other.mk` or `-C dir` changes which recipes run, so it declines.
fn make_run(args: &[&str]) -> bool {
    const GOALS: [&str; 5] = ["build", "all", "test", "check", "lint"];
    args.iter().all(|a| match a.strip_prefix('-') {
        Some(flag) => {
            matches!(flag, "k" | "s" | "B" | "-keep-going" | "-silent")
                || flag
                    .strip_prefix('j')
                    .is_some_and(|n| n.is_empty() || is_count(n))
                || flag.strip_prefix("-jobs=").is_some_and(is_count)
        }
        None => GOALS.contains(a),
    })
}

/// A later pipeline stage that reads only its stdin: `head` / `tail`
/// with `-n N` or `-N`, or `grep` / `rg` with plain flags and exactly one
/// pattern. A file operand or any other flag declines.
fn stdin_filter(program: &str, args: &[&str]) -> bool {
    match program {
        "head" | "tail" => match args {
            [] => true,
            [n] => is_count(n.strip_prefix('-').unwrap_or("")),
            ["-n", n] => is_count(n),
            _ => false,
        },
        "grep" | "egrep" | "fgrep" | "rg" => {
            let (flags, operands): (Vec<&str>, Vec<&str>) =
                args.iter().partition(|a| a.starts_with('-'));
            operands.len() == 1
                && flags
                    .iter()
                    .all(|f| f.len() > 1 && f[1..].chars().all(|c| "iviEFwxcnoqs".contains(c)))
        }
        _ => false,
    }
}

fn is_count(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The program a simple command runs and its arguments: past env
/// assignments, `time` / `timeout DURATION`, a runner's `run` and
/// `python -m`, without its directory. `None` for an empty command.
fn program<'a, 'w>(words: &'w [&'a str]) -> Option<(&'a str, &'w [&'a str])> {
    let mut rest = words;
    loop {
        let word = *rest.first()?;
        let name = word.rsplit('/').next().unwrap_or(word);
        rest = match name {
            _ if is_assignment(word) => &rest[1..],
            "time" => &rest[1..],
            "timeout" => rest.get(2..)?,
            _ if RUNNERS.contains(&name) && rest.get(1) == Some(&"run") => &rest[2..],
            "python" | "python3" if rest.get(1) == Some(&"-m") => &rest[2..],
            _ => return Some((name, &rest[1..])),
        };
    }
}

fn is_assignment(word: &str) -> bool {
    word.split_once('=').is_some_and(|(name, _)| {
        !name.is_empty()
            && !name.starts_with(|c: char| c.is_ascii_digit())
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// Split a shell string into commands (on `;`, `&&`, `||`, `&`, newline),
/// each a list of pipeline stages (on `|`, `|&`). `None` when the string
/// holds quotes, escapes, substitutions, subshells, an input redirect, a
/// here-doc or a glob: a quoted separator, a computed program name, a file
/// fed on stdin or a pattern the shell expands into file names (`grep
/// warn*` can run as `grep warning warnings.log`) is not read here, so the
/// caller declines.
fn split_commands(command: &str) -> Option<Vec<Vec<String>>> {
    if command.contains([
        '\'', '"', '\\', '`', '(', ')', '{', '}', '$', '<', '*', '?', '[', ']', '~',
    ]) {
        return None;
    }
    let mut commands = Vec::new();
    let mut stages = Vec::new();
    let mut current = String::new();
    let mut chars = command.chars().peekable();
    let mut prev = ' ';
    while let Some(c) = chars.next() {
        match c {
            ';' | '\n' => end_command(&mut commands, &mut stages, &mut current),
            '&' if chars.peek() == Some(&'&') => {
                chars.next();
                end_command(&mut commands, &mut stages, &mut current);
            }
            // `2>&1`, `&>file`, `>&2` are redirections, not a separator.
            '&' if prev == '>' || chars.peek() == Some(&'>') => current.push(c),
            '&' => end_command(&mut commands, &mut stages, &mut current),
            '|' if chars.peek() == Some(&'|') => {
                chars.next();
                end_command(&mut commands, &mut stages, &mut current);
            }
            '|' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                }
                stages.push(std::mem::take(&mut current));
            }
            c => current.push(c),
        }
        prev = c;
    }
    end_command(&mut commands, &mut stages, &mut current);
    Some(commands)
}

fn end_command(commands: &mut Vec<Vec<String>>, stages: &mut Vec<String>, current: &mut String) {
    stages.push(std::mem::take(current));
    let done = std::mem::take(stages);
    if done.iter().any(|s| !s.trim().is_empty()) {
        commands.push(done);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ids_come_from_shell_tool_uses_only() {
        let messages = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "build", "name": "Bash", "input": {"command": "cargo build"}},
                {"type": "tool_use", "id": "read", "name": "Bash", "input": {"command": "cat a.log"}},
                {"type": "tool_use", "id": "file", "name": "Read", "input": {"file_path": "a.log"}},
                {"type": "tool_use", "id": "other", "name": "run", "input": {"command": "cargo build"}},
            ]}),
        ];
        let ids = cleanable_tool_use_ids(&messages);
        assert_eq!(ids, HashSet::from(["build".to_string()]));
    }

    #[test]
    fn an_id_shared_by_two_tool_uses_is_not_cleanable() {
        let messages = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "cargo build"}},
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.log"}},
            ]}),
        ];
        assert!(cleanable_tool_use_ids(&messages).is_empty());
    }
}
