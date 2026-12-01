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
//! The rule is an allowlist, kept small on purpose: the shell tool
//! (`Bash` / `bash`) running known build, test, lint or package programs.
//! Anything else (an unknown program, a read, search or diff, a subshell,
//! a quoted or computed program name) gets no cleanup. A false "no" only
//! leaves colour in place; a false "yes" could change a file's bytes.

use std::collections::HashSet;

use serde_json::Value;

/// Tool names of a shell tool whose `input.command` is a shell string.
const SHELL_TOOLS: [&str; 2] = ["Bash", "bash"];

/// Programs whose output is a build, test, lint or package log, never a
/// file's bytes.
const BUILD_PROGRAMS: &[&str] = &[
    "bazel",
    "black",
    "bun",
    "bundle",
    "cargo",
    "clang",
    "clang++",
    "cmake",
    "composer",
    "ctest",
    "dart",
    "docker",
    "dotnet",
    "eslint",
    "flutter",
    "g++",
    "gcc",
    "go",
    "gradle",
    "gradlew",
    "jest",
    "make",
    "meson",
    "mix",
    "mocha",
    "mvn",
    "mypy",
    "ninja",
    "nox",
    "npm",
    "phpunit",
    "pip",
    "pip3",
    "pnpm",
    "prettier",
    "pyright",
    "pytest",
    "rake",
    "rspec",
    "ruff",
    "rustc",
    "sbt",
    "swift",
    "terraform",
    "tox",
    "tsc",
    "vitest",
    "xcodebuild",
    "yarn",
    "zig",
];

/// Python environment runners: `uv run pytest` counts as `pytest`.
const RUNNERS: [&str; 4] = ["hatch", "pdm", "poetry", "uv"];

/// Later pipeline stages that only filter what the build program printed.
const PIPE_FILTERS: &[&str] = &[
    "grep", "egrep", "fgrep", "head", "rg", "sort", "tail", "tee", "uniq", "wc",
];

/// `tool_use` ids in `messages` whose result may get terminal cleanup:
/// a shell tool call whose command passes [`command_allows_cleanup`].
pub fn cleanable_tool_use_ids(messages: &[Value]) -> HashSet<String> {
    messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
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
        .filter_map(|b| b.get("id").and_then(Value::as_str).map(str::to_string))
        .collect()
}

/// True when every command in `command` runs an allowlisted build
/// program (after `cd`, env assignments and `time` / `timeout N`), and
/// every later pipeline stage is a plain filter.
pub fn command_allows_cleanup(command: &str) -> bool {
    let Some(segments) = split_commands(command) else {
        return false;
    };
    let mut ran_build = false;
    for stages in &segments {
        let words: Vec<&str> = stages[0].split_whitespace().collect();
        match program(&words) {
            Some("cd") if stages.len() == 1 => {}
            Some(p) if BUILD_PROGRAMS.contains(&p) => ran_build = true,
            _ => return false,
        }
        let filters_only = stages[1..].iter().all(|stage| {
            let words: Vec<&str> = stage.split_whitespace().collect();
            program(&words).is_some_and(|p| PIPE_FILTERS.contains(&p))
        });
        if !filters_only {
            return false;
        }
    }
    ran_build
}

/// The program a simple command runs: its first word after env
/// assignments, `time` / `timeout DURATION` and a runner's `run`, without
/// its directory. `None` for an empty command.
fn program<'a>(words: &[&'a str]) -> Option<&'a str> {
    let mut rest = words;
    loop {
        let word = *rest.first()?;
        let name = word.rsplit('/').next().unwrap_or(word);
        rest = match name {
            _ if is_assignment(word) => &rest[1..],
            "time" => &rest[1..],
            "timeout" => rest.get(2..)?,
            _ if RUNNERS.contains(&name) && rest.get(1) == Some(&"run") => &rest[2..],
            _ => return Some(name),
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
/// holds quotes, escapes, substitutions, subshells or here-docs: a quoted
/// separator or a computed program name is not read here, so the caller
/// declines.
fn split_commands(command: &str) -> Option<Vec<Vec<String>>> {
    if command.contains(['\'', '"', '\\', '`', '(', ')', '{', '}'])
        || command.contains("<<")
        || command.contains('$')
    {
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
            '&' if matches!(prev, '>' | '<') || chars.peek() == Some(&'>') => current.push(c),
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
    fn build_and_test_runs_allow_cleanup() {
        for cmd in [
            "cargo build",
            "cd /repo && cargo test --no-fail-fast 2>&1 | tail -40",
            "RUST_LOG=debug cargo test",
            "timeout 600 npm run build",
            "/usr/local/bin/pytest -q tests/a.py | grep FAIL",
            "make lint; make test",
            "uv run pytest &> out.log",
        ] {
            assert!(command_allows_cleanup(cmd), "{cmd}");
        }
    }

    #[test]
    fn reads_searches_diffs_and_unknowns_do_not() {
        for cmd in [
            "cat app.log",
            "sed -n '1,80p' src/main.rs",
            "head -50 a.log",
            "git show HEAD:src/a.rs",
            "git diff",
            "rg -n foo src",
            "grep -r foo .",
            "ls -la",
            "cargo build && cat build.log",
            "cargo build | cat - extra.txt",
            "cargo build & cat x.log",
            "cd repo",
            "npm test $(cat args)",
            "echo \"; cargo build\"",
            "python script.py",
            "uv run cat a.log",
            "uv pip install x",
            "",
        ] {
            assert!(!command_allows_cleanup(cmd), "{cmd}");
        }
    }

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
}
