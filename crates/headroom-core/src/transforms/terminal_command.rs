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

/// The allowlisted (program, subcommand) pairs.
///
/// An option that takes a value can make the value look like the
/// subcommand: in `npm --prefix test run show` the operand `test` is the
/// prefix directory and npm runs the `show` script. So before the
/// subcommand only options known to take no value are accepted; any other
/// option declines, since its arity is unknown here. After the subcommand
/// the options belong to it and cannot change which subcommand runs. Tools
/// that run every goal they are given (`make`, `mvn`, `gradle`) are checked
/// goal by goal instead, see [`goals_run`].
fn build_run(program: &str, args: &[&str]) -> bool {
    let sub = |globals: &[&str]| subcommand(args, globals);
    let one_of = |allowed: &[&str], globals: &[&str]| {
        sub(globals).is_some_and(|(s, _)| allowed.contains(&s))
    };
    match program {
        "cargo" => {
            // A leading `+toolchain` picks the toolchain and takes no value.
            let args = match args.first() {
                Some(t) if t.starts_with('+') => &args[1..],
                _ => args,
            };
            subcommand(args, CARGO_GLOBALS).is_some_and(|(s, _)| {
                ["build", "test", "check", "clippy", "fmt", "bench", "doc"].contains(&s)
            })
        }
        "npm" | "pnpm" | "yarn" => one_of(&["install", "ci", "test", "build"], QUIET_GLOBALS),
        "bun" => one_of(&["install", "test"], &[]),
        "go" => one_of(&["build", "test", "vet"], &[]),
        "ruff" => one_of(&["check", "format"], QUIET_GLOBALS),
        "pip" | "pip3" | "poetry" => one_of(&["install"], QUIET_GLOBALS),
        "uv" => match sub(QUIET_GLOBALS) {
            Some(("sync", _)) => true,
            // `install` must follow `pip` directly: an option between them
            // could take it as its value.
            Some(("pip", rest)) => rest.first() == Some(&"install"),
            _ => false,
        },
        "make" => goals_run(
            args,
            &["build", "all", "test", "check", "lint"],
            MAKE_FLAGS,
            make_jobs,
            true,
        ),
        "gradle" | "gradlew" => goals_run(
            args,
            &["build", "test", "check", "assemble"],
            GRADLE_FLAGS,
            |_| false,
            false,
        ),
        "mvn" => goals_run(
            args,
            &["compile", "test", "package", "verify", "install"],
            MVN_FLAGS,
            maven_property,
            false,
        ),
        "dotnet" => one_of(&["build", "test", "restore"], &[]),
        "swift" => one_of(&["build", "test"], &[]),
        // No subcommand: every operand is a path or test selector, so an
        // option's value cannot change what runs.
        "pytest" | "jest" | "vitest" | "mocha" | "tsc" | "eslint" | "mypy" | "pyright" | "tox"
        | "nox" => true,
        _ => false,
    }
}

/// Options that take no value, accepted before a cargo subcommand.
const CARGO_GLOBALS: &[&str] = &[
    "-q",
    "--quiet",
    "-v",
    "-vv",
    "--verbose",
    "--locked",
    "--offline",
    "--frozen",
];

/// Options that take no value, accepted before an npm / pnpm / yarn / ruff /
/// pip / poetry / uv subcommand.
const QUIET_GLOBALS: &[&str] = &["-q", "--quiet", "-s", "--silent", "-v", "--verbose"];

/// Make options that take no value. `-jN` and `--jobs=N` carry theirs
/// ([`make_jobs`]).
const MAKE_FLAGS: &[&str] = &["-k", "-s", "-B", "--keep-going", "--silent"];

/// Gradle options that take no value.
const GRADLE_FLAGS: &[&str] = &[
    "-q",
    "--quiet",
    "--offline",
    "--info",
    "--stacktrace",
    "--no-daemon",
    "--parallel",
    "--build-cache",
];

/// Maven options that take no value. `-Dname=value` carries its own
/// ([`maven_property`]).
const MVN_FLAGS: &[&str] = &[
    "-q",
    "--quiet",
    "-B",
    "--batch-mode",
    "-o",
    "--offline",
    "-e",
    "-U",
];

/// The subcommand of `args` and the arguments after it, when every option
/// before it is one of `globals`. `None` for an unknown option there (its
/// value could be the word taken for the subcommand) or no subcommand.
fn subcommand<'a, 'w>(args: &'w [&'a str], globals: &[&str]) -> Option<(&'a str, &'w [&'a str])> {
    for (i, arg) in args.iter().enumerate() {
        if !arg.starts_with('-') {
            return Some((arg, &args[i + 1..]));
        }
        if !globals.contains(arg) {
            return None;
        }
    }
    None
}

/// A tool that runs every goal it is given (`make test show` runs `show`
/// too): every operand must be a listed goal and every option must take no
/// value, so no value is mistaken for a goal and no option changes which
/// recipes run (`-f other.mk`, `-C dir`). `attached` accepts this tool's
/// own options that carry a harmless value in the same word. `none_ok`
/// allows no goal at all (plain `make` runs the default goal, a build).
fn goals_run(
    args: &[&str],
    goals: &[&str],
    flags: &[&str],
    attached: fn(&str) -> bool,
    none_ok: bool,
) -> bool {
    let mut saw_goal = false;
    let all_known = args.iter().all(|a| {
        if a.starts_with('-') {
            flags.contains(a) || attached(a)
        } else {
            saw_goal = true;
            goals.contains(a)
        }
    });
    all_known && (saw_goal || none_ok)
}

/// Make's jobs option: `-j8`, `-j`, `--jobs=8`. Not `-DNAME`: BSD Make
/// reads that as a variable definition, which can change a recipe.
fn make_jobs(arg: &str) -> bool {
    arg.strip_prefix("-j")
        .is_some_and(|n| n.is_empty() || is_count(n))
        || arg.strip_prefix("--jobs=").is_some_and(is_count)
}

/// A Maven property: `-DskipTests=true`, `-DskipTests`.
fn maven_property(arg: &str) -> bool {
    arg.strip_prefix("-D").is_some_and(|d| !d.is_empty())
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
