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
//!
//! The same request walk finds file listings ([`command_lists_files`]):
//! only the command tells a listing's `./setup.py` row from a command to run.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

/// Tool names of a shell tool whose `input.command` is a shell string.
const SHELL_TOOLS: [&str; 2] = ["Bash", "bash"];

/// Python environment runners: `uv run pytest` is judged as `pytest`.
const RUNNERS: [&str; 4] = ["hatch", "pdm", "poetry", "uv"];

/// `tool_use` ids in `messages` of shell tool calls whose command passes
/// `rule` ([`command_allows_cleanup`] or [`command_lists_files`]). An id
/// that more than one `tool_use` carries is left out: its result cannot be
/// tied to one command.
pub fn shell_tool_use_ids(messages: &[Value], rule: fn(&str) -> bool) -> HashSet<String> {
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
                .is_some_and(rule)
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
    split_commands(command).is_some_and(|c| every_command(&c, build_run, stdin_filter))
}

/// True when `command` prints file paths, one per row: every command in it
/// is a `find` that only prints its paths or an `rg --files` (after `cd`, as
/// above), piped at most through `head`, `tail` or a plain `sort`, with no
/// redirect but the ones [`drop_plain_redirects`] knows. Narrower
/// than Python's `_bash_command_lists_files`: a false "no" only leaves a
/// listing with top-level `./` rows unfolded.
pub fn command_lists_files(command: &str) -> bool {
    let row_filter = |name: &str, args: &[&str]| match name {
        "head" | "tail" => stdin_filter(name, args),
        "sort" => args.is_empty(),
        _ => false,
    };
    unquote(command)
        .and_then(|c| split_commands(&c))
        .and_then(|c| {
            c.iter()
                .map(|stages| stages.iter().map(|s| drop_plain_redirects(s)).collect())
                .collect::<Option<Vec<Vec<String>>>>()
        })
        .is_some_and(|c| {
            c.iter().flatten().all(|stage| plain_start(stage))
                && every_command(&c, lists_files, row_filter)
        })
}

/// `stage` without its plain redirects, such as `2>&1` and `2> /dev/null`.
/// `None` when it has another one: the shell ends a word at `>`
/// (`-exec>/dev/stderr cat`), a file name can pass for the program
/// (`timeout 2> find 5 cat steps.sh`), and to dash the `&` of `&>` ends the
/// command.
fn drop_plain_redirects(stage: &str) -> Option<String> {
    let mut kept = Vec::new();
    let mut words = stage.split_whitespace();
    while let Some(word) = words.next() {
        let Some((fd, target)) = word.split_once('>') else {
            kept.push(word);
            continue;
        };
        let target = match target {
            "" => words.next()?,
            file => file,
        };
        let plain_fd = fd.is_empty() || fd.len() == 1 && is_count(fd);
        if !plain_fd || !["&1", "&2", "/dev/null"].contains(&target) {
            return None;
        }
    }
    Some(kept.join(" "))
}

/// False when the words up to the program of `stage` set a variable, which
/// can change what runs (`PATH=. find .`), run it from the project
/// (`python3 -m find`, `uv run find`), or name a program outside `/bin` and
/// `/usr/bin`, which may be a script in the project (`./find .`,
/// `/home/me/repo/find .`).
fn plain_start(stage: &str) -> bool {
    let words: Vec<&str> = stage.split_whitespace().collect();
    let args = program(&words).map_or(0, |(_, args)| args.len());
    words[..words.len() - args].iter().all(|w| {
        let name = w.strip_prefix("/bin/").or(w.strip_prefix("/usr/bin/"));
        !is_assignment(w) && !["-m", "run"].contains(w) && !name.unwrap_or(w).contains('/')
    })
}

fn lists_files(program: &str, args: &[&str]) -> bool {
    match program {
        // `-exec`, `-ok` and their `dir` forms run a command; `-ls`, `-printf`
        // and the like print something else.
        "find" => !args.iter().any(|a| {
            [
                "-exec", "-ok", "-ls", "-fls", "-print0", "-printf", "-fprint",
            ]
            .iter()
            .any(|action| a.starts_with(action))
        }),
        // First, so it cannot be another option's value (`rg -e --files`).
        "rg" => args.first() == Some(&"--files"),
        _ => false,
    }
}

/// True when `first` accepts the first stage of every command but `cd`, at
/// least once, and `filter` accepts every later stage.
fn every_command(
    segments: &[Vec<String>],
    first: fn(&str, &[&str]) -> bool,
    filter: fn(&str, &[&str]) -> bool,
) -> bool {
    let mut accepted = false;
    for stages in segments {
        let words: Vec<&str> = stages[0].split_whitespace().collect();
        match program(&words) {
            Some(("cd", _)) if stages.len() == 1 => {}
            Some((name, args)) if first(name, args) => accepted = true,
            _ => return false,
        }
        let filters_only = stages[1..].iter().all(|stage| {
            let words: Vec<&str> = stage.split_whitespace().collect();
            program(&words).is_some_and(|(name, args)| filter(name, args))
        });
        if !filters_only {
            return false;
        }
    }
    accepted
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
        ),
        "gradle" | "gradlew" => goals_run(
            args,
            &["build", "test", "check", "assemble"],
            GRADLE_FLAGS,
            |_| false,
        ),
        "mvn" => goals_run(
            args,
            &["compile", "test", "package", "verify", "install"],
            MVN_FLAGS,
            maven_property,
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
/// own options that carry a harmless value in the same word. At least one
/// goal is required: with none, the project picks its default goal, which
/// may print a file rather than build (plain `make`).
fn goals_run(args: &[&str], goals: &[&str], flags: &[&str], attached: fn(&str) -> bool) -> bool {
    let mut saw_goal = false;
    let all_known = args.iter().all(|a| {
        if a.starts_with('-') {
            flags.contains(a) || attached(a)
        } else {
            saw_goal = true;
            goals.contains(a)
        }
    });
    all_known && saw_goal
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

/// `command` without its quote marks, and with `_` for each quoted character
/// the shell could read as syntax, so that [`split_commands`] reads the words
/// of `find . -name '*.py'`. `None` for an expansion, escape or comment, an
/// open quote, or a `>` right after a word with quotes: the `2` of `"2">&1`
/// is an argument and not the redirect's.
fn unquote(command: &str) -> Option<String> {
    let mut quote = None;
    let mut quoted_word = false;
    let mut out = String::with_capacity(command.len());
    for c in command.chars() {
        match quote {
            _ if matches!(c, '$' | '`' | '\\') => return None,
            Some(q) if c == q => quote = None,
            Some(_) if c.is_alphanumeric() || "-./_".contains(c) => out.push(c),
            Some(_) => out.push('_'),
            None if matches!(c, '\'' | '"') => {
                quote = Some(c);
                quoted_word = true;
            }
            None if c == '#' || c == '>' && quoted_word => return None,
            None => {
                quoted_word &= !c.is_whitespace();
                out.push(c);
            }
        }
    }
    quote.is_none().then_some(out)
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
        let ids = shell_tool_use_ids(&messages, command_allows_cleanup);
        assert_eq!(ids, HashSet::from(["build".to_string()]));
    }

    #[test]
    fn commands_that_list_files() {
        for command in [
            "find .",
            "find . -type f -name '*.py' -not -path \"./.git/*\"",
            "cd repo && find .. -maxdepth 2 | sort | head -n 50",
            "cd . && find . -type f",
            "timeout 5 find src tests -newer a.txt 2>/dev/null | tail -20",
            "find . -name 'a&b' 2>&1",
            "find . -name 'a>b' 2> /dev/null | sort 2>/dev/null",
            "find . -name '*.py'|sort 2>&1",
            "rg --files",
            "rg --files --hidden -g '!*.lock' .",
            "timeout 5 /usr/bin/find .",
        ] {
            assert!(command_lists_files(command), "{command}");
        }
        for command in [
            "",
            "cd repo",
            "cat steps.sh",
            "./prepare",
            "echo 'find .'",
            "find . -name steps.sh -exec cat {} +",
            "find . -name steps.sh -execdir cat {} +",
            "find . -name steps.sh -ok cat {} +",
            "find . '-exec' cat steps.sh ';'",
            "find . -ex\"ec\" cat steps.sh ';'",
            "find . -type f -ls",
            "find . -printf '%f\\n'",
            "find . -printf %f",
            "find . -print0",
            "find . $ACTION",
            "find . | xargs cat",
            "xargs --arg-file=actions.txt find .",
            "PATH=. find .",
            "./find .",
            "timeout 5 tools/rg --files",
            "/home/me/repo/find .",
            "/usr/bin/../../home/me/repo/find .",
            "timeout 5 /home/me/repo/find .",
            "python3 -m find",
            "timeout 5 /usr/bin/python3 -m find",
            "uv run find .",
            "grep --reg -l steps.sh",
            "find . -ex* cat steps.sh ';'",
            "find . | sort -t *",
            "find . | ./head -5",
            "find . | head -5 steps.sh",
            "find . | sort steps.sh",
            "find . | grep -o x",
            "find . ; cat steps.sh",
            "find .\ncat steps.sh",
            "cd .\ncat steps.sh && find . -name '*.py'",
            "cd . > >(cat steps.sh) && find . -name absent",
            "find . -name '*.py' 2>&1 & cat steps.sh",
            "find .&cat steps.sh",
            "find . # don't\ncat steps.sh # don't",
            "find . &>/dev/stdout cat steps.sh",
            // A redirect ends the word before it, and its file is no program.
            "find . -name steps.sh -exec>/dev/stderr cat '{}' +",
            "find . -name steps.sh>/dev/stderr",
            "timeout 2> find 5 cat steps.sh",
            // Bash reads `2>&-`, then `-exec`.
            "find . -name steps.sh 2>&--exec cat '{}' +",
            "find . -name steps.sh -exec>&1 cat steps.sh ';'",
            "find . -name steps.sh -exec >&1 cat steps.sh ';'",
            "rg -e>&1 --files steps.sh",
            "rg -e 2>/dev/null --files steps.sh",
            "find . | sort>&1 steps.sh",
            // A quoted number is a file name here.
            "find . | sort \"2\">&1",
            "find . | sort ''2>&1",
            "find . 'open",
            "find prepare < steps.sh",
            "rg -e --files steps.sh",
            "rg foo",
        ] {
            assert!(!command_lists_files(command), "{command}");
        }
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
        assert!(shell_tool_use_ids(&messages, command_allows_cleanup).is_empty());
    }
}
