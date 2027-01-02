# Release agent benchmarks

Run the same three incidents on each release candidate. Each agent must read an
index, follow the failure to a second file, and return its error code. Inspect AI
runs the tool loop, scores the answer and saves the conversation in an
`.eval` file. The tool reads only synthetic files in memory. It cannot open a
local path or run a command.

## Run locally

Use Linux x86-64, Python 3.13 and the repository Rust toolchain. Start with a
fresh virtual environment. From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r benchmarks/release-agents-requirements.txt
PIP_NO_INDEX=1 maturin develop --locked
export HEADROOM_OFFLINE=1
python -m benchmarks.release_agents
```

The lock covers Headroom's dependencies, the providers, Inspect and Maturin.
Pip checks wheel hashes. Maturin builds the extension with the committed
`Cargo.lock`. `PIP_NO_INDEX=1` stops the build if Headroom needs a package that
is not in the lock. To refresh the lock, run the command at the top of
`release-agents-requirements.txt` with `--upgrade` on Linux x86-64. Repeat the
clean install, then compare the replay with the baseline.

```sh
python -m benchmarks.release_agents > .venv/replay.json
diff -u benchmarks/release_agents.json .venv/replay.json
```

The default replay extracts the next path and answer from the compressed
messages. It needs no key. To run a live agent, set the corresponding provider
key and pass one of these options. These runs incur API charges.
`HEADROOM_OFFLINE` controls Headroom's downloads. Inspect still calls the chosen
provider.

- `--model openai/gpt-4o-mini-2024-07-18` with `OPENAI_API_KEY`
- `--model anthropic/claude-haiku-4-5-20251001` with `ANTHROPIC_API_KEY`

The workflow runs on same-repository release-please PRs and manual dispatch.
A missing key produces a warning and skips that provider. Download the
`release-agent-trajectories` artifact and run `inspect view` in the directory
that contains `logs/` to review a failure.

## Interpret the gate

The fixtures fix the row order and the position of each clue. For each tool
result, Headroom compresses a user message, a tool call and its result with
`protect_recent=0`. All agents use the same compression settings. Only the
compressed result enters the next turn. The gate measures UTF-8 bytes in the
two required files per completed pair. It excludes prompts and generated tokens.

- Each workflow must stay within five percentage points of its reference byte
  savings or improve on them.
- Replay must solve all three incidents. Each live model gets three attempts
  per incident at temperature zero and must solve at least two. Answers must
  match the code exactly after trimming surrounding whitespace. A missing file
  read counts as a failed attempt even if the model guesses the answer.
- Inspect errors and missing workflows fail the run. Check the trajectory
  before attributing a failure to compression. Provider errors and model
  behavior can also change the result.

To accept an intentional change, run
`HEADROOM_OFFLINE=1 python -m benchmarks.release_agents --update-baseline`.
Review the byte counts and the three answers before committing
`benchmarks/release_agents.json`. Only a replay with all answers correct can
write the reference. The live accuracy threshold is a policy based on that
reference, not a historical measurement of either provider.
