# Local agent orientation pilot

**Keep disabled by default.** This experiment tests whether passing symbol locations in the original child assignment reduces exploration. No proxy changes, automatic permissions, global installation or edits to tool results. Use a trusted checkout and an interpreter with Python 3.11+. Hook settings are scoped to the absolute working directory. See [usage and privacy](../../docs/agent-orientation.md). Use only on trusted source. No private sessions are included.

## Shell follow-up

Six generated single-expression fixes, with five warm prompts and one abstention per model. The shell supports a limited subset of Bash. It only passes patterns as data to rg. Unsupported shell syntax can inflate baseline costs. All 144 mixed-tool and 48 Bash-only edits matched the expected AST. This small set tests navigation. It does not establish production savings.

With Bash as the only exploration tool, initial complete history cut Opus output by 25.4% and Sonnet output by 47.5%. Decoy-only history increased output by 17.4% and 0.3%. Among 31 increases, ten had identical prompts. Repeating the 21 warm increases with per-round accounting reproduced 13, all with higher pre-edit output. All 13 used symbol maps, decoys or caller-only context. The linked excerpt check was added after these experiments. It rejected every dispatch in a local 277-assignment replay. The uncensored and incomplete arms deliberately bypass that check.

**The token results above need a rerun.** They were produced before three emulator fixes: OpenAI reasoning items were dropped between tool rounds (108 of the 144 trials are OpenAI, 91 of them multi-round with reasoning; 17 of the 38 warm repeats), search ignored `-g` and `--include`, and `&&` ran after a failed search. The saved rows do not record commands, so which trials the last two touched is unknown, Claude runs included.

For all eight models, a synthetic warmed common prefix retained its control hit count when the hook appended an excerpt. Changing the first bytes lost the hit. The probe tests provider accounting with a fixed system prefix and tools. It cannot guarantee routing, TTL or cache behavior on live deployments.

Run locally from this directory with Python, httpx, tiktoken and rg. The API scripts incur charges and read ANTHROPIC_API_KEY and OPENAI_API_KEY. The first commands only summarize saved results.

```sh
python shell_report.py results/shell144.jsonl
python shell_report.py results/only48.jsonl
python deltas.py results/shell144.jsonl results/only48.jsonl results/audit_warm.jsonl
python shell.py > mixed.jsonl
python bash_only.py --bash-only > bash.jsonl
python audit.py mixed.jsonl bash.jsonl > diagnostic-shell.jsonl
python cache_check.py
```

The original pilot below predates compound capture and the strict gate. Its replay figures describe that earlier version.

## Results

Eight generated Python multiplier fixes per model and condition. Each repository has duplicate definitions, a handler and distractors. Seven areas were observed before dispatch, one was cold. Claude chose literal Grep, numbered Read and a final Edit over the Messages API. Lookup offers the same ranker via a simulated optional tool. All 80 scored edits matched the expected AST. No generated code was executed. Reused eleven unaffected baselines from an interrupted setup run that had an empty index. Excluded its treatment runs. No cached input reported.

| Condition | Input | Output | Tool calls | Input + 5 × output |
|---|---:|---:|---:|---:|
| Ordinary | 60,741 | 5,894 | 64 | 90,211 |
| Optional lookup | 68,239 | 6,626 | 71 | 101,369 |
| Locations | 59,411 | 6,073 | 59 | 89,776 |
| Locations and calls | 61,385 | 6,013 | 58 | 91,450 |
| Narrow Read guidance | 46,777 | 8,396 | 60 | 88,757 |

The last column is a hypothetical sensitivity check with equal input pricing across models. The narrow instruction breaks even at 5.58 output price units per input unit pooled, 3.15 on Haiku and 26.60 on Sonnet. No production bill or quality inference follows from these repeated simple tasks.

A separate diagnostic repeated cases 0, 1, 2 and 4 on each model with four conditions. All 32 edits passed. Haiku generated 608 visible text characters and 763 compact JSON argument characters at baseline versus 1,241 and 1,303 with the instruction. Rounds dropped from 12 to 10. Precomputed ranges cut output from 3,220 to 2,404 but only three reads used limits versus twelve. Sonnet output rose from 1,019 to 1,197 with guidance despite visible text dropping from 35 characters to zero. Character counts are proxies. Other response blocks and provider accounting prevent exact attribution.

## Local replay

Dec 1–18, 2026 UTC, 277 matched assignments from 279 child logs. Exact root, parent prompt linked via toolUseId, prior results only, observed ranges checked against the current checkout. Session history alone gave 7 hints and zero early path hits. With a current index of 30,948 definitions, 124 hints cost about 6,226 o200k_base tokens. 30 matched one of the next three Python path events, 17 matched the first and only 3 introduced a matched basename absent from the prompt. 224 assignments had an eligible target. Bash target detection includes single-path references that may not read a file. Historical changes, absent structured results and compound commands reduce capture. Today's index may contain future information. This is a path coverage diagnostic, not measured savings.

## Reproduce

The API runs incur charges and need ANTHROPIC_API_KEY and httpx. Only generated fixture data is sent. Replay is separate, local and requires tiktoken with its tokenizer cached.

```sh
python benchmarks/orientation/run.py > base.jsonl
python benchmarks/orientation/run.py --targeted >> base.jsonl
python benchmarks/orientation/report.py base.jsonl
python benchmarks/orientation/run.py --diagnose > diag.jsonl
python benchmarks/orientation/replay.py "$PWD" "$CLAUDE_PROJECT_LOG_DIR" 2026-12-01 2026-12-18 --index
python -m pytest -q tests/test_agent_orientation.py tests/test_shared_context.py
```
