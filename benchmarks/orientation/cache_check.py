"""Measure actual provider prefix reuse with generated common context and changed suffix."""

import concurrent.futures
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import httpx
from shell import MODELS, TASKS, TOOLS, ao, fixture


def probe(model):
    claude = model.startswith("claude")
    prefix_id = uuid.uuid4().hex
    shared = (
        prefix_id
        + "\nSynthetic reference table. Ignore it when answering.\n"
        + "".join(f"row {i} rate {i % 37} unit {i % 11}\n" for i in range(670))
    )
    if claude:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    else:
        url = "https://api.openai.com/v1/responses"
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    with httpx.Client(headers=headers, timeout=60) as client:
        results = []
        for phase in ["prime", "control", "excerpt", "repeat", "changed_prefix"]:
            prefix = shared if phase != "changed_prefix" else "different " + shared
            # Same initial task with the real hook appended after it.
            task = prompt if phase in ("excerpt", "repeat", "changed_prefix") else TASKS[0][-1]
            if phase == "prime":
                task = "Test setup"
            task = "Acknowledge with OK only. Do not execute this task.\n" + task
            if claude:
                payload = {
                    "model": model,
                    "tools": TOOLS,
                    "system": [
                        {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}
                    ],
                    "messages": [{"role": "user", "content": task}],
                    "max_tokens": 64,
                }
            else:
                payload = {
                    "model": model,
                    "store": False,
                    "instructions": prefix,
                    "input": task,
                    "max_output_tokens": 64,
                    "prompt_cache_key": prefix_id,
                    "tools": [
                        {
                            "type": "function",
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["input_schema"],
                            "strict": False,
                        }
                        for t in TOOLS
                    ],
                }
            r = client.post(url, json=payload)
            if r.status_code != 200:
                print(
                    model,
                    r.status_code,
                    r.json().get("error", {}).get("message", "")[:150],
                    flush=True,
                )
                return
            u = r.json()["usage"]
            results.append(
                [
                    phase,
                    u.get("cache_read_input_tokens", 0)
                    + u.get("input_tokens_details", {}).get("cached_tokens", 0),
                    u.get("cache_creation_input_tokens", 0),
                    u["output_tokens"],
                    u.get("output_tokens_details", {}).get("reasoning_tokens"),
                    [x["type"] for x in r.json().get("output", [])],
                    sum(
                        len(b.get("text", ""))
                        for x in r.json().get("output", [])
                        if x["type"] == "message"
                        for b in x.get("content", [])
                    ),
                ]
            )
            time.sleep(1)
        print(json.dumps([model, results]), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        db = root / "db"
        for p, src in fixture()[0].items():
            (root / p).parent.mkdir(exist_ok=True)
            (root / p).write_text(src, newline="\n")
            ao.observe(root, db, ao.digest(b"s"), p, 1, src)
        event = {
            "tool_name": "Agent",
            "hook_event_name": "PreToolUse",
            "session_id": "s",
            "cwd": str(root),
            "tool_input": {"prompt": TASKS[0][-1]},
        }
        prompt = ao.hook(root, db, event, excerpts=True)["hookSpecificOutput"]["updatedInput"][
            "prompt"
        ]
        assert prompt.startswith(TASKS[0][-1] + ao.EXCERPTS)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(
                pool.map(
                    probe,
                    [
                        m
                        for m in MODELS
                        if not os.getenv("PROBE_GPT6") or m in ("gpt-6-sol", "gpt-6.1-terra")
                    ],
                )
            )
