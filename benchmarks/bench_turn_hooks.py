"""Measure hook accounting with fresh messages, a warm counter and a stable output digest.

Run with python -m benchmarks.bench_turn_hooks in each checkout. Pass --enterprise
with the tool-search and lossless-guard packages installed for real streaming hooks.
"""

import argparse
import hashlib
import json
import statistics
import time
from types import SimpleNamespace

from headroom.providers.anthropic import AnthropicTokenCounter
from headroom.providers.openai import OpenAITokenCounter
from headroom.proxy.turn_hooks import TurnContext, register_turn_hook, run_request_hooks


def bench(fn):
    fn()
    ts = []
    for _ in range(31):
        t = time.perf_counter_ns()
        fn()
        ts.append((time.perf_counter_ns() - t) / 1e6)
    return round(statistics.median(ts), 3), round(sorted(ts)[29], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enterprise", action="store_true")
    if parser.parse_args().enterprise:
        from headroom_lossless_guard.hook import LosslessGuardHook
        from headroom_tool_search.code_mode import CodeModeDiscoveryHook
        from headroom_tool_search.hot import HotToolsHook
        from headroom_tool_search.native import NativeDeferralHook

        for hook in (NativeDeferralHook, HotToolsHook, CodeModeDiscoveryHook, LosslessGuardHook):
            register_turn_hook(hook())
    else:
        for i in range(4):
            register_turn_hook(
                SimpleNamespace(name=str(i), stream_safe=True, on_request=lambda ctx: None)
            )
    print("provider pairs tools rows median_ms p95_ms digest")
    for provider in ["openai", "anthropic"]:
        for n, k, r in [(5, 10, 2), (50, 80, 2), (150, 80, 2), (50, 80, 30), (150, 150, 30)]:
            m = [
                {
                    "role": "tool",
                    "tool_call_id": str(i),
                    "content": "\n".join(
                        f"{i} row={j} status=ok source=backend elapsed_ms={i + j}" for j in range(r)
                    ),
                }
                for i in range(n)
            ]
            m = [{"role": "user", "content": "Check the results"}] + [
                item
                for i, x in enumerate(m)
                for item in (
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": str(i),
                                "type": "function",
                                "function": {
                                    "name": "tool_0",
                                    "arguments": json.dumps({"id": str(i)}),
                                },
                            }
                        ],
                    },
                    x,
                )
            ]
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": f"tool_{i}",
                        "description": "Read a record from the selected database. " * 12,
                        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
                    },
                }
                for i in range(k)
            ]
            if provider == "anthropic":
                m = [m[0]] + [
                    item
                    for i, x in enumerate(m[2::2])
                    for item in (
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": str(i),
                                    "name": "tool_0",
                                    "input": {"id": str(i)},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": str(i),
                                    "content": x["content"],
                                }
                            ],
                        },
                    )
                ]
                tools = [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"]["description"],
                        "input_schema": t["function"]["parameters"],
                    }
                    for t in tools
                ]
                counter = AnthropicTokenCounter("claude-sonnet-4-5", warn=False)
            else:
                counter = OpenAITokenCounter("gpt-4o")
            original = json.dumps([m, tools])

            def run(counter=counter, provider=provider, original=original):
                ctx = TurnContext(
                    provider,
                    counter.model,
                    *json.loads(original),
                    count_messages=counter.count_messages,
                    count_tools=lambda value: counter.count_text(json.dumps(value, default=str)),
                )
                run_request_hooks(ctx, stream_safe_only=True)
                return ctx

            ctx = run()
            result = json.dumps(
                [
                    ctx.messages,
                    ctx.tools,
                    ctx.tags,
                    ctx.provider_headers,
                    counter.count_messages(ctx.messages),
                    ctx.count_tools(ctx.tools),
                ]
            )
            print(provider, n, k, r, *bench(run), hashlib.sha256(result.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
