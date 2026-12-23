"""Run with python -m benchmarks.bench_litellm_loop in local mode.

Measures callback time and delay for an unrelated ready event loop callback.
Uses synthetic tool results without sending any provider requests.
"""

import asyncio
import json
import statistics
import time

from headroom.integrations.litellm_callback import HeadroomCallback


async def main() -> None:
    cb = HeadroomCallback()
    if cb.cloud_mode:
        raise RuntimeError("Run with HEADROOM_API_KEY unset")
    loop = asyncio.get_running_loop()
    delays = []
    durations = []
    saved = []
    for i in range(32):
        rows = [{"id": j, "status": "active", "value": i + j * 17} for j in range(800)]
        data = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "List the top items"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "list_items", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(rows)},
            ],
        }
        before = cb.total_tokens_saved
        ready = loop.create_future()
        loop.call_soon(lambda ready=ready: ready.set_result(time.perf_counter()))
        start = time.perf_counter()
        await cb.async_pre_call_hook(data=data, call_type="acompletion")
        end = time.perf_counter()
        resumed = await ready
        if i:
            durations.append((end - start) * 1000)
            delays.append((resumed - start) * 1000)
            saved.append(cb.total_tokens_saved - before)
    await cb.aclose()
    for name, values in (("callback", durations), ("loop delay", delays)):
        print(
            name, "median/p95 ms", round(statistics.median(values), 3), round(sorted(values)[29], 3)
        )
    print("total tokens saved", sum(saved))


if __name__ == "__main__":
    asyncio.run(main())
