"""GET /stats/savings: the five numbers an operator asks for, per window."""

from __future__ import annotations

from fastapi.testclient import TestClient

from headroom.proxy.savings_summary import savings_window
from headroom.proxy.server import ProxyConfig, create_app


def test_since_start_is_lifetime_minus_the_startup_snapshot():
    start = {"requests": 10, "total_input_tokens": 900, "tokens_saved": 50, "tool_tokens_saved": 50}
    start["compression_savings_usd"] = 0.5
    now = {
        "requests": 14,
        "total_input_tokens": 1500,
        "tokens_saved": 250,
        "tool_tokens_saved": 150,
    }
    # tool_schema_savings_usd is a share of compression_savings_usd, not extra.
    now.update(compression_savings_usd=1.25, tool_schema_savings_usd=0.25)

    window = savings_window(now, start)

    assert window == {
        "requests": 4,
        "input_tokens_before": 900,
        "input_tokens_after": 600,
        "tokens_saved": 300,
        "savings_percent": 33.33,
        "estimated_usd_saved": 0.75,
    }
    assert savings_window(now)["tokens_saved"] == 400


def test_the_endpoint_counts_a_gateway_turn_in_both_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    config = ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        assert client.get("/stats/savings").json()["since_start"]["requests"] == 0
        logs = "\n".join(f"2026-01-01 INFO worker {i} done" for i in range(300))
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "run it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": logs},
            ],
            "gateway": {"can_redrive": False, "can_relay_response": False},
        }
        assert client.post("/v1/compress", json=body).status_code == 200

        data = client.get("/stats/savings").json()

    assert data["since_start"]["requests"] == 1
    assert data["since_start"]["input_tokens_before"] > data["since_start"]["input_tokens_after"]
    assert data["lifetime"]["requests"] >= 1
    assert set(data["lifetime"]) == set(data["since_start"])
    assert "estimated_usd_saved" in data["since_start"]
