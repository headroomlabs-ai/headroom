"""Check two independent users via LiteLLM and the echo provider."""

import re

import httpx

from tests.test_ccr_files import output

original = output()


def headers(name):
    return {"Authorization": f"Bearer sk-demo-{name}", "X-Headroom-User-Id": "spoofed"}


with httpx.Client(base_url="http://127.0.0.1:18861", timeout=40) as client:
    for owner, other in [("alice", "bob"), ("bob", "alice")]:
        result = client.post(
            "/v1/chat/completions",
            headers=headers(owner),
            json={
                "model": "gpt-4o",
                "user": other,
                "messages": [
                    {"role": "user", "content": "Query records"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "q1",
                                "type": "function",
                                "function": {"name": "query", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "q1", "content": original},
                    {"role": "user", "content": "Summarize"},
                ],
            },
        )
        assert result.is_success, result.text[:300]
        text = result.json()["choices"][0]["message"]["content"]
        match = re.search(r"https://gateway.example(/v1/ccr/[a-f0-9]{64}\.json)", text)
        assert match, text[-180:]
        path = match[1]
        res = client.get(path, headers=headers(owner))
        assert res.content == original.encode(), (res.status_code, res.text[:180])
        assert client.get(path, headers=headers(other)).status_code == 404
        assert client.get(path).status_code in (401, 403)
        print(
            owner, len(original), len(text), "exact restore, cross-user and anonymous reads denied"
        )
