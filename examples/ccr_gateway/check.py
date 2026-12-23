"""Exercise the demo gateway from a client without a Headroom token or volume."""

import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

original = json.dumps(
    [
        {
            "id": i,
            "score": 0.99 if i % 30 == 0 else 0.6,
            "msg": f"Result {i:03d}",
            "blob": f"payload-{i:04d}-" + "".join(chr(97 + (i * 7 + j) % 26) for j in range(240)),
        }
        for i in range(200)
    ]
).encode()
base = "http://ccr-kong-check:8000"
request = Request(
    base + "/v1/compress",
    data=json.dumps(
        {
            "model": "gpt-4o",
            "config": {"mode": "ccr", "protect_recent": 0},
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": original.decode()}],
        }
    ).encode(),
    headers={
        "apikey": "alice-demo",
        "Content-Type": "application/json",
        "X-Headroom-User-Id": "spoofed",
    },
)
with urlopen(request, timeout=60) as response:
    text = json.load(response)["messages"][0]["content"]
match = re.search(r"https://gateway.example(/v1/ccr/[a-f0-9]{64}\.json)", text)
assert match, text[-300:]
url = base + match[1]
with urlopen(Request(url, headers={"apikey": "alice-demo"}), timeout=10) as response:
    assert response.read() == original
print(f"Alice recovered all {len(original)} bytes from a {len(text.encode())}-byte preview")
for headers, expected in [
    ({}, 401),
    ({"apikey": "bob-demo", "X-Headroom-User-Id": "spoofed"}, 404),
]:
    try:
        urlopen(Request(url, headers=headers), timeout=10)
    except HTTPError as exc:
        assert exc.code == expected, exc.code
        print("Denied as expected", expected)
    else:
        raise AssertionError("Unauthorized read")
