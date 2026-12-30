"""Run the real LiteLLM proxy with a local echo provider and an authenticated read route."""

import os
import re

import httpx
from fastapi import Depends, Request, Response
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.proxy_server import app


@app.get("/v1/ccr/{handle}")
async def read(handle: str, request: Request, auth=Depends(user_api_key_auth)):
    if not auth.user_id or not re.fullmatch(r"[0-9a-f]{64}\.(json|txt)", handle):
        return Response(status_code=404)
    async with httpx.AsyncClient() as client:
        result = await client.get(
            f"{os.environ['DEMO_SIDECAR']}/v1/ccr/{handle}",
            params=request.query_params,
            headers={
                "X-Headroom-Proxy-Token": os.environ["HEADROOM_PROXY_TOKEN"],
                "X-Headroom-User-Id": auth.user_id,
            },
        )
    return Response(
        result.content,
        status_code=result.status_code,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.post("/echo/chat/completions")
async def echo(request: Request):
    payload = await request.json()
    text = next(m["content"] for m in payload["messages"] if m["role"] == "tool")
    return {
        "id": "chatcmpl-demo",
        "model": "gpt-4o",
        "object": "chat.completion",
        "created": 1234567890,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
    }
