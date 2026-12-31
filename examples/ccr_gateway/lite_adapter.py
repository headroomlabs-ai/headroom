"""Local LiteLLM demo only. Replace the two test keys with enterprise auth."""

import os

from fastapi import HTTPException, Request
from litellm.proxy._types import UserAPIKeyAuth

from headroom.integrations.litellm_callback import HeadroomCallback

callback = HeadroomCallback(
    sidecar_url=os.environ["DEMO_SIDECAR"], sidecar_token=os.environ["HEADROOM_PROXY_TOKEN"]
)


async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
    owner = {"sk-demo-alice": "alice", "sk-demo-bob": "bob"}.get(api_key)
    if not owner:
        raise HTTPException(status_code=401, detail="Missing or invalid key")
    return UserAPIKeyAuth(user_id=owner, api_key=api_key)
