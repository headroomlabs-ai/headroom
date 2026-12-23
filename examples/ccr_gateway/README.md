# Gateway retrieval checks

These demos use synthetic tool output, public test keys and local HTTP.
Keep them isolated. The agent sees an example HTTPS URL, and the test client
sends only its path to the local gateway. No external model is involved.

## Kong 3.9

From the repository root, run the following with Docker Compose.

```sh
docker compose -f examples/ccr_gateway/compose.yaml up --build --abort-on-container-exit --exit-code-from client
docker compose -f examples/ccr_gateway/compose.yaml down
```

The client sends a synthetic compression request through a test route to
exercise the same identity mapping as the GET route. A production integration
needs to supply that identity during its internal compression call.

## LiteLLM 1.101.0

Use an environment with Headroom's proxy and test dependencies, the native
extension and `litellm[proxy]==1.101.0`. Run each block in its own terminal
from the repository root. Stop both servers with Ctrl-C after the test.

```sh
HEADROOM_PROXY_TOKEN=demo-sidecar HEADROOM_CCR_RETRIEVAL=http \
  HEADROOM_CCR_HTTP_BASE_URL=https://gateway.example HEADROOM_CCR_BACKEND=memory \
  HEADROOM_WORKSPACE_DIR="$(mktemp -d)" HEADROOM_BEACON=off \
  python -m uvicorn headroom.proxy.server:create_app_from_env --factory --host 127.0.0.1 --port 18862
```

```sh
PYTHONPATH="$PWD:$PWD/examples/ccr_gateway" LITELLM_LOCAL_MODEL_COST_MAP=True \
  HEADROOM_PROXY_TOKEN=demo-sidecar DEMO_SIDECAR=http://127.0.0.1:18862 \
  CONFIG_FILE_PATH="$PWD/examples/ccr_gateway/lite.yaml" \
  python -m uvicorn lite_demo:app --host 127.0.0.1 --port 18861
```

```sh
PYTHONPATH="$PWD" python examples/ccr_gateway/check_lite.py
```

The test calls LiteLLM's chat completions route with two demo keys. The
local echo provider returns the tool text it received so the test can follow
the HTTP hint. The read route uses LiteLLM's auth dependency. Both users
should recover the original, while cross-user and anonymous reads fail.
Replace the custom auth fixture with your own per-user authentication and
remove the echo route in production. The callback alone does not install a
retrieval route.
