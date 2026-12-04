#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${HEADROOM_DOCKER_IMAGE:?set HEADROOM_DOCKER_IMAGE to a built test image}"
PROFILE="ci-smoke-$$"
TMP_HOME="$(mktemp -d)"
PORT="$(python3 - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)"

cleanup() {
  docker rm -f "headroom-${PROFILE}" >/dev/null 2>&1 || true
  rm -rf "${TMP_HOME}"
}
trap cleanup EXIT

mkdir -p "${TMP_HOME}/.local" "${TMP_HOME}/project root"
PROJECT_ROOT="$(cd "${TMP_HOME}/project root" && pwd -P)"
export HOME="${TMP_HOME}"
export PATH="${HOME}/.local/bin:${PATH}"
export HEADROOM_DOCKER_IMAGE="${IMAGE}"
export HEADROOM_OFFLINE=1 HEADROOM_SKIP_UPSTREAM_CHECK=1
unset HEADROOM_MIN_EVIDENCE

bash "${ROOT_DIR}/scripts/install.sh"

WRAPPER="${HOME}/.local/bin/headroom"
[[ -x "${WRAPPER}" ]]

"${WRAPPER}" install -? | grep -Fq "persistent-docker preset only"

apply_learning_settings() (
  cd "${TMP_HOME}"
  "${WRAPPER}" install apply \
    --profile "${PROFILE}" \
    --port "${PORT}" \
    --image "${IMAGE}" \
    --no-telemetry \
    --memory --memory-storage project --min-evidence 7 \
    --memory-project-root "./project root" "$@"
)

check_learning_settings() {
  local phase="$1" expected_override="$2" expected_learning="$3" container_args
  container_args="$(docker inspect --format '{{json .Config.Cmd}}' "headroom-${PROFILE}")"
  # Loopback inside the container exposes the running proxy's resolved configuration.
  docker exec -i "headroom-${PROFILE}" python3 - \
    "${phase}" "${PORT}" "${PROFILE}" "${PROJECT_ROOT}" \
    "${expected_override}" "${expected_learning}" "${container_args}" <<'PY'
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

phase, port, profile, project_root, override, learning, command = sys.argv[1:]
override = None if override == "unset" else override
learning = learning == "enabled"
threshold = int(override or 7)
args = json.loads(command)
assert os.environ.get("HEADROOM_MIN_EVIDENCE") == override, phase
assert ("--learn" if learning else "--no-learn") in args, (phase, args)
assert args[args.index("--memory-storage") + 1] == "project", (phase, args)
assert args[args.index("--memory-project-root") + 1] == project_root, (phase, args)
if override:
    assert "--min-evidence" not in args, (phase, args)
else:
    assert args[args.index("--min-evidence") + 1] == "7", (phase, args)

workspace = Path(os.environ["HEADROOM_WORKSPACE_DIR"])
manifest_path = workspace / "deploy" / profile / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["learn_enabled"] is learning, phase
assert manifest["memory_storage_mode"] == "project", phase
assert manifest["traffic_learning_min_evidence"] == 7, phase
assert manifest["memory_project_root"] == project_root, phase

def fetch(path):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
        return json.load(response)

assert fetch("/readyz")["ready"] is True, phase
health = fetch("/health")["config"]
assert health["memory"] is True, phase
assert health["learn"] is learning, (phase, health["learn"])
settings = fetch("/settings/schema")["values"]
assert settings["min_evidence"] == threshold, (phase, settings["min_evidence"])
assert settings["memory_project_root"] == project_root, phase
print(f"{phase}: override={override!r} saved=7 effective={threshold} learn={learning} root=preserved")
PY
}

apply_learning_settings --learn
check_learning_settings apply unset enabled

status_output="$("${WRAPPER}" install status --profile "${PROFILE}")"
printf '%s\n' "${status_output}"
grep -Fq "Status:     running" <<<"${status_output}"
curl --fail --silent "http://127.0.0.1:${PORT}/readyz" >/dev/null
health_output="$(curl --fail --silent "http://127.0.0.1:${PORT}/health")"

python3 - <<'PY' "${HOME}" "${PROFILE}" "${PORT}" "${health_output}"
import json
import sys
from pathlib import Path

home = Path(sys.argv[1])
profile = sys.argv[2]
port = int(sys.argv[3])
health = json.loads(sys.argv[4])
manifest = json.loads((home / ".headroom" / "deploy" / profile / "manifest.json").read_text())
assert manifest["preset"] == "persistent-docker"
assert manifest["port"] == port
assert manifest["telemetry_enabled"] is False
assert health["deployment"]["profile"] == profile
assert health["deployment"]["preset"] == "persistent-docker"
assert health["deployment"]["runtime"] == "docker"
PY

if apply_error="$("${WRAPPER}" install apply --scope user 2>&1)"; then
  echo "expected docker-native install apply --scope user to fail" >&2
  exit 1
fi
grep -Fq "does not support provider/user/system mutation flags" <<<"${apply_error}"

# issue-175: prove the canonical filesystem-contract env vars reached the
# running container. Unit tests lock install-time forwarding; this asserts
# the runtime view. We inspect before stopping because `install stop` tears
# the container down.
CONTAINER_NAME="headroom-${PROFILE}"
expected_workspace_dir="/tmp/headroom-home/.headroom"
expected_config_dir="/tmp/headroom-home/.headroom/config"

container_env="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "${CONTAINER_NAME}")"
printf '%s\n' "${container_env}"

if ! grep -Fxq "HEADROOM_WORKSPACE_DIR=${expected_workspace_dir}" <<<"${container_env}"; then
  echo "HEADROOM_WORKSPACE_DIR missing from ${CONTAINER_NAME} env (expected=${expected_workspace_dir})" >&2
  exit 1
fi
if ! grep -Fxq "HEADROOM_CONFIG_DIR=${expected_config_dir}" <<<"${container_env}"; then
  echo "HEADROOM_CONFIG_DIR missing from ${CONTAINER_NAME} env (expected=${expected_config_dir})" >&2
  exit 1
fi

# Belt-and-suspenders: also assert via `docker exec` so we prove the vars are
# visible to a process running inside the container (not just in the static
# Config.Env snapshot).
exec_env="$(docker exec "${CONTAINER_NAME}" env)"
if ! grep -Fxq "HEADROOM_WORKSPACE_DIR=${expected_workspace_dir}" <<<"${exec_env}"; then
  echo "HEADROOM_WORKSPACE_DIR not visible to docker exec in ${CONTAINER_NAME}" >&2
  exit 1
fi
if ! grep -Fxq "HEADROOM_CONFIG_DIR=${expected_config_dir}" <<<"${exec_env}"; then
  echo "HEADROOM_CONFIG_DIR not visible to docker exec in ${CONTAINER_NAME}" >&2
  exit 1
fi

"${WRAPPER}" install stop --profile "${PROFILE}"
stopped_output="$("${WRAPPER}" install status --profile "${PROFILE}")"
printf '%s\n' "${stopped_output}"
grep -Fq "Status:     stopped" <<<"${stopped_output}"

"${WRAPPER}" install start --profile "${PROFILE}"
started_output="$("${WRAPPER}" install status --profile "${PROFILE}")"
printf '%s\n' "${started_output}"
grep -Fq "Status:     running" <<<"${started_output}"
curl --fail --silent "http://127.0.0.1:${PORT}/readyz" >/dev/null

restart_learning_settings() (
  cd "${ROOT_DIR}"
  "${WRAPPER}" install restart --profile "${PROFILE}"
)

HEADROOM_MIN_EVIDENCE=11 restart_learning_settings
check_learning_settings restart-with-override 11 enabled

profile_dir="${TMP_HOME}/.headroom/deploy/${PROFILE}"
cp "${profile_dir}/docker-native.env" "${profile_dir}/manifest.json" "${TMP_HOME}/"
container_state_format='{{.Id}} {{.State.StartedAt}} {{.State.Running}}'
running_container="$(docker inspect --format "${container_state_format}" "${CONTAINER_NAME}")"
for invalid_override in 0 -1 invalid; do
  if restart_error="$(HEADROOM_MIN_EVIDENCE="${invalid_override}" restart_learning_settings 2>&1)"; then
    printf 'Expected restart to reject HEADROOM_MIN_EVIDENCE=%s\n' "${invalid_override}" >&2
    exit 1
  fi
  if [[ "$(docker inspect --format "${container_state_format}" "${CONTAINER_NAME}")" != "${running_container}" ]]; then
    printf 'Rejected threshold %s disrupted the running container\n' "${invalid_override}" >&2
    exit 1
  fi
  cmp "${TMP_HOME}/docker-native.env" "${profile_dir}/docker-native.env"
  cmp "${TMP_HOME}/manifest.json" "${profile_dir}/manifest.json"
  grep -F "HEADROOM_MIN_EVIDENCE must be a positive integer" <<<"${restart_error}"
  check_learning_settings "restart-rejected-${invalid_override}" 11 enabled
done

# Simulate an existing Claude install from before tool search was managed.
python3 - "${profile_dir}/manifest.json" "${TMP_HOME}/.bashrc" <<'PY'
import json
import sys
from pathlib import Path

manifest_path, shell_rc = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
base_url = f"http://127.0.0.1:{manifest['port']}"
manifest["targets"] = ["claude"]
manifest["tool_envs"] = {"claude": {"ANTHROPIC_BASE_URL": base_url}}
manifest["mutations"] = [
    {"target": "env", "kind": "shell-block", "path": "/tmp/headroom-home/.bashrc"}
]
manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8", newline="\n")
with shell_rc.open("a", encoding="utf-8", newline="\n") as file:
    file.write(
        f"\n# >>> headroom persistent env >>>\nexport ANTHROPIC_BASE_URL={base_url}\n"
        "# <<< headroom persistent env <<<\n"
    )
PY

# Use the built image's Python CLI with the CI runner's Docker and loopback.
docker_socket=/var/run/docker.sock
docker run --rm --network host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c '%g' "${docker_socket}")" \
  --volume "$(command -v docker):/usr/local/bin/docker:ro" \
  --volume "${docker_socket}:${docker_socket}:ro" \
  --volume "${TMP_HOME}:/tmp/headroom-home" \
  --env HOME=/tmp/headroom-home --env "HEADROOM_WORKSPACE_DIR=${expected_workspace_dir}" \
  --env "HEADROOM_CONFIG_DIR=${expected_config_dir}" --env HEADROOM_OFFLINE=1 \
  --env HEADROOM_MIN_EVIDENCE=0 \
  --entrypoint python3 "${IMAGE}" -m headroom.cli install start --profile "${PROFILE}"
grep -Fx 'export ENABLE_TOOL_SEARCH=true' "${TMP_HOME}/.bashrc"
[[ "$(docker inspect --format "${container_state_format}" "${CONTAINER_NAME}")" == "${running_container}" ]]
cmp "${TMP_HOME}/docker-native.env" "${profile_dir}/docker-native.env"
check_learning_settings python-start-healthy 11 enabled

HEADROOM_MIN_EVIDENCE= restart_learning_settings
check_learning_settings restart-with-empty-override "" enabled
restart_learning_settings
check_learning_settings restart-without-override unset enabled

HEADROOM_MIN_EVIDENCE=11 apply_learning_settings --no-learn
check_learning_settings apply-with-no-learn 11 disabled

"${WRAPPER}" install remove --profile "${PROFILE}"
[[ ! -e "${HOME}/.headroom/deploy/${PROFILE}" ]]
