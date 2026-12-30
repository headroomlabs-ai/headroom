# Base images are written as literal tag@digest FROM lines so a re-pushed tag
# cannot change what CI and release builds run, and Dependabot (which does not
# expand ARGs) can refresh the digests. PYTHON_VERSION must match the python
# base images; the builder stage fails if it does not.
ARG PYTHON_VERSION=3.13
ARG PYTHON_SITE_PACKAGES=/usr/local/lib/python${PYTHON_VERSION}/site-packages

# ---- Build stage: compile native extensions, build wheel ----
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS builder

ARG PYTHON_VERSION
RUN actual="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" && \
    [ "$actual" = "${PYTHON_VERSION}" ] || { echo "PYTHON_VERSION=${PYTHON_VERSION} but the base image has Python $actual; update the FROM lines and PYTHON_VERSION together" >&2; exit 1; }

ARG PYTHON_SITE_PACKAGES
ARG HEADROOM_BUILD_VERSION=""

# build-essential / g++ for any C extension wheels uv may need to build
# from source. curl + ca-certificates are required by the rustup
# bootstrap below. patchelf for maturin's wheel-link repair on linux.
# No OpenSSL system deps required: the rustls-everywhere refactor
# eliminated `openssl-sys` from our build tree by switching fastembed
# to `hf-hub-rustls-tls` + `ort-download-binaries-rustls-tls`.
RUN apt-get update && \
  apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    curl \
    ca-certificates \
    patchelf \
  && rm -rf /var/lib/apt/lists/*

COPY docker/uv.txt /tmp/uv.txt
RUN python -m pip install --no-cache-dir --require-hashes --only-binary :all: -r /tmp/uv.txt

# Rust toolchain for the headroom._core extension. With single-wheel
# architecture (post-#355), `pip install -e .` invokes maturin via
# pyproject.toml's [build-system], which calls cargo. No more separate
# headroom-core-py package.
ENV CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:${PATH}
COPY scripts/install-rustup.sh /tmp/install-rustup.sh
RUN sh /tmp/install-rustup.sh -y --no-modify-path --profile minimal -c rustfmt -c clippy --default-toolchain 1.95.0

WORKDIR /build

# Copy the full set of files maturin needs to build the wheel: the root
# pyproject.toml + Cargo workspace + Rust crates + Python source. The
# uv install builds + installs the wheel in one shot.
COPY pyproject.toml uv.lock README.md README-pypi.md ./
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates/ crates/
COPY headroom/ headroom/

# The standalone Dockerfile must support every backend advertised by
# `headroom proxy --backend`, including Bedrock temporary/SSO credentials.
# Those credentials require botocore (GH #1551), supplied by [bedrock].
# [redis] backs the replica-shared stores: without it HEADROOM_COMPRESS_SESSION_STORE
# stops startup and HEADROOM_CCR_BACKEND=redis falls back to a per-process store.
ARG HEADROOM_EXTRAS=proxy,code,bedrock,redis
# Install the exact versions uv.lock resolved, not whatever the ranges in
# pyproject.toml allow today; the build backend is pinned the same way.
ARG MATURIN_VERSION=1.17.1
# `uv pip install` ignores [tool.uv] override-dependencies (uv.lock only), so
# pass them explicitly: the image gets the security overrides the lock has
# (pillow 13 over fastembed's <13 cap).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/target \
    python -c "exec('try: import tomllib\\nexcept ImportError: from pip._vendor import tomli as tomllib'); print('\\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['tool']['uv']['override-dependencies']))" > /tmp/overrides.txt && \
    uv export --frozen --no-dev --no-emit-project --no-hashes --format requirements-txt \
      $(printf '%s' "${HEADROOM_EXTRAS}" | tr ',' '\n' | sed 's/^/--extra /') > /tmp/constraints.txt && \
    printf 'maturin==%s\n' "${MATURIN_VERSION}" > /tmp/build-constraints.txt && \
    uv pip install --system --overrides /tmp/overrides.txt --constraints /tmp/constraints.txt \
      --build-constraints /tmp/build-constraints.txt ".[${HEADROOM_EXTRAS}]"

RUN --mount=type=bind,source=.,target=/context,readonly \
    HEADROOM_BUILD_VERSION="${HEADROOM_BUILD_VERSION}" PYTHON_SITE_PACKAGES="${PYTHON_SITE_PACKAGES}" python - <<'PY'
import hashlib
import os
from pathlib import Path


def git_revision(context: Path) -> str | None:
    git_dir = context / ".git"
    head_path = git_dir / "HEAD"
    if not head_path.exists():
        return None
    head = head_path.read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref_name = head.removeprefix("ref: ").strip()
        ref_path = git_dir / ref_name
        if ref_path.exists():
            head = ref_path.read_text(encoding="utf-8").strip()
        else:
            packed_refs = git_dir / "packed-refs"
            if not packed_refs.exists():
                return None
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                sha, _, name = line.partition(" ")
                if name.strip() == ref_name:
                    head = sha
                    break
            else:
                return None
    return head[:12] if len(head) >= 7 and all(c in "0123456789abcdef" for c in head.lower()) else None


def source_digest(root: Path) -> str:
    digest = hashlib.sha256()
    inputs = (
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "README-pypi.md",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates",
        "headroom",
    )
    for name in inputs:
        path = root / name
        if not path.exists():
            continue
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            digest.update(file.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(file.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()[:12]


build_version = os.environ["HEADROOM_BUILD_VERSION"].strip()
if not build_version:
    print("no Headroom build version override provided; using installed package metadata")
    raise SystemExit(0)
if build_version == "source-build":
    revision = git_revision(Path("/context"))
    build_version = (
        f"source-build+g{revision}"
        if revision
        else f"source-build+sha256.{source_digest(Path('/build'))}"
    )

package_dir = Path(os.environ["PYTHON_SITE_PACKAGES"]) / "headroom"
(package_dir / "_build_info.py").write_text(
    "BUILD_VERSION = " + repr(build_version) + "\n",
    encoding="utf-8",
)
print("baked Headroom build version: " + build_version)
PY

# Build-stage smoke check: verify the extension loads end-to-end inside
# the build image before we copy site-packages into the runtime image.
# If this fails, the runtime image would fail Phase A0's fail-loud
# startup check on every restart. Run from /tmp so cwd doesn't shadow
# site-packages with /build/headroom/ (which has no _core.so since
# maturin installed the .so into site-packages).
RUN cd /tmp && python -c "from headroom._core import DiffCompressor, SmartCrusher; \
    print(f'build-stage rust core verify OK: {DiffCompressor.__name__}, {SmartCrusher.__name__}')"

# Build-stage smoke check for the ast-grep binary (issue #3649). Both runtime
# stages COPY it out of /usr/local/bin, so a wheel that stopped shipping the
# executable would otherwise surface as a confusing "not found" deep in the
# runtime build instead of failing here. Executing it also proves this base
# image satisfies the binary's glibc floor.
RUN /usr/local/bin/ast-grep --version

# Build the native Rust reverse proxy binary and stage it for the runtime
# images (issue #976). These images already run "the proxy"; bundling the
# native `headroom-proxy` binary lets operators front the Python proxy with
# the Rust SigV4 / live-zone compression path from the same image. The
# binary is copied out of the cache-mounted target dir into a persistent
# path so the COPY in the runtime stages can pick it up.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release --locked --bin headroom-proxy && \
    cp target/release/headroom-proxy /usr/local/bin/headroom-proxy

# ---- Runtime stage (python-slim): supports root/nonroot via build arg ----
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS runtime-slim-base

ARG RUNTIME_USER=nonroot
ARG RUNTIME_HOME=/home/nonroot
ARG PYTHON_SITE_PACKAGES

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder ${PYTHON_SITE_PACKAGES} ${PYTHON_SITE_PACKAGES}
COPY --from=builder /usr/local/bin/headroom /usr/local/bin/headroom
# Native Rust reverse proxy binary (issue #976).
COPY --from=builder /usr/local/bin/headroom-proxy /usr/local/bin/headroom-proxy
# ast-grep binary from the ast-grep-cli wheel (issue #3649). That wheel ships
# real executables through the .data/scripts install scheme, so they land in
# /usr/local/bin and never inside site-packages: the site-packages COPY above
# drags the dist-info across and leaves the binaries behind. Nothing fails at
# build time, so the tool is only discovered missing when a feature that needs
# it refuses to start (`--intercept-tool-results`, issue #3649).
# The wheel's `sg` alias is deliberately not copied -- it would shadow Debian's
# /usr/bin/sg (shadow-utils set-group) and headroom resolves the tool by the
# name `ast-grep`.
COPY --from=builder /usr/local/bin/ast-grep /usr/local/bin/ast-grep

RUN mkdir -p /home/nonroot /data && \
    if [ "$RUNTIME_USER" = "nonroot" ]; then \
      groupadd --gid 1000 nonroot && \
      useradd --uid 1000 --gid nonroot --create-home nonroot && \
      mkdir -p /home/nonroot/.headroom && \
      chown -R nonroot:nonroot /data /home/nonroot; \
    else \
      mkdir -p /root/.headroom; \
    fi

USER ${RUNTIME_USER}
WORKDIR ${RUNTIME_HOME}

ENV HEADROOM_HOST=127.0.0.1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Declare ~/.headroom as a volume so Docker (and ACA) can attach persistent
# storage here.  Bare `docker run` gets an anonymous volume as a fallback so
# state is never silently written to the ephemeral container layer.
# RUNTIME_HOME defaults to /home/nonroot (the published image default); pass
# --build-arg RUNTIME_HOME=/root when building with RUNTIME_USER=root.
VOLUME ${RUNTIME_HOME}/.headroom

EXPOSE 8787

# Shell form so ${HEADROOM_PORT} expands at probe time: `headroom deploy
# --port N` sets it in the container env, and an exec-form CMD would keep
# probing 8787 and report a working deployment as unhealthy (issue #2432).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail --silent "http://127.0.0.1:${HEADROOM_PORT:-8787}/readyz"

ENTRYPOINT ["headroom", "proxy"]
# Keep host and port defaults in the CLI so HEADROOM_HOST and HEADROOM_PORT
# remain authoritative for the published image.

# Distroless has no shell, so the ~/.headroom state directory cannot be made
# with RUN there. Build it here and COPY it in with the right owner (#4443).
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS runtime-slim-state
RUN mkdir -p /state/.headroom

FROM gcr.io/distroless/python3-debian13@sha256:d8a7b1a5a8bacc87574b8e37fafaa834f87acfca20ee2cbeddda6f4c8fa4764d AS runtime-slim

ARG RUNTIME_USER=nonroot
ARG RUNTIME_HOME=/home/nonroot
ARG PYTHON_SITE_PACKAGES

COPY --from=builder ${PYTHON_SITE_PACKAGES} ${PYTHON_SITE_PACKAGES}
# Native Rust reverse proxy binary (issue #976).
COPY --from=builder /usr/local/bin/headroom-proxy /usr/local/bin/headroom-proxy
# ast-grep binary from the ast-grep-cli wheel (issue #3649). That wheel ships
# real executables through the .data/scripts install scheme, so they land in
# /usr/local/bin and never inside site-packages: the site-packages COPY above
# drags the dist-info across and leaves the binaries behind. Nothing fails at
# build time, so the tool is only discovered missing when a feature that needs
# it refuses to start (`--intercept-tool-results`, issue #3649).
# The wheel's `sg` alias is deliberately not copied -- it would shadow Debian's
# /usr/bin/sg (shadow-utils set-group) and headroom resolves the tool by the
# name `ast-grep`.
COPY --from=builder /usr/local/bin/ast-grep /usr/local/bin/ast-grep
# Owned by the runtime user so the volume below is writable (user and group
# are both named after RUNTIME_USER in the distroless image).
COPY --from=runtime-slim-state --chown=${RUNTIME_USER}:${RUNTIME_USER} /state/ ${RUNTIME_HOME}/

USER ${RUNTIME_USER}
WORKDIR /app

ENV HEADROOM_HOST=127.0.0.1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=${PYTHON_SITE_PACKAGES}

# Same persistent-state volume as the python-slim stage; pass
# --build-arg RUNTIME_HOME=/root when building with RUNTIME_USER=root.
VOLUME ${RUNTIME_HOME}/.headroom

EXPOSE 8787

# This stage is distroless, so there is no shell to expand ${HEADROOM_PORT}.
# Resolve the port inside Python instead, keeping exec form (issue #2432).
# `or` rather than a get() default so an empty HEADROOM_PORT falls back the
# same way `${HEADROOM_PORT:-8787}` does in the shell-form stage above.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python3", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.environ.get('HEADROOM_PORT') or '8787') + '/readyz', timeout=5)"]

ENTRYPOINT ["python3", "-m", "headroom.cli", "proxy"]
# Keep host and port defaults in the CLI so HEADROOM_HOST and HEADROOM_PORT
# remain authoritative for the published image.

# Default published image remains python-slim runtime
FROM runtime-slim-base AS runtime
