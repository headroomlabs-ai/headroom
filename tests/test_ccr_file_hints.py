"""The path or URL in a file hint must be readable up to the next whitespace."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from headroom.ccr_files import FileRetrieval
from headroom.ccr_http import GatewayRetrieval

HASH = "0123456789ab"
# Every way a compressor writes a marker that becomes a file hint.
MARKER_SHAPES = [
    f"[50 lines compressed to 5. Retrieve more: hash={HASH}]",
    f"[Read content stale. Retrieve original: hash={HASH}]",
    f"# 3 bodies compressed. Retrieve more: hash={HASH}.",
    f"<<ccr:{HASH}>>",
    f'{{"blob":"<<ccr:{HASH},base64,4.5KB>>"}}',
    f'["<<ccr:{HASH} 100_rows_offloaded>>"]',
    f"… 9 more items <<ccr:{HASH} 9_items_offloaded>>,next",
    f"<<ccr:{HASH}>><<ccr:{HASH}>>",
    f"Retrieve more: hash={HASH}\ntail",
]
ORIGINAL = "row of the original output\n" * 200


@pytest.mark.parametrize("folder", ["ccr", "my files [v2]"])
@pytest.mark.parametrize("shape", MARKER_SHAPES)
def test_file_path_in_hint_ends_at_whitespace(tmp_path: Path, shape: str, folder: str) -> None:
    root = tmp_path / folder
    files = FileRetrieval(root, root)

    text = files.render(ORIGINAL, shape)

    hints = text.count("Read full output: ")
    path = re.escape(f"Read full output: {root}/") + r"[a-f0-9]{64}\.txt(?=\s|$)"
    assert hints and len(re.findall(path, text)) == hints, text
    if shape.startswith(("{", '["')):
        json.loads(text)


@pytest.mark.parametrize("shape", MARKER_SHAPES)
def test_gateway_url_in_hint_resolves_up_to_whitespace(tmp_path: Path, shape: str) -> None:
    files = GatewayRetrieval(
        tmp_path / "ccr", Path("."), base_url="https://gateway.example", secret=b"s"
    )
    with files.bind_owner("alice"):
        text = files.render(ORIGINAL, shape)

    urls = re.findall(r"https://gateway\.example/v1/ccr/(\S+)", text)
    assert urls and all(files.read("alice", h, 0, None) == ORIGINAL.encode() for h in urls), text


def test_hint_bytes() -> None:
    """Sent to the provider: a change here rewrites every open conversation once."""
    files = FileRetrieval(Path("/ccr"), Path("/ccr"))
    name = hashlib.sha256(ORIGINAL.encode()).hexdigest() + ".txt"

    assert files.preview(ORIGINAL, f"[cut. Retrieve more: hash={HASH}]") == (
        f"[cut. Read full output: /ccr/{name} ]"
    )
    assert files.preview(ORIGINAL, f"Retrieve more: hash={HASH}\n") == (
        f"Read full output: /ccr/{name}\n"
    )


@pytest.mark.parametrize("space", ["", " "])
def test_old_and_new_hints_are_still_recognized(space: str) -> None:
    from headroom.transforms.compression_units import _CCR_MARKER_RE
    from headroom.transforms.content_router import _is_already_compressed

    hint = f"[cut. Read full output: /ccr/{'a' * 64}.txt{space}]"

    assert _is_already_compressed(hint)
    assert _CCR_MARKER_RE.search(hint)


def test_hash_marker_is_untouched_without_file_retrieval() -> None:
    from headroom.providers.anthropic import AnthropicProvider
    from headroom.transforms.content_router import ContentRouter

    log = "\n".join(f"2026-01-01T00:00:00Z INFO batch {i} processed" for i in range(500))
    history = [{"role": "tool", "tool_call_id": "c1", "content": log}]
    tokenizer = AnthropicProvider().get_token_counter("claude-sonnet-4-5")

    text = ContentRouter().apply(history, tokenizer, protect_recent=0).messages[0]["content"]

    assert re.search(r"Retrieve (?:more|original): hash=[a-f0-9]{12,24}\]", text), text[-200:]
