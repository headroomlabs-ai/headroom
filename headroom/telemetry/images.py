"""Content-free facts about the images a request adds, for the session beacon.

Answers "who sends images, how big, in what form" without the image: each image
becomes a media type, a source kind, where it sat in the request, its size in
bytes and its pixel dimensions. Dimensions are read from the file header only
(the first bytes of the base64 payload), so nothing is decoded as an image and
no pixel data is touched.

One walker covers every request shape the proxy forwards:

* Anthropic Messages -- ``{"type": "image", "source": {...}}``, including inside
  ``tool_result`` content (a screenshot or image file read by a tool).
* OpenAI Chat -- ``{"type": "image_url", "image_url": {"url": ...}}``.
* OpenAI Responses -- ``input_image`` (``image_url`` or ``file_id``) and the
  ``computer_screenshot`` in a ``computer_call_output``.
* Gemini -- ``inlineData`` / ``fileData`` parts, including inside a
  ``functionResponse``.

An agent resends its whole history every turn, so only the items after the
last assistant item are walked: the ones this turn added. That keeps an image
from being counted once per turn for the rest of the session, and keeps the
walk proportional to the turn rather than to the transcript.
"""

from __future__ import annotations

import base64
import binascii
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# PNG, GIF and WebP keep their dimensions in the first 30 bytes. A JPEG keeps
# them in its SOF segment, after any EXIF block, which is almost always inside
# the first 64KB -- so only a JPEG pays for the larger decode.
_SHORT_HEADER_B64_CHARS = 44  # 33 bytes
_JPEG_HEADER_B64_CHARS = 64 * 1024 * 4 // 3

# Bounded walk: a request body is client-controlled, so depth and the number of
# images described are capped rather than trusted.
_MAX_DEPTH = 8
MAX_NEW_IMAGES = 64

_ASSISTANT_ROLES = frozenset({"assistant", "model"})
_ASSISTANT_ITEM_TYPES = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "computer_call",
        "local_shell_call",
        "web_search_call",
        "reasoning",
    }
)
_IMAGE_TYPES = frozenset({"image", "image_url", "input_image", "computer_screenshot"})
_TOOL_RESULT_TYPES = frozenset(
    {"tool_result", "function_call_output", "custom_tool_call_output", "computer_call_output"}
)
_GEMINI_IMAGE_KEYS = ("inlineData", "inline_data", "fileData", "file_data")
_KNOWN_MEDIA = frozenset({"png", "jpeg", "gif", "webp"})
# JPEG markers with no length field: TEM, RST0-RST7 and SOI.
_JPEG_STANDALONE = frozenset({0x01, *range(0xD0, 0xD9)})
# Start-of-frame markers carry the dimensions. C4 (DHT), C8 (JPG) and CC (DAC)
# share the range but are not frames.
_JPEG_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


@dataclass(frozen=True)
class ImageFact:
    """One image, described without its content."""

    media: str  # png | jpeg | gif | webp | other
    source: str  # base64 | url | file | other
    origin: str  # message | tool_result
    nbytes: int  # decoded size; 0 when the bytes are not in the request
    width: int  # 0 when unknown
    height: int


def scan_request(items: Any) -> tuple[ImageFact, ...]:
    """Describe the images this turn added to a request.

    ``items`` is the request's ``messages`` (Anthropic, OpenAI Chat), ``input``
    (Responses) or ``contents`` (Gemini). Anything else has no images.
    """
    if not isinstance(items, list):
        return ()
    # A final assistant message is a prefill (Anthropic lets the caller start
    # the reply), not a completed turn, so it does not end the new part.
    last = len(items)
    if last and isinstance(items[-1], dict) and items[-1].get("role") in _ASSISTANT_ROLES:
        last -= 1
    first_new = 0
    for index, item in enumerate(items[:last]):
        if isinstance(item, dict) and (
            item.get("role") in _ASSISTANT_ROLES or item.get("type") in _ASSISTANT_ITEM_TYPES
        ):
            first_new = index + 1
    facts: list[ImageFact] = []
    for block, origin in _find_images(items[first_new:last], "message", 0):
        if len(facts) >= MAX_NEW_IMAGES:
            break
        facts.append(_describe(block, origin))
    return tuple(facts)


def _find_images(node: Any, origin: str, depth: int) -> Iterable[tuple[dict[str, Any], str]]:
    """Yield every image block under ``node`` with where it sat."""
    if depth > _MAX_DEPTH:
        return
    if isinstance(node, list):
        for child in node:
            yield from _find_images(child, origin, depth + 1)
        return
    if not isinstance(node, dict):
        return
    if node.get("type") in _IMAGE_TYPES:
        yield node, origin
        return
    if any(key in node for key in _GEMINI_IMAGE_KEYS):
        # Gemini uses the same part for every attachment; a PDF or audio file
        # is not an image. A part with no MIME type is kept: it is usually one.
        mime = _gemini_mime(node)
        if not mime or mime.startswith("image/"):
            yield node, origin
        return
    if node.get("type") in _TOOL_RESULT_TYPES or node.get("role") == "tool":
        origin = "tool_result"
    response = node.get("functionResponse") or node.get("function_response")
    if isinstance(response, dict):
        origin, node = "tool_result", response
    for key in ("content", "parts", "output"):
        child = node.get(key)
        if isinstance(child, (list, dict)):
            yield from _find_images(child, origin, depth + 1)


def _gemini_mime(part: dict[str, Any]) -> str:
    """The declared MIME type of a Gemini inline or file part, lowercased."""
    for key in _GEMINI_IMAGE_KEYS:
        data = part.get(key)
        if isinstance(data, dict):
            return str(data.get("mimeType") or data.get("mime_type") or "").lower()
    return ""


def _describe(block: dict[str, Any], origin: str) -> ImageFact:
    """Reduce one image block to its facts."""
    declared, data, source = _payload(block)
    if data is None:
        return ImageFact(_media_slug(declared), source, origin, 0, 0, 0)
    sniffed, width, height = _sniff(data)
    return ImageFact(
        sniffed or _media_slug(declared), source, origin, _decoded_size(data), width, height
    )


def _payload(block: dict[str, Any]) -> tuple[str, str | None, str]:
    """(declared media type, base64 data or None, source kind) for one block."""
    kind = block.get("type")
    if kind == "image":
        src = block.get("source")
        if isinstance(src, dict):
            if src.get("type") == "base64":
                return str(src.get("media_type") or ""), _str(src.get("data")), "base64"
            if src.get("type") in ("url", "file"):
                return "", None, str(src["type"])
        return "", None, "other"
    if kind in _IMAGE_TYPES:
        url = block.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str):
            return _data_url(url)
        if block.get("file_id"):
            return "", None, "file"
        return "", None, "other"
    inline = block.get("inlineData") or block.get("inline_data")
    if isinstance(inline, dict):
        mime = inline.get("mimeType") or inline.get("mime_type") or ""
        return str(mime), _str(inline.get("data")), "base64"
    file_data = block.get("fileData") or block.get("file_data")
    if isinstance(file_data, dict):
        mime = file_data.get("mimeType") or file_data.get("mime_type") or ""
        return str(mime), None, "file"
    return "", None, "other"


def _data_url(url: str) -> tuple[str, str | None, str]:
    """Split a ``data:image/png;base64,...`` URL; anything else is a remote URL."""
    if not url.startswith("data:"):
        return "", None, "url"
    head, _, data = url.partition(",")
    mime = head[5:].split(";", 1)[0]
    if not head.endswith(";base64"):
        return mime, None, "other"
    return mime, data, "base64"


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _media_slug(declared: str) -> str:
    """``image/png`` -> ``png``; anything outside the closed set -> ``other``."""
    sub = declared.lower().rpartition("/")[2]
    sub = "jpeg" if sub == "jpg" else sub
    return sub if sub in _KNOWN_MEDIA else "other"


def _decoded_size(data: str) -> int:
    """Bytes the base64 string decodes to, without decoding it. Line breaks,
    which some SDKs wrap base64 with, are not data."""
    chars = len(data) - data.count("\n") - data.count("\r")
    padding = len(data.rstrip("\r\n")) - len(data.rstrip("=\r\n"))
    return (chars - padding) * 3 // 4


def _decode_prefix(data: str, chars: int) -> bytes:
    """Decode roughly the first ``chars`` base64 characters, or b"" if invalid."""
    # Slack for line breaks, which are stripped before the length is cut to a
    # multiple of four.
    prefix = "".join(data[: chars + chars // 38 + 4].split())[:chars]
    prefix = prefix[: len(prefix) - len(prefix) % 4]
    try:
        return base64.b64decode(prefix)
    except (binascii.Error, ValueError):
        return b""


def _sniff(data: str) -> tuple[str | None, int, int]:
    """(media type, width, height) from the header; zeros when unreadable."""
    header = _decode_prefix(data, _SHORT_HEADER_B64_CHARS)
    try:
        if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
            width, height = struct.unpack(">II", header[16:24])
            return "png", width, height
        if header[:6] in (b"GIF87a", b"GIF89a") and len(header) >= 10:
            width, height = struct.unpack("<HH", header[6:10])
            return "gif", width, height
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            return ("webp", *_webp_size(header))
        if header[:2] == b"\xff\xd8":
            return ("jpeg", *_jpeg_size(_decode_prefix(data, _JPEG_HEADER_B64_CHARS)))
    except struct.error:
        pass
    return None, 0, 0


def _webp_size(header: bytes) -> tuple[int, int]:
    chunk = header[12:16]
    if chunk == b"VP8X" and len(header) >= 30:
        width = int.from_bytes(header[24:27], "little") + 1
        height = int.from_bytes(header[27:30], "little") + 1
        return width, height
    if chunk == b"VP8L" and len(header) >= 25:
        bits = int.from_bytes(header[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 " and len(header) >= 30:
        width, height = struct.unpack("<HH", header[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return 0, 0


def _jpeg_size(header: bytes) -> tuple[int, int]:
    index = 2
    while index + 9 <= len(header):
        if header[index] != 0xFF:
            return 0, 0
        marker = header[index + 1]
        if marker == 0xFF:  # fill byte
            index += 1
        elif marker in _JPEG_STANDALONE:
            index += 2
        elif marker in _JPEG_SOF:
            height, width = struct.unpack(">HH", header[index + 5 : index + 9])
            return width, height
        else:
            (length,) = struct.unpack(">H", header[index + 2 : index + 4])
            index += 2 + length
    return 0, 0
