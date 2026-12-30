"""Pure key policy for proxy semantic response cache."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
from collections.abc import Mapping
from typing import Any

from headroom.proxy.internal_header_policy import (
    INTERNAL_HEADER_PREFIX,
    MEMORY_SCOPE_HEADERS,
    is_credential_header,
)

logger = logging.getLogger(__name__)

# Per-process key for the cache partition HMAC. The semantic response cache is
# an in-memory, per-process structure, so the partition only has to be stable
# for this process's lifetime; a fresh random key means a partition id can
# never be computed (or brute-forced from a guessed credential) outside it.
_PARTITION_KEY = secrets.token_bytes(32)

# A header carries caller credentials or selects the billed account when the
# shared credential-header rule matches it (``authorization``,
# ``proxy-authorization``, ``cookie``, ``x-api-key``, ...) or its name ends in
# one of these tokens (``x-goog-api-key``, ``chatgpt-account-id``,
# ``openai-organization``, ``openai-project``, ...). Every such header the
# handlers forward upstream must be in the partition. Matching by shape rather
# than by a fixed provider list keeps new providers partitioned by default.
_CREDENTIAL_HEADER_RE = re.compile(
    r"(^|[-_])(api[-_]?key|key|token|secret|account|account[-_]id|organization|project)$"
)
# Per-request nonces that match the credential shape but identify nothing: a
# fresh value per call would make every request a unique partition.
_NON_CREDENTIAL_HEADERS = frozenset({"idempotency-key", "x-idempotency-key"})
# ``MEMORY_SCOPE_HEADERS`` (x-headroom-user-id / project-id / cwd) are also
# partitioned unconditionally: carrying them means the caller participates in
# scoped memory/project routing, and fail-closed fragments those entries rather
# than risking cross-scope reuse. Requests without them keep their old keys.
ANONYMOUS_PARTITION = "anon"


def _is_credential_header(name: str) -> bool:
    # ``x-headroom-*`` headers (including the proxy's own token, which the
    # security gate has already removed) never reach the upstream, so they
    # never identify the upstream account.
    lowered = name.lower()
    if lowered.startswith(INTERNAL_HEADER_PREFIX) or lowered in _NON_CREDENTIAL_HEADERS:
        return False
    return is_credential_header(lowered) or bool(_CREDENTIAL_HEADER_RE.search(lowered))


def compute_cache_partition(
    headers: Mapping[str, str] | Any,
    *,
    principal: str | None = None,
    memory_scope: str | None = None,
) -> str:
    """Return the response-cache partition for one caller.

    Two requests may share a cached response only when they present the same
    provider credentials / account selectors, the same authenticated principal,
    and the same memory scope (when one is supplied). The partition is an HMAC
    under a per-process random key, never a plain hash, so it cannot be used to
    confirm a guessed credential.

    Requests with no caller credential, principal, or memory scope (the proxy
    supplies the operator's key) share the ``anon`` partition: they are billed
    to, and answered by, the same account.
    """
    material: list[tuple[str, str]] = []
    items: list[tuple[Any, Any]] = list(headers.items()) if hasattr(headers, "items") else []
    for name, value in items:
        lowered = str(name).lower()
        if value and (_is_credential_header(str(name)) or lowered in MEMORY_SCOPE_HEADERS):
            material.append(("h:" + lowered, str(value).strip()))
    if principal:
        material.append(("principal", principal))
    if memory_scope:
        material.append(("memory_scope", memory_scope))
    if not material:
        return ANONYMOUS_PARTITION
    material.sort()
    digest = hmac.new(
        _PARTITION_KEY, json.dumps(material, separators=(",", ":")).encode(), hashlib.sha256
    ).hexdigest()
    return "p_" + digest[:32]


def compute_request_cache_partition(
    request: Any,
    *,
    memory_scope: str | None = None,
) -> str | None:
    """Partition for a live proxy request: credentials + principal + memory scope.

    Returns ``None`` when an installed identity resolver raises or returns no
    principal. The caller must then bypass the response cache (no lookup, no
    store): falling back to the credential-only partition would let tenants
    sharing one operator key read each other's cached responses.
    """
    from headroom.proxy.identity import resolve_authenticated_principal

    try:
        principal = resolve_authenticated_principal(request)
    except Exception:
        logger.warning(
            "Identity resolver could not establish a principal; "
            "bypassing the response cache for this request",
            exc_info=True,
        )
        return None
    headers = getattr(request, "headers", None) or {}
    return compute_cache_partition(headers, principal=principal, memory_scope=memory_scope)


# Fields whose value is opaque, model-visible payload rather than request
# structure: tool call arguments, JSON Schema bodies, and their literal values.
# ``cache_control`` inside them is application data, not a transport directive,
# so it must stay in the key — two requests that differ there can generate
# different completions (see #4272).
_LITERAL_PAYLOAD_FIELDS = frozenset(
    {
        "arguments",  # OpenAI/Anthropic tool call arguments (and its JSON string)
        "const",
        "default",
        "enum",
        "example",
        "examples",
        "input",  # Anthropic tool_use input
        "input_schema",  # Anthropic tool definition
        "parameters",  # OpenAI tool definition
        "properties",  # JSON Schema property names and their schemas
        "schema",  # OpenAI response_format json_schema
        "text",  # content-block text, when a client sends it as structured data
    }
)


def strip_cache_control(obj: Any) -> Any:
    """Drop transport prompt-cache annotations, preserving literal payloads.

    ``cache_control`` is overloaded: on a content block, a ``system`` entry or a
    tool definition it is a caching directive the provider never feeds to the
    model, so it must not fragment the key; inside tool arguments or a JSON
    Schema it is ordinary application data whose value can change the
    completion, so stripping it would alias two different requests onto one
    cached response (see #4272). Recursion therefore stops at the payload
    fields listed in ``_LITERAL_PAYLOAD_FIELDS`` and continues everywhere else.
    """
    if isinstance(obj, dict):
        return {
            k: v if k in _LITERAL_PAYLOAD_FIELDS else strip_cache_control(v)
            for k, v in obj.items()
            if k != "cache_control"
        }
    if isinstance(obj, list):
        return [strip_cache_control(item) for item in obj]
    return obj


# JSON Schema keywords whose value is instance data, not a schema: a mapping in
# them is application data, so a ``properties`` key there is not a property map.
_SCHEMA_DATA_KEYWORDS = frozenset({"const", "default", "enum", "example", "examples"})

# JSON Schema keywords whose value maps application-chosen names to subschemas:
# their keys are names, never keywords, so every value is walked as a schema.
_NAMED_SCHEMA_MAPS = frozenset(
    {"$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties"}
)

# Key of the property-order record in the serialized key. Shaping fields arrive
# as keyword arguments, so they are identifiers and can never use this name.
_PROPERTY_ORDER_KEY = "property-order"


def _property_orders(obj: Any, path: tuple[str | int, ...] = ()) -> list[list[Any]]:
    """Record the order of every JSON Schema ``properties`` mapping under ``obj``.

    The key is serialized with ``sort_keys``, which is right for request
    structure but drops the order of a schema's ``properties``, and structured
    outputs emit an object's keys in the order its schema lists them (within the
    required and optional groups). The serialized payload is left as it is, so
    literal values keep their JSON types; this returns ``[path, names]`` for each
    property map instead, walking other mappings in sorted key order so their
    own order is still ignored. Values of ``const``/``default``/``enum``/
    ``example(s)`` are data and are not walked; the entries of ``properties``,
    ``$defs`` and the other named-subschema maps are walked by value, whatever
    their names.
    """
    orders: list[list[Any]] = []
    if isinstance(obj, dict):
        for key in sorted(obj):
            value = obj[key]
            if key == "properties" and isinstance(value, dict):
                orders.append([[*path, key], list(value)])
                for name in sorted(value):
                    orders += _property_orders(value[name], (*path, key, name))
            elif key in _NAMED_SCHEMA_MAPS and isinstance(value, dict):
                for name in sorted(value):
                    orders += _property_orders(value[name], (*path, key, name))
            elif key not in _SCHEMA_DATA_KEYWORDS:
                orders += _property_orders(value, (*path, key))
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            orders += _property_orders(item, (*path, index))
    return orders


def compute_semantic_cache_key(
    messages: list[dict],
    model: str,
    *,
    partition: str,
    **key_fields: Any,
) -> str:
    """Compute a stable cache key from request content and shaping fields.

    ``cache_control`` is stripped from ``messages`` as well as the shaping
    fields: at request-structure positions it is a prompt-caching directive for
    the upstream provider that never changes the generated completion, so a
    moved breakpoint must not fragment the key. Messages are the primary key
    component and, on the Anthropic path, the most common place a client (e.g.
    Claude Code) moves a breakpoint between turns, so leaving them un-stripped
    defeated the strip for the field that matters most.

    Opaque payload keeps its ``cache_control``-named fields: inside tool inputs,
    tool schemas, and ``const``/``default``/``enum`` values that name is
    application data the model sees, so requests differing there must not share
    a key (see :func:`strip_cache_control`).

    In the shaping fields, the order of each JSON Schema ``properties`` mapping
    is recorded next to the payload (see :func:`_property_orders`): a
    structured-output schema or a tool input schema whose properties are
    reordered asks for a differently ordered reply, so it must not be served the
    cached one. Requests whose shaping fields hold no ``properties`` mapping
    keep the key they had before the record existed.

    ``partition`` (see :func:`compute_cache_partition`) is mandatory: a shared
    proxy must never answer one caller from another caller's cached response.
    """
    if not partition:
        raise ValueError("semantic cache key requires a caller partition")
    fields = {k: strip_cache_control(v) for k, v in key_fields.items()}
    payload: dict[str, Any] = {
        "partition": partition,
        "model": model,
        "messages": strip_cache_control(messages),
        **fields,
    }
    property_orders = _property_orders(fields)
    if property_orders:
        payload[_PROPERTY_ORDER_KEY] = property_orders
    normalized = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(normalized.encode()).hexdigest()[:32]
