"""Output token shaping for proxied Anthropic and OpenAI Responses requests.

Headroom's transforms compress what goes INTO the model. This module is the
first request-side lever on what comes OUT of it. The proxy never generates
output tokens, so every lever here works by reshaping the request:

1. Verbosity steering — a deterministic instruction block appended to the
   TAIL of the system prompt (after any ``cache_control`` breakpoint, so the
   provider prefix cache is preserved). Five levels, from "no ceremony" to
   full caveman.

Safety rules (each prevents a concrete failure mode):
- Never toggle ``thinking.type`` — disabling thinking while history carries
  thinking blocks 400s on some models, and the toggle busts the messages
  cache tier.
- Steering text is byte-stable per level and applied idempotently, so
  repeated requests keep an identical prefix.

Turn classification is purely structural (block types, roles, ``is_error``
flags) — no content regexes or keyword patterns.

The same lever exists for the OpenAI Responses format (Codex et al.):
:func:`apply_responses_verbosity_steering` appends the byte-stable steering
block to the tail of the ``instructions`` string, and
:func:`shape_responses_request` is the Responses-format counterpart of
:func:`shape_request`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from headroom.proxy import output_savings, output_verbosity_policy, runtime_env
from headroom.proxy.output_steering import (
    apply_openai_chat_verbosity_steering,
    apply_openai_responses_verbosity_steering,
    apply_verbosity_steering,
    input_already_steered,
    replace_or_append_steering_block,
    steering_text,
)
from headroom.proxy.output_turn_policy import (
    TurnKind,
    classify_openai_responses_input,
    classify_turn,
)
from headroom.rollout import FeatureDecisionReason

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_VERBOSITY_LEVEL",
    "register_default_verbosity_level",
    "restore_steering_registry",
    "steering_registry_snapshot",
    "OutputShaperSettings",
    "ShapeResult",
    "TurnKind",
    "apply_openai_chat_verbosity_steering",
    "apply_openai_responses_verbosity_steering",
    "apply_verbosity_steering",
    "classify_openai_responses_input",
    "classify_turn",
    "resolve_verbosity_level",
    "shape_openai_chat_request",
    "shape_openai_responses_request",
    "shape_request",
    "steering_text",
]

_replace_or_append_steering_block = replace_or_append_steering_block


#: Level handed to an operator who turned the shaper on and said nothing else.
#: Three. Paired SWE-bench Verified runs (Claude Code 2.1.325, Opus 5.5, 49
#: tasks x 2 attempts against unsteered Claude Code) put L3 at -11.7% output
#: tokens (95% CI 7.3-16.1%) and -9.5% cost, solving the same tasks. A blind
#: judge playing the reviewer who must merge the change wanted a follow-up on
#: 14% of L3's final replies against 11% unsteered. L4 saved more (-21%) but
#: the judge wanted a follow-up on 20% of its replies against 3%, mostly for
#: dropped caveats, which is why it is not the default.
DEFAULT_VERBOSITY_LEVEL = 3


def register_default_verbosity_level(level: int) -> None:
    """Set the level used when ``HEADROOM_VERBOSITY_LEVEL`` is not set.

    Extension seam, alongside ``register_verbosity_text``: an extension that
    installs its own benchmarked text for a level can make that level the
    default. An operator's explicit ``HEADROOM_VERBOSITY_LEVEL`` still wins, and
    a proxy without the extension keeps core's default. Call it at startup:
    the level is read per request, and moving it mid-conversation rewrites
    the system-prompt tail, busting the prefix cache once. The setting is
    process-wide: every app in the process steers at it.
    """
    global DEFAULT_VERBOSITY_LEVEL
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 4:
        raise ValueError(f"default verbosity level must be an int in 0-4; got {level!r}")
    DEFAULT_VERBOSITY_LEVEL = level


#: What the three extension seams have registered: the default level
#: (:func:`register_default_verbosity_level`), each level's steering text
#: (``output_verbosity_policy.register_verbosity_text``) and the modelled savings
#: factors (``output_savings.register_modelled_factors``). A new seam belongs here.
SteeringRegistry = tuple[int, dict[int, str], dict[int, tuple[float, float]]]


def steering_registry_snapshot() -> SteeringRegistry:
    """Copy of everything the steering and savings seams can change."""
    return (
        DEFAULT_VERBOSITY_LEVEL,
        dict(output_verbosity_policy.VERBOSITY_LEVELS),
        dict(output_savings.MODELLED_REDUCTION),
    )


def restore_steering_registry(snapshot: SteeringRegistry) -> None:
    """Put the seams back as :func:`steering_registry_snapshot` found them.

    ``install_all`` uses this so an extension that raises after registering
    leaves nothing behind when it is skipped.
    """
    global DEFAULT_VERBOSITY_LEVEL
    level, texts, factors = snapshot
    DEFAULT_VERBOSITY_LEVEL = level
    output_verbosity_policy.VERBOSITY_LEVELS.clear()
    output_verbosity_policy.VERBOSITY_LEVELS.update(texts)
    output_savings.MODELLED_REDUCTION.clear()
    output_savings.MODELLED_REDUCTION.update(factors)


@dataclass(frozen=True)
class OutputShaperSettings:
    """Output-shaping settings with rollout enablement injected by the proxy."""

    enabled: bool = False
    # Read at construction, not import, so a level registered by an extension
    # applies to direct construction exactly as it does to from_env().
    verbosity_level: int = field(default_factory=lambda: DEFAULT_VERBOSITY_LEVEL)
    # False in ``mode="cache"``. Steering is the one lever that writes into the
    # provider prefix-cache key (it appends to the system-prompt tail, and on a
    # body with no system field it creates one). See
    # :func:`steering_allowed_for`.
    steering_enabled: bool = True

    @classmethod
    def from_env(
        cls, *, enabled: bool | None = None, steering_enabled: bool = True
    ) -> OutputShaperSettings:
        """Resolve tuning; running proxies always inject the resolved gate.

        ``None`` preserves the helper's direct-call compatibility for SDK/tests,
        but proxy request paths never use it and therefore never re-resolve the
        rollout alias.
        """
        if enabled is None:
            enabled = runtime_env.getenv("HEADROOM_OUTPUT_SHAPER", "").lower() in (
                "1",
                "true",
                "yes",
            )
        try:
            level = int(
                runtime_env.getenv("HEADROOM_VERBOSITY_LEVEL", str(DEFAULT_VERBOSITY_LEVEL))
            )
        except ValueError:
            level = DEFAULT_VERBOSITY_LEVEL
        level = max(0, min(4, level))
        return cls(
            enabled=enabled,
            verbosity_level=level,
            steering_enabled=steering_enabled,
        )


def output_holdout_fraction() -> float:
    """Fraction of conversations held out of shaping (``HEADROOM_OUTPUT_HOLDOUT``).

    Read live, like the other shaper knobs. Unset or unparseable means 0.0 (no
    holdout); :func:`~headroom.proxy.output_savings.assign_arm` clamps the range.
    """
    try:
        return float(runtime_env.getenv("HEADROOM_OUTPUT_HOLDOUT", "0") or "0")
    except ValueError:
        return 0.0


def shaper_enabled_for(config: Any) -> bool | None:
    """Resolve the output-shaper gate for a proxy config.

    Output shaping is deliberately independent of input compression — an
    operator can run ``optimize=False`` and still want terser responses, and
    the WS/Responses shaper tests pin that combination. So ``optimize`` does
    not veto shaping outright. What it vetoes is shaping that nobody asked
    for.

    Since the feature defaults on, ``optimize=False`` plus *no* explicit
    request means an operator who turned every transform off would silently
    start getting a steering block appended to their system-prompt tail — and
    on a request carrying no ``system`` field at all, would have one created.
    That breaks the byte-faithful forwarding invariant. So in that one
    combination the default loses:

    * enabled explicitly (``HEADROOM_OUTPUT_SHAPER=1``, ``HEADROOM_FEATURES``)
      → shape, whatever ``optimize`` says;
    * enabled only by default, with ``optimize=False`` → do not shape;
    * enabled only by default, with ``optimize=True`` → shape.

    Returns ``None`` when there is no rollout snapshot to consult, which
    preserves :meth:`OutputShaperSettings.from_env`'s env-var fallback for the
    SDK and test callers that construct a config without one.
    """
    rollout = getattr(config, "rollout", None)
    if rollout is None:
        return None
    try:
        decision = rollout.decision("proxy_output_shaper")
    except (KeyError, AttributeError):
        return None
    if not decision.enabled:
        return False
    if getattr(config, "optimize", True):
        return True
    return decision.reason is not FeatureDecisionReason.DEFAULT


def steering_allowed_for(config: Any) -> bool:
    """False when the proxy is in prefix-freezing cache mode.

    ``mode="cache"`` freezes prior turns specifically to keep the provider's
    prefix-cache key byte-stable (see ``ProxyConfig.mode``). Verbosity steering
    writes into that key, so a block that CHANGES there trades a large, certain
    cache cost for a small, uncertain output saving — the wrong side of a
    roughly 60x margin on a long context.

    This is the gate for the sources that can change mid-conversation. It is
    NOT the last word: :func:`resolve_verbosity_level` lets an explicitly
    pinned ``HEADROOM_VERBOSITY_LEVEL`` through even here, because a level
    fixed before startup is written into turn 1's prefix and never moves. See
    that function for the reasoning.
    """
    return getattr(config, "mode", None) != "cache"


#: Keys already warned about. Resolution runs on every request of every
#: conversation, so an unguarded warning would be one log line per turn.
_REPORTED: set[str] = set()


def _report_once(key: str, message: str, *args: Any) -> None:
    """Warn the first time only. Cleared by tests via ``_REPORTED.clear()``."""
    if key in _REPORTED:
        return
    _REPORTED.add(key)
    logger.warning(message, *args)


def _resolve_unpinned_level(settings: OutputShaperSettings) -> tuple[int, str]:
    """Resolve the level from the sources that can move under our feet.

    The controller rewrites its state file as it hunts, and ``verbosity.json``
    appears the moment someone runs ``learn --verbosity``. Both can therefore
    change mid-conversation, which is what makes them unsafe in cache mode.
    """
    try:
        from ..paths import workspace_dir

        ws = workspace_dir()
    except Exception:
        return settings.verbosity_level, "default"

    autotune = runtime_env.getenv("HEADROOM_VERBOSITY_AUTOTUNE", "").lower() in ("1", "true", "yes")
    if autotune:
        ctrl_path = ws / "verbosity_controller.json"
        if ctrl_path.exists():
            try:
                import json as _json

                level = int(
                    _json.loads(ctrl_path.read_text()).get("level", settings.verbosity_level)
                )
                return max(0, min(4, level)), "controller"
            except (OSError, ValueError):
                pass

    prof_path = ws / "verbosity.json"
    if prof_path.exists():
        try:
            import json as _json

            level = int(_json.loads(prof_path.read_text()).get("verbosity_level", -1))
            if 0 <= level <= 4:
                return level, "learned"
        except (OSError, ValueError):
            pass

    return settings.verbosity_level, "default"


def resolve_verbosity_level(settings: OutputShaperSettings) -> tuple[int, str]:
    """Resolve the live verbosity level and its source.

    Precedence:
      1. ``HEADROOM_VERBOSITY_LEVEL`` set explicitly → manual override.
      2. AIMD controller state (when ``HEADROOM_VERBOSITY_AUTOTUNE`` is on).
      3. Learned ``verbosity.json`` from ``learn --verbosity``.
      4. The settings default.

    Returns ``(level, source)``. Kept separate from :func:`shape_request` so the
    body-mutating core stays a pure function of an explicit level.

    Cache mode and the pinned level
    -------------------------------
    ``mode="cache"`` used to force this to ``0`` unconditionally, outranking
    even an explicit ``HEADROOM_VERBOSITY_LEVEL``. That guarded the right
    hazard with the wrong instrument.

    What costs a prefix cache is the steering block *changing* — appearing on a
    conversation already in flight, or moving between levels — because the
    block sits in the ``system`` array, which is inside the cached prefix of
    every message-level ``cache_control`` breakpoint the client sets. What does
    NOT cost anything is the block simply *being there*: :func:`shape_request`
    applies it on every request with no turn-kind gating, and the text is
    byte-stable per level and idempotent via the sentinel. So a level pinned in
    the environment before the proxy starts is written into turn 1's prefix and
    is byte-identical on every turn after it. The cache is established
    including the block and hits normally from then on; the only cost is the
    block's own tokens riding along in the cached prefix (~80 at L2, about
    $0.000024 per turn at Sonnet cache-read rates, against a measured ~700
    output tokens saved per turn — roughly 450x the other way).

    What matters is therefore not WHICH level, but whether it can move. Both
    sources that cannot move are allowed through in cache mode:

    * an explicit ``HEADROOM_VERBOSITY_LEVEL`` → ``env_pinned``
    * otherwise the settings level, fixed at startup → ``cache_mode_default``

    The second is what makes ``HEADROOM_OUTPUT_SHAPER=1`` sufficient on its
    own. The shaper is opt-in (see the ``proxy_output_shaper`` rollout spec, which
    deliberately does not default-enable it), so an enabled shaper is already an
    explicit request and there is nothing further to ask the operator for.

    The controller and the learned profile stay out of cache mode entirely —
    those are exactly the sources that rewrite themselves while conversations
    are open. Skipping them also spares the default mode two filesystem stats
    per request.
    """
    if runtime_env.getenv("HEADROOM_VERBOSITY_LEVEL"):
        return settings.verbosity_level, ("env" if settings.steering_enabled else "env_pinned")

    if not settings.steering_enabled:
        # Cache mode. The shaper is opt-in (see the ``proxy_output_shaper``
        # rollout spec), so an enabled shaper is already an explicit operator
        # act -- there is nothing further to ask for. Steer at the settings
        # level, which was fixed at startup and cannot move.
        #
        # The controller and the learned profile are deliberately NOT consulted
        # here. Both rewrite their files while conversations are open, and a
        # level that moves mid-conversation rewrites the system array, which
        # sits inside the cached prefix of every message-level cache_control
        # breakpoint. That is the bust this mode exists to prevent -- and
        # skipping the lookup also spares the default mode two filesystem stats
        # per request.
        if runtime_env.getenv("HEADROOM_VERBOSITY_AUTOTUNE", "").lower() in ("1", "true", "yes"):
            _report_once(
                "autotune_in_cache_mode",
                "OutputShaper: HEADROOM_VERBOSITY_AUTOTUNE is set but the AIMD controller is "
                "not consulted in cache mode — a level that moves mid-conversation busts the "
                "prefix cache. Steering at L%d. Set HEADROOM_MODE=token to autotune.",
                settings.verbosity_level,
            )
        return settings.verbosity_level, "cache_mode_default"

    return _resolve_unpinned_level(settings)


@dataclass
class ShapeResult:
    """What the shaper did to a request body."""

    changed: bool = False
    labels: list[str] | None = None

    def __post_init__(self) -> None:
        if self.labels is None:
            self.labels = []


def _latest_user_message_steering_level(items: Any) -> int | None:
    """The verbosity level whose block ends the newest user message in a Responses ``input``.

    Only the newest: an older prompt keeps its block for the rest of the
    conversation, so it says nothing about whether this turn was steered.
    The level is read from the block itself, so the savings booked for it are
    that level's, whatever this proxy is configured to send. None when the
    message carries no block, or one whose text matches no known level.
    """
    if isinstance(items, str):  # Responses accepts a bare string as one user message
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list):
        return None
    users = [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("role") == "user"
        and item.get("type") in (None, "message")
    ]
    if not users or not input_already_steered(users[-1:]):
        return None
    content = users[-1].get("content")
    parts = content if isinstance(content, list) else [{"text": content}]
    for part in parts:
        text = part.get("text") if isinstance(part, dict) else None
        if not isinstance(text, str):
            continue
        tail = text.rstrip()
        for level in sorted(output_verbosity_policy.VERBOSITY_LEVELS):
            block = steering_text(level)
            if block is not None and tail.endswith(block.rstrip()):
                return level
    return None


def shape_openai_responses_request(
    body: dict[str, Any],
    settings: OutputShaperSettings | None = None,
    level_override: int | None = None,
    *,
    credit_input_steering: bool = False,
) -> ShapeResult:
    """Apply OpenAI Responses output-shaping levers in place.

    ``credit_input_steering`` labels a turn an extension already steered in its
    newest user message as shaped. Only per-request callers (HTTP) may set it:
    a WebSocket session keeps one label list for all its turns, so a label
    credited there would carry over to later, unsteered turns.
    """
    if settings is None:
        settings = OutputShaperSettings.from_env()
    result = ShapeResult()
    if not settings.enabled:
        return result

    assert result.labels is not None  # __post_init__ guarantees

    level = settings.verbosity_level if level_override is None else level_override
    if level > 0 and apply_openai_responses_verbosity_steering(body, level):
        result.changed = True
        result.labels.append(f"output_shaper:verbosity:L{level}")
    elif level > 0 and credit_input_steering:
        # An extension may already have steered the user turn (Kiro rejects
        # ``instructions``, so headroom-kiro places the block there). The
        # request is shaped; without the label the output-savings ledger books
        # it as unshaped and saves nothing.
        steered_level = _latest_user_message_steering_level(body.get("input"))
        if steered_level is not None:
            result.labels.append(f"output_shaper:verbosity:L{steered_level}")

    return result


def is_side_call(client: str | None, body: dict[str, Any]) -> bool:
    """True for a helper request Claude Code makes beside the conversation.

    Titles, checks and summaries carry no tools, and most answers are a few
    tokens, so the steering block costs more than it can save. A conversation
    always declares tools, so this never flips within one.
    """
    return client == "claude-code" and not body.get("tools")


def shape_request(
    body: dict[str, Any],
    settings: OutputShaperSettings | None = None,
    level_override: int | None = None,
) -> ShapeResult:
    """Apply all output-shaping levers to an Anthropic request body in place.

    ``level_override`` supersedes ``settings.verbosity_level`` when given — the
    handler passes the level resolved by :func:`resolve_verbosity_level` (learned
    profile / controller / env) so the body-mutating core stays level-agnostic.
    """
    if settings is None:
        settings = OutputShaperSettings.from_env()
    result = ShapeResult()
    if not settings.enabled:
        return result

    assert result.labels is not None  # __post_init__ guarantees this

    level = settings.verbosity_level if level_override is None else level_override
    if level > 0 and apply_verbosity_steering(body, level):
        result.changed = True
        result.labels.append(f"output_shaper:verbosity:L{level}")

    return result


def shape_openai_chat_request(
    body: dict[str, Any],
    settings: OutputShaperSettings | None = None,
    level_override: int | None = None,
) -> ShapeResult:
    """Apply output-shaping levers to an OpenAI chat/completions body in place.

    The chat counterpart of :func:`shape_request`. Chat carries the system
    prompt as a ``role: "system"`` message, so verbosity steering uses the
    chat-specific injector.
    """
    if settings is None:
        settings = OutputShaperSettings.from_env()
    result = ShapeResult()
    if not settings.enabled:
        return result

    assert result.labels is not None  # __post_init__ guarantees this

    level = settings.verbosity_level if level_override is None else level_override
    if level > 0 and apply_openai_chat_verbosity_steering(body, level):
        result.changed = True
        result.labels.append(f"output_shaper:verbosity:L{level}")

    return result


# ---------------------------------------------------------------------------
# OpenAI Responses format (Codex, /v1/responses HTTP + WebSocket)
# ---------------------------------------------------------------------------

# Trailing ``input`` item types that represent tool output coming back to the
# model — the Responses counterpart of an Anthropic ``tool_result`` block.
_RESPONSES_TOOL_OUTPUT_TYPES = frozenset(
    {
        "custom_tool_call_output",
        "function_call_output",
        "local_shell_call_output",
        "apply_patch_call_output",
    }
)


def _responses_tool_output_is_error(item: dict[str, Any]) -> bool:
    """Structural error sniff on a Responses tool-output item.

    The Responses format has no ``is_error`` flag, but agent harnesses encode
    failure structurally in the ``output`` payload: a JSON object with a
    nonzero ``exit_code``, ``success: false``, or a truthy ``error`` field.
    Only those JSON fields are inspected — never prose content.
    """
    output = item.get("output")
    data: Any = output
    if isinstance(output, str):
        stripped = output.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return False
        try:
            data = json.loads(stripped)
        except (ValueError, TypeError):
            return False
    if not isinstance(data, dict):
        return False
    # Direct fields, plus the common {"output": ..., "metadata": {...}} nesting.
    scopes: list[dict[str, Any]] = [data]
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        scopes.append(metadata)
    for scope in scopes:
        exit_code = scope.get("exit_code")
        if isinstance(exit_code, int) and exit_code != 0:
            return True
        if scope.get("success") is False:
            return True
        if scope.get("error"):
            return True
    return False


def classify_responses_turn(input_data: Any) -> TurnKind:
    """Classify a Responses request's turn from its ``input`` field.

    Mirrors :func:`classify_turn` semantics on the Responses item list: the
    trailing run of tool-output items decides the turn. A trailing user
    message is a new ask; tool outputs are mechanical unless any carries a
    structural error marker. Purely structural — item types and JSON fields,
    no content regexes.
    """
    if isinstance(input_data, str):
        return TurnKind.NEW_USER_ASK if input_data.strip() else TurnKind.UNKNOWN
    if not isinstance(input_data, list) or not input_data:
        return TurnKind.UNKNOWN

    saw_tool_output = False
    saw_error = False
    for item in reversed(input_data):
        if not isinstance(item, dict):
            return TurnKind.UNKNOWN
        itype = item.get("type")
        if itype in _RESPONSES_TOOL_OUTPUT_TYPES:
            saw_tool_output = True
            if _responses_tool_output_is_error(item):
                saw_error = True
            continue
        # First non-tool-output item ends the trailing run.
        if saw_tool_output:
            break
        if itype == "message" or (itype is None and "role" in item):
            role = item.get("role")
            if role == "user":
                return TurnKind.NEW_USER_ASK
            return TurnKind.UNKNOWN
        return TurnKind.UNKNOWN

    if saw_error:
        return TurnKind.ERROR_CONTINUATION
    if saw_tool_output:
        return TurnKind.MECHANICAL_CONTINUATION
    return TurnKind.UNKNOWN


def apply_responses_verbosity_steering(body: dict[str, Any], level: int) -> bool:
    """Append the steering block to the tail of ``instructions``.

    ``instructions`` is the Responses cache hot zone: the appended block is
    byte-stable per level, so within a conversation every shaped turn sends
    identical instructions bytes and the provider prefix cache stays hot
    after the first shaped turn (the same contract as the Anthropic
    system-tail append).
    """
    return apply_openai_responses_verbosity_steering(body, level)


def shape_responses_request(
    body: dict[str, Any],
    settings: OutputShaperSettings | None = None,
    level_override: int | None = None,
) -> ShapeResult:
    """Apply all output-shaping levers to a Responses payload in place.

    The Responses counterpart of :func:`shape_request`: same settings, same
    labels, same level-resolution contract.
    """
    return shape_openai_responses_request(body, settings, level_override)
