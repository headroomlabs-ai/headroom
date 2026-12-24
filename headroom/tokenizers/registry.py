"""Tokenizer registry for universal model support.

Provides automatic tokenizer selection based on model name with
support for multiple backends and custom tokenizers.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils import remember_bounded
from .base import TokenCounter
from .estimator import EstimatingTokenCounter, FallbackTokenCounter

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# Model pattern matching for tokenizer selection
# Order matters - more specific patterns first
MODEL_PATTERNS: list[tuple[str, str]] = [
    # OpenAI models -> tiktoken
    (r"^gpt-5", "tiktoken"),
    (r"^gpt-4o", "tiktoken"),
    (r"^chatgpt-4o-", "tiktoken"),
    (r"^gpt-4", "tiktoken"),
    (r"^gpt-3\.5", "tiktoken"),
    (r"^o1", "tiktoken"),
    (r"^o3", "tiktoken"),
    (r"^o4", "tiktoken"),
    (r"^text-embedding", "tiktoken"),
    (r"^text-davinci", "tiktoken"),
    (r"^code-", "tiktoken"),
    (r"^davinci", "tiktoken"),
    (r"^curie", "tiktoken"),
    (r"^babbage", "tiktoken"),
    (r"^ada", "tiktoken"),
    # Anthropic models -> real BPE proxy (Claude's tokenizer is private; priced
    # against tiktoken o200k_base for consistent, monotone counts — see
    # _create_anthropic)
    (r"^claude-", "anthropic"),
    # Llama family -> huggingface (when available)
    (r"^llama", "huggingface"),
    (r"^meta-llama", "huggingface"),
    (r"^codellama", "huggingface"),
    # Mistral family -> official mistral tokenizer
    (r"^mistral", "mistral"),
    (r"^mixtral", "mistral"),
    (r"^codestral", "mistral"),
    (r"^ministral", "mistral"),
    (r"^pixtral", "mistral"),
    # Google models -> estimation (Gemini uses SentencePiece)
    (r"^gemini", "google"),
    (r"^palm", "google"),
    # Cohere models -> estimation
    (r"^command", "cohere"),
    # Moonshot Kimi (K2 / K2.7 code). No public BPE we can load offline, so use
    # a calibrated estimator like Claude/Gemini. Matched with a leading ``.*`` so
    # every serving form resolves: the Fireworks body model
    # ``accounts/fireworks/models/kimi-...``, the litellm slug
    # ``fireworks_ai/kimi-...``, and the native ``moonshotai/kimi-...``.
    (r".*moonshot", "moonshot"),
    (r".*kimi", "moonshot"),
    # Open models commonly served via OpenAI-compatible APIs
    (r"^phi-", "huggingface"),
    (r"^qwen", "huggingface"),
    (r"^deepseek", "huggingface"),
    (r"^yi-", "huggingface"),
    (r"^falcon", "huggingface"),
    (r"^mpt-", "huggingface"),
    (r"^starcoder", "huggingface"),
    (r"^codegen", "huggingface"),
]


def _name_candidates(model_lower: str) -> tuple[str, ...]:
    """Progressively-unwrapped forms of a model name, most specific first.

    Every entry in :data:`MODEL_PATTERNS` is anchored with ``^``, which is right
    for a bare model id and wrong for the wrapped ids gateways actually send. A
    name like ``bedrock/anthropic.claude-sonnet-4-6-v1:0`` matched nothing and
    fell through to the char estimator instead of the Claude counter — measured
    deviation on identical text: +15% English, -33% JSON, -38% logs. Affected
    every ``bedrock/``, ``vertex_ai/``, ``openrouter/``, ``anthropic/``,
    ``azure/``, ``groq/`` and ``litellm/`` form, plus Bedrock's bare
    ``anthropic.claude-…`` and its ``us.``/``eu.``/``apac.`` region variants.

    Yielding candidates rather than rewriting the name keeps the exact-match case
    first, so no currently-correct resolution can change.
    """
    seen: list[str] = []

    def add(name: str) -> None:
        if name and name not in seen:
            seen.append(name)

    add(model_lower)
    # Strip provider path segments left-to-right: openrouter/anthropic/claude-x
    # yields anthropic/claude-x then claude-x.
    rest = model_lower
    while "/" in rest:
        rest = rest.split("/", 1)[1]
        add(rest)
    # Bedrock dotted ids: [region.]vendor.model
    for candidate in list(seen):
        parts = candidate.split(".")
        for i in range(1, len(parts)):
            add(".".join(parts[i:]))
    return tuple(seen)


class TokenizerRegistry:
    """Registry for tokenizer instances and factories.

    Supports:
    - Automatic tokenizer selection based on model name
    - Custom tokenizer registration
    - Multiple backends (tiktoken, huggingface, estimation)
    - Lazy loading of tokenizer dependencies

    Example:
        # Auto-detect tokenizer
        tokenizer = TokenizerRegistry.get("gpt-4o")

        # Register custom tokenizer
        TokenizerRegistry.register("my-model", my_tokenizer)

        # Use specific backend
        tokenizer = TokenizerRegistry.get("llama-3", backend="huggingface")
    """

    # Singleton registry instance
    _instance: TokenizerRegistry | None = None

    # Registered tokenizers (model -> tokenizer instance)
    _tokenizers: dict[str, TokenCounter] = {}

    # Registered factories (backend -> factory function)
    _factories: dict[str, Callable[[str], TokenCounter]] = {}

    # Registered model factories (model -> factory function)
    _model_factories: dict[str, Callable[[str], TokenCounter]] = {}

    # Cache for auto-detected tokenizers, least-recently-used first. ``model``
    # is the ``model`` field of a proxied request body, so the entry count is
    # capped (#4479): each entry owns its own TokenCountCache, and a client
    # sending a new name per request must not grow this without limit. Real
    # traffic uses a handful of models, far below the cap.
    _cache: dict[str, TokenCounter] = {}
    _CACHE_MAXSIZE = 64

    # Operator-configured model -> tiktoken encoding, lowercased (``openai.
    # encodings`` in HEADROOM_MODEL_LIMITS / models.json; the mapping
    # OpenAIProvider honours). Read once on first use, also when it is empty or
    # malformed; clear_cache() re-reads it.
    _configured_encodings: dict[str, str] | None = None

    # Operator-configured model name/prefix -> local tokenizer file or model
    # directory, lowercased (top-level ``tokenizers`` in the same sources).
    # Read in the same pass as the encodings; clear_cache() re-reads it.
    _configured_tokenizer_files: dict[str, str] | None = None

    def __new__(cls) -> TokenizerRegistry:
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init_factories()
        return cls._instance

    def _init_factories(self) -> None:
        """Initialize default tokenizer factories."""
        self._factories = {
            "tiktoken": self._create_tiktoken,
            "huggingface": self._create_huggingface,
            "anthropic": self._create_anthropic,
            "google": self._create_google,
            "cohere": self._create_cohere,
            "mistral": self._create_mistral,
            "moonshot": self._create_moonshot,
            "estimation": self._create_estimation,
        }
        self._model_factories = {}

    @classmethod
    def get(
        cls,
        model: str,
        backend: str | None = None,
        fallback: bool = True,
    ) -> TokenCounter:
        """Get tokenizer for a model.

        Args:
            model: Model name (e.g., 'gpt-4o', 'claude-3-sonnet').
            backend: Force specific backend ('tiktoken', 'huggingface', etc.).
                    If None, auto-detects based on model name.
            fallback: If True, fall back to estimation on errors.

        Returns:
            TokenCounter instance for the model.

        Raises:
            ValueError: If backend not found and fallback=False.
        """
        registry = cls()
        model_lower = model.lower()

        # Check for explicitly registered tokenizer
        if model_lower in registry._tokenizers:
            return registry._tokenizers[model_lower]

        # Check cache
        cache_key = f"{model_lower}:{backend or 'auto'}"
        cached = registry._cache.get(cache_key)
        if cached is not None:
            remember_bounded(registry._cache, cache_key, cached, cls._CACHE_MAXSIZE)
            return cached

        uses_model_factory = backend is None and model_lower in registry._model_factories

        # Create tokenizer
        try:
            if uses_model_factory:
                tokenizer = registry._model_factories[model_lower](model)
            else:
                tokenizer = registry._create_tokenizer(model, backend)
            remember_bounded(registry._cache, cache_key, tokenizer, cls._CACHE_MAXSIZE)
            return tokenizer
        except Exception as e:
            if fallback:
                logger.warning(
                    f"Failed to create tokenizer for {model}: {e}. Falling back to estimation."
                )
                tokenizer = FallbackTokenCounter()
                if not uses_model_factory:
                    remember_bounded(registry._cache, cache_key, tokenizer, cls._CACHE_MAXSIZE)
                return tokenizer
            raise ValueError(f"No tokenizer available for {model}: {e}") from e

    @classmethod
    def register(
        cls,
        model: str,
        tokenizer: TokenCounter | None = None,
        factory: Callable[[str], TokenCounter] | None = None,
    ) -> None:
        """Register a tokenizer or factory for a model.

        Args:
            model: Model name to register.
            tokenizer: Pre-instantiated tokenizer instance.
            factory: Factory function that creates tokenizer for model.

        Raises:
            ValueError: If neither tokenizer nor factory provided.
        """
        registry = cls()
        model_lower = model.lower()

        if tokenizer is not None:
            registry._tokenizers[model_lower] = tokenizer
            registry._model_factories.pop(model_lower, None)
        elif factory is not None:
            registry._model_factories[model_lower] = factory
            registry._tokenizers.pop(model_lower, None)
        else:
            raise ValueError("Must provide either tokenizer or factory")

        # Clear cache for this model
        keys_to_remove = [k for k in registry._cache if k.startswith(model_lower)]
        for key in keys_to_remove:
            del registry._cache[key]

    @classmethod
    def register_backend(
        cls,
        backend: str,
        factory: Callable[[str], TokenCounter],
    ) -> None:
        """Register a backend factory.

        Args:
            backend: Backend name.
            factory: Factory function (model: str) -> TokenCounter.
        """
        registry = cls()
        registry._factories[backend] = factory

    @classmethod
    def list_backends(cls) -> list[str]:
        """List available backends."""
        registry = cls()
        return list(registry._factories.keys())

    @classmethod
    def list_registered(cls) -> list[str]:
        """List explicitly registered models."""
        registry = cls()
        return list(dict.fromkeys((*registry._tokenizers, *registry._model_factories)))

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the tokenizer cache."""
        registry = cls()
        registry._cache.clear()
        TokenizerRegistry._configured_encodings = None
        TokenizerRegistry._configured_tokenizer_files = None
        # A fixed or replaced file must be read again, not served from cache.
        from .huggingface import _load_local_tokenizer

        _load_local_tokenizer.cache_clear()

    def _configured_encoding(self, model: str) -> str | None:
        """Return the operator-configured tiktoken encoding for ``model``, if any.

        A gateway alias such as ``my-model`` -> ``cl100k_base`` names a real
        vocabulary the registry cannot infer from the name. Proxy handlers and
        the pipeline both count with the registry, so the mapping has to be
        honoured here for it to govern compression gates and savings alike.

        Only the encodings section is read: every model's counter is resolved
        through here, so a malformed ``pricing`` or ``context_limits`` entry
        must not turn Claude or Gemini into the generic estimator.
        """
        from ..model_limits import configured_encoding

        encodings, _ = self._operator_settings()
        return configured_encoding(model, encodings)

    @staticmethod
    def _operator_settings() -> tuple[dict[str, str], dict[str, str]]:
        """The operator's (encodings, tokenizer files), read together once.

        Read on first use, also when empty or malformed; clear_cache() resets
        both so the next call re-reads the configuration.
        """
        # One read of each class attribute: a concurrent clear_cache() resets them.
        encodings = TokenizerRegistry._configured_encodings
        files = TokenizerRegistry._configured_tokenizer_files
        if encodings is None or files is None:
            from ..model_limits import load_tokenizer_settings

            encodings, files = load_tokenizer_settings()
            TokenizerRegistry._configured_encodings = encodings
            TokenizerRegistry._configured_tokenizer_files = files
        return encodings, files

    def _configured_tokenizer(self, model: str) -> TokenCounter | None:
        """A counter on the operator's local tokenizer file for ``model``, if any.

        Inference providers serve open models under their own names, which the
        built-in mapping cannot resolve (and air-gapped hosts cannot download).
        The operator names the file their serving engine already loads; the
        request's model name only selects among configured entries, so no
        request can make Headroom read a path or fetch a repository. A file that
        cannot be loaded warns once and returns None: the model keeps its
        built-in counter.
        """
        from ..model_limits import configured_tokenizer_file

        _, files = self._operator_settings()
        path = configured_tokenizer_file(model, files)
        if path is None:
            return None

        from .huggingface import HuggingFaceTokenizer, _load_local_tokenizer

        if _load_local_tokenizer(path) is None:
            return None
        return HuggingFaceTokenizer(model, tokenizer_file=path)

    def _create_tokenizer(
        self,
        model: str,
        backend: str | None,
    ) -> TokenCounter:
        """Create tokenizer for model.

        Args:
            model: Model name.
            backend: Backend to use (or None for auto-detect).

        Returns:
            TokenCounter instance.
        """
        if backend is None:
            # The operator's exact tokenizer beats every inferred one.
            configured = self._configured_tokenizer(model)
            if configured is not None:
                return configured
            backend = self._detect_backend(model)

        factory = self._factories.get(backend)
        if factory is None:
            raise ValueError(f"Unknown backend: {backend}")

        return factory(model)

    def _create_mistral(self, model: str) -> TokenCounter:
        """Create Mistral tokenizer using official mistral-common."""
        try:
            from .mistral import MistralTokenizer, is_mistral_available

            if is_mistral_available():
                return MistralTokenizer(model)
        except ImportError:
            pass

        logger.warning(
            "mistral-common not installed for Mistral tokenizer. "
            "Install with: pip install mistral-common"
        )
        return FallbackTokenCounter()

    def _detect_backend(self, model: str) -> str:
        """Detect best backend for model.

        Args:
            model: Model name.

        Returns:
            Backend name.
        """
        model_lower = model.lower()

        # An operator mapping names the vocabulary outright; it beats any
        # name pattern, as it does in OpenAIProvider.
        if self._configured_encoding(model_lower) is not None:
            return "tiktoken"

        for candidate in _name_candidates(model_lower):
            for pattern, backend in MODEL_PATTERNS:
                if re.match(pattern, candidate):
                    return backend

        # Default to estimation for unknown models
        return "estimation"

    def _create_tiktoken(self, model: str) -> TokenCounter:
        """Create tiktoken-based tokenizer.

        Forces the (bounded) encoding load up front so a stalled vocab download
        falls back to estimation instead of hanging later inside a request (GH #956).
        An operator-configured encoding for ``model`` wins over name inference.
        """
        try:
            from .tiktoken_counter import (
                TiktokenCounter,
                TiktokenLoadError,
                get_encoding_for_model,
                load_encoding,
            )

            encoding = self._configured_encoding(model)
            try:
                load_encoding(encoding or get_encoding_for_model(model))
            except TiktokenLoadError as exc:
                logger.warning("tiktoken unavailable (%s); using estimation.", exc)
                return FallbackTokenCounter()
            return TiktokenCounter(model, encoding=encoding)
        except ImportError:
            logger.warning("tiktoken not installed. Install with: pip install tiktoken")
            return FallbackTokenCounter()

    def _create_huggingface(self, model: str) -> TokenCounter:
        """Create HuggingFace-based tokenizer."""
        try:
            from .huggingface import HuggingFaceTokenizer

            return HuggingFaceTokenizer(model)
        except ImportError:
            logger.warning(
                "transformers not installed for HuggingFace tokenizer. "
                "Install with: pip install transformers"
            )
            return FallbackTokenCounter()
        except Exception as e:
            logger.warning(f"Failed to load HuggingFace tokenizer for {model}: {e}")
            return FallbackTokenCounter()

    def _create_anthropic(self, model: str) -> TokenCounter:
        """Create Anthropic (Claude) tokenizer.

        Anthropic's tokenizer isn't public. Rather than a character-ratio
        estimate — whose chars-per-token flips with the detected content type
        (JSON 3.2 / code 3.5 / English 4.0), so compressing text can appear to
        *increase* tokens and two components disagree on the same bytes — price
        Claude against a real BPE (tiktoken ``o200k_base``) as a stable, monotone
        proxy. It is not Claude's exact vocab, but it is deterministic,
        consistent before/after, and within ~10-20% of Claude's real counts —
        which is what compression ratios and context-pressure gating need. Falls
        back to the character estimator if the tiktoken vocab can't be loaded.
        """
        try:
            from .tiktoken_counter import (
                TiktokenCounter,
                TiktokenLoadError,
                load_encoding,
            )

            try:
                load_encoding("o200k_base")
            except TiktokenLoadError:
                logger.info("tiktoken o200k_base unavailable for %s; using char estimator", model)
                return EstimatingTokenCounter(chars_per_token=3.5)
            return TiktokenCounter(model, encoding="o200k_base")
        except Exception:  # pragma: no cover - defensive; keep counting alive
            return EstimatingTokenCounter(chars_per_token=3.5)

    def _create_google(self, model: str) -> TokenCounter:
        """Create Google tokenizer.

        Gemini uses SentencePiece which isn't easily accessible.
        We use estimation calibrated for Gemini models.
        """
        # Gemini models use ~4 chars per token
        return EstimatingTokenCounter(chars_per_token=4.0)

    def _create_cohere(self, model: str) -> TokenCounter:
        """Create Cohere tokenizer.

        Cohere has its own tokenizer, we use estimation.
        """
        return EstimatingTokenCounter(chars_per_token=4.0)

    def _create_moonshot(self, model: str) -> TokenCounter:
        """Create Moonshot/Kimi tokenizer.

        Kimi (K2 / K2.7-code) ships no BPE we can load in the offline proxy
        image, so — like Claude/Gemini/Cohere — we use a calibrated fixed-ratio
        estimator. 3.1 chars/token was measured against Fireworks'
        provider-reported ``prompt_tokens`` on a SWE-bench Kimi-K2.7-code run
        (172,906 content chars -> 55,863 reported tokens = 3.10 chars/tok). The
        default adaptive estimator effectively uses ~3.63 on that (code-dense)
        content and so under-counted Kimi by ~20%, which starved the compression
        size-gates. Slightly over-counting (lower ratio) is the safe direction
        here: it makes the router MORE likely to compress, never less.
        """
        return EstimatingTokenCounter(chars_per_token=3.1)

    def _create_estimation(self, model: str) -> TokenCounter:
        """Create estimation-based tokenizer."""
        return FallbackTokenCounter()


# Convenience functions
def get_tokenizer(
    model: str,
    backend: str | None = None,
    fallback: bool = True,
) -> TokenCounter:
    """Get tokenizer for a model.

    This is the main entry point for getting tokenizers.

    Args:
        model: Model name (e.g., 'gpt-4o', 'claude-3-sonnet').
        backend: Force specific backend ('tiktoken', 'huggingface', etc.).
        fallback: If True, fall back to estimation on errors.

    Returns:
        TokenCounter instance.

    Example:
        tokenizer = get_tokenizer("gpt-4o")
        tokens = tokenizer.count_text("Hello, world!")
    """
    return TokenizerRegistry.get(model, backend, fallback)


def register_tokenizer(
    model: str,
    tokenizer: TokenCounter | None = None,
    factory: Callable[[str], TokenCounter] | None = None,
) -> None:
    """Register a custom tokenizer for a model.

    Args:
        model: Model name.
        tokenizer: Tokenizer instance.
        factory: Factory function.

    Example:
        # Register instance
        register_tokenizer("my-model", MyTokenizer())

        # Register factory
        register_tokenizer("my-model", factory=lambda m: MyTokenizer(m))
    """
    TokenizerRegistry.register(model, tokenizer, factory)


def list_supported_models() -> dict[str, str]:
    """List models with known tokenizer mappings.

    Returns:
        Dict mapping model pattern to backend.
    """
    return dict(MODEL_PATTERNS)
