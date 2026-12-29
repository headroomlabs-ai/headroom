"""Tests for code structure handler."""

from unittest.mock import patch

import pytest

from headroom.compression.handlers.code_handler import (
    CodeStructureHandler,
    _check_tree_sitter,
    is_tree_sitter_available,
)

requires_tree_sitter = pytest.mark.skipif(
    not is_tree_sitter_available(),
    reason="tree-sitter-language-pack not installed",
)


class TestCanHandle:
    @pytest.fixture
    def handler(self):
        return CodeStructureHandler()

    def test_detects_python(self, handler):
        assert handler.can_handle("def foo():\n    pass\n") is True

    def test_detects_javascript(self, handler):
        assert handler.can_handle("function foo() { return 1; }") is True

    def test_rejects_prose(self, handler):
        assert handler.can_handle("This is a plain sentence.") is False


class TestRegexFallback:
    """Regex path runs regardless of tree-sitter availability."""

    @pytest.fixture
    def handler(self):
        return CodeStructureHandler(use_tree_sitter=False)

    def test_python_signature_preserved_body_compressible(self, handler):
        code = "def hello(name: str) -> str:\n    message = name\n    return message\n"
        result = handler.get_mask(code, language="python")

        assert result.metadata["parser"] == "regex"
        sig = "def hello(name: str) -> str:"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        body_char = code.index("message = name")
        assert result.mask.mask[body_char] is False

    def test_python_import_preserved(self, handler):
        code = "import os\n\nx = 1\n"
        result = handler.get_mask(code, language="python")
        assert all(result.mask.mask[i] for i in range(len("import os")))


class TestLanguageDetection:
    @pytest.fixture
    def handler(self):
        return CodeStructureHandler()

    def test_detects_python(self, handler):
        code = "import os\n\nclass Foo:\n    def method(self):\n        pass\n"
        assert handler._detect_language(code) == "python"

    def test_detects_go(self, handler):
        code = 'package main\n\nimport (\n\t"fmt"\n)\n\nfunc main() {\n}\n'
        assert handler._detect_language(code) == "go"

    def test_detects_rust(self, handler):
        code = "use std::io;\n\npub fn main() {\n    let mut x = 1;\n}\n"
        assert handler._detect_language(code) == "rust"

    def test_detects_perl(self, handler):
        code = "use strict;\npackage Foo;\n\nsub greet {\n    my $name = shift;\n    return $name;\n}\n"
        assert handler._detect_language(code) == "perl"

    def test_falls_back_to_default(self):
        handler = CodeStructureHandler(default_language="javascript")
        assert handler._detect_language("plain words only here") == "javascript"


class TestRegexFallbackLanguages:
    """Signature/import preservation on the regex path across languages."""

    @pytest.fixture
    def handler(self):
        return CodeStructureHandler(use_tree_sitter=False)

    def test_go_func_signature_preserved(self, handler):
        code = "func Add(a int, b int) int {\n\treturn a + b\n}\n"
        result = handler.get_mask(code, language="go")
        sig = "func Add(a int, b int)"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

    def test_rust_fn_signature_preserved(self, handler):
        code = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
        result = handler.get_mask(code, language="rust")
        sig = "pub fn add(a: i32, b: i32)"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

    def test_typescript_interface_preserved(self, handler):
        code = "interface Shape {\n  area(): number;\n}\n\nconst x = 1;\n"
        result = handler.get_mask(code, language="typescript")
        sig = "interface Shape"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

    def test_javascript_arrow_function_preserved(self, handler):
        code = "const add = (a, b) => {\n  return a + b;\n};\n"
        result = handler.get_mask(code, language="javascript")
        sig = "const add = (a, b) =>"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

    def test_exported_js_ts_signatures_preserved_in_regex_fallback(self, handler):
        js = "export default function compute(x) {\n  const y = x + 1;\n  return y;\n}\n"
        res_js = handler.get_mask(js, language="javascript")
        sig_js = "export default function compute(x)"
        start = js.index(sig_js)
        assert all(res_js.mask.mask[i] for i in range(start, start + len(sig_js)))
        bstart = js.index("const y = x + 1;")
        assert not any(res_js.mask.mask[i] for i in range(bstart, bstart + len("const y = x + 1;")))

        ts = "export abstract class Runner {\n  run() {\n    const z = 2;\n  }\n}\n"
        res_ts = handler.get_mask(ts, language="typescript")
        sig_ts = "export abstract class Runner"
        start_ts = ts.index(sig_ts)
        assert all(res_ts.mask.mask[i] for i in range(start_ts, start_ts + len(sig_ts)))

    def test_perl_sub_signature_preserved(self, handler):
        code = "sub add {\n    my ($a, $b) = @_;\n    return $a + $b;\n}\n"
        result = handler.get_mask(code, language="perl")
        sig = "sub add"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

    def test_perl_use_import_preserved(self, handler):
        code = "use strict;\nuse warnings;\n\nmy $x = 1;\n"
        result = handler.get_mask(code, language="perl")
        assert all(result.mask.mask[i] for i in range(len("use strict")))

    def test_regex_confidence_lower_than_tree_sitter(self, handler):
        result = handler.get_mask("def f():\n    pass\n", language="python")
        assert result.confidence == 0.7


class TestAvailabilityProbe:
    """_check_tree_sitter must exercise a real parse, not just an import."""

    def test_abi_mismatch_returns_false(self):
        import types

        import headroom.compression.handlers.code_handler as mod

        mod._tree_sitter_available = None

        fake_ts = types.ModuleType("tree_sitter")

        class FakeParser:
            def __setattr__(self, name, value):
                if name == "language":
                    raise RuntimeError("ABI mismatch")
                super().__setattr__(name, value)

        fake_ts.Parser = FakeParser

        fake_pack = types.ModuleType("tree_sitter_language_pack")
        fake_pack.get_language = lambda name: object()

        with patch.dict(
            "sys.modules",
            {
                "tree_sitter": fake_ts,
                "tree_sitter_language_pack": fake_pack,
            },
        ):
            result = _check_tree_sitter()
        assert result is False
        mod._tree_sitter_available = None

    @requires_tree_sitter
    def test_healthy_install_returns_true(self):
        import headroom.compression.handlers.code_handler as mod

        mod._tree_sitter_available = None
        assert _check_tree_sitter() is True
        mod._tree_sitter_available = None


class TestEdgeCases:
    @pytest.fixture
    def handler(self):
        return CodeStructureHandler()

    def test_empty_content(self, handler):
        result = handler.get_mask("")
        assert result.confidence == 0.0
        assert result.metadata.get("empty") is True

    def test_whitespace_only_content(self, handler):
        result = handler.get_mask("   \n\n  ")
        assert result.metadata.get("empty") is True

    def test_unknown_language_regex_no_patterns(self):
        """A language with no regex patterns yields an all-compressible
        mask rather than raising."""
        handler = CodeStructureHandler(use_tree_sitter=False)
        code = "BEGIN\n  WRITELN('hello')\nEND.\n"
        result = handler.get_mask(code, language="pascal")
        assert not any(result.mask.mask)

    def test_mask_length_matches_content(self, handler):
        code = "def f():\n    return 1\n"
        result = handler.get_mask(code, language="python")
        assert len(result.mask.mask) == len(code)


@requires_tree_sitter
class TestTreeSitterContainers:
    """Container bodies must stay compressible (signature-only spans).

    Regression: class_definition / decorated_definition / impl_item were
    marked structural over their FULL span, so every method body inside a
    class (i.e. most real code) was preserved and compression no-opped at
    confidence 0.95.
    """

    @pytest.fixture
    def handler(self):
        return CodeStructureHandler()

    def test_class_method_bodies_compressible(self, handler):
        code = (
            "class Foo:\n"
            "    def method_a(self):\n"
            "        body_line_a = 1\n"
            "        return body_line_a\n"
            "\n"
            "    def method_b(self):\n"
            "        body_line_b = 2\n"
            "        return body_line_b\n"
        )
        result = handler.get_mask(code, language="python")
        assert result.metadata["parser"] == "tree-sitter"

        # Class signature and method signatures preserved
        assert all(result.mask.mask[i] for i in range(len("class Foo:")))
        sig = "def method_a(self):"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        # Method bodies compressible
        for body in ("body_line_a = 1", "body_line_b = 2"):
            start = code.index(body)
            assert not any(result.mask.mask[i] for i in range(start, start + len(body))), (
                f"method body {body!r} must be compressible"
            )

    def test_decorated_function_body_compressible(self, handler):
        code = "@decorator\ndef decorated():\n    body_line = 4\n    return body_line\n"
        result = handler.get_mask(code, language="python")

        # Decorator and signature preserved
        assert all(result.mask.mask[i] for i in range(len("@decorator")))
        sig = "def decorated():"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        # Body compressible
        start = code.index("body_line = 4")
        assert not any(result.mask.mask[i] for i in range(start, start + len("body_line = 4"))), (
            "decorated function body must be compressible"
        )

    def test_module_function_body_compressible(self, handler):
        code = "def standalone():\n    body_line = 3\n    return body_line\n"
        result = handler.get_mask(code, language="python")

        start = code.index("body_line = 3")
        assert not any(result.mask.mask[i] for i in range(start, start + len("body_line = 3")))

    def test_rust_impl_method_bodies_compressible(self, handler):
        code = (
            "struct Foo { x: i32 }\n"
            "impl Foo {\n"
            "    fn method(&self) -> i32 {\n"
            "        let body_line = 5;\n"
            "        body_line\n"
            "    }\n"
            "}\n"
        )
        result = handler.get_mask(code, language="rust")

        # impl signature preserved
        start = code.index("impl Foo")
        assert all(result.mask.mask[i] for i in range(start, start + len("impl Foo")))

        # method body compressible
        start = code.index("let body_line = 5;")
        assert not any(
            result.mask.mask[i] for i in range(start, start + len("let body_line = 5;"))
        ), "impl method body must be compressible"

    def test_concurrent_parsing_uses_tree_sitter(self, handler):
        """Parsers must be thread-local.

        Regression: parsers were cached in a process-global dict and
        shared across threads. tree-sitter Parser objects are pyo3
        unsendable — touching one from a non-creator thread panics (or
        raises, dropping the handler to the regex fallback). Parsing
        from a thread pool must succeed on the tree-sitter path in
        every thread.
        """
        from concurrent.futures import ThreadPoolExecutor

        code = "class Foo:\n    def m(self):\n        x = 1\n        return x\n"

        def work(_: int) -> str:
            result = handler.get_mask(code, language="python")
            return str(result.metadata["parser"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            parsers = list(pool.map(work, range(16)))

        assert parsers == ["tree-sitter"] * 16, (
            f"all threads must parse via tree-sitter, got: {set(parsers)}"
        )

    def test_non_ascii_content_mask_alignment(self, handler):
        """Byte offsets must be converted to char offsets.

        Regression: tree-sitter reports byte offsets into the UTF-8
        encoding, but the mask is char-indexed. Multi-byte characters
        (here: accents + an emoji, 9 extra bytes) shifted every later
        span, preserving the wrong characters.
        """
        code = (
            "# café münü 🎉 comment\n"
            "def target(x: int) -> int:\n"
            "    body_value = 9\n"
            "    return body_value\n"
        )
        result = handler.get_mask(code, language="python")

        sig = "def target(x: int) -> int:"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig))), (
            "signature after non-ASCII content must be exactly preserved"
        )

        bstart = code.index("body_value = 9")
        assert not any(
            result.mask.mask[i] for i in range(bstart, bstart + len("body_value = 9"))
        ), "body after non-ASCII content must stay compressible"

    def test_preservation_ratio_sane_for_class_code(self, handler):
        """A class with substantial method bodies should NOT preserve
        everything — the whole point of the handler."""
        body = "\n".join(f"        line_{i} = {i}" for i in range(20))
        code = f"class Big:\n    def method(self):\n{body}\n        return 0\n"
        result = handler.get_mask(code, language="python")
        assert result.preservation_ratio < 0.5, (
            f"class code preserved {result.preservation_ratio:.0%} — "
            "container bodies are leaking into the structural mask"
        )

    @pytest.mark.parametrize("language", ["javascript", "typescript"])
    def test_exported_function_body_compressible(self, handler, language):
        """export_statement must not mark exported function bodies structural."""
        body = "\n".join(f"  const step_{i} = {i} + 1;" for i in range(10))
        code = f"export function compute(x) {{\n{body}\n  return x;\n}}\n"
        result = handler.get_mask(code, language=language)
        assert result.metadata["parser"] == "tree-sitter"

        sig = "export function compute(x)"
        start = code.index(sig)
        assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        bstart = code.index("const step_0 = 0 + 1;")
        assert not any(
            result.mask.mask[i] for i in range(bstart, bstart + len("const step_0 = 0 + 1;"))
        ), f"exported {language} function body must stay compressible"
        assert result.preservation_ratio < 0.5

    @pytest.mark.parametrize("language", ["javascript", "typescript"])
    def test_export_default_class_and_method_bodies_compressible(self, handler, language):
        """export default class preserves class/method signatures, not method bodies."""
        body = "\n".join(f"    const line_{i} = {i};" for i in range(10))
        code = f"export default class Service {{\n  run(input) {{\n{body}\n    return input;\n  }}\n}}\n"
        result = handler.get_mask(code, language=language)
        assert result.metadata["parser"] == "tree-sitter"

        for sig in ("export default class Service", "run(input)"):
            start = code.index(sig)
            assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        bstart = code.index("const line_0 = 0;")
        assert not any(
            result.mask.mask[i] for i in range(bstart, bstart + len("const line_0 = 0;"))
        ), f"exported {language} class method body must stay compressible"
        assert result.preservation_ratio < 0.5

    def test_exported_typescript_arrow_and_abstract_class_bodies_compressible(self, handler):
        """Exported TS arrow functions and abstract classes keep signatures, compress bodies."""
        code = (
            "export const transform = (value: string): string => {\n"
            "  const trimmed = value.trim();\n"
            "  return trimmed.toUpperCase();\n"
            "};\n\n"
            "export abstract class Handler {\n"
            "  process(item: number): number {\n"
            "    const doubled = item * 2;\n"
            "    return doubled;\n"
            "  }\n"
            "}\n"
        )
        result = handler.get_mask(code, language="typescript")
        assert result.metadata["parser"] == "tree-sitter"

        for sig in (
            "export const transform = (value: string): string =>",
            "export abstract class Handler",
            "process(item: number): number",
        ):
            start = code.index(sig)
            assert all(result.mask.mask[i] for i in range(start, start + len(sig)))

        for body in ("const trimmed = value.trim();", "const doubled = item * 2;"):
            bstart = code.index(body)
            assert not any(result.mask.mask[i] for i in range(bstart, bstart + len(body)))

    def test_reexport_and_type_export_stay_preserved(self, handler):
        """Non-implementation exports (re-exports, types, interfaces, enums, constants) stay intact."""
        code = (
            "export { compute, Service } from './service';\n"
            "export type RecordId = string | number;\n"
            "export const VERSION = '1.0.0';\n"
            "export interface CompressRequestConfig {\n"
            "  targetRatio: number;\n"
            "  protectRecent: boolean;\n"
            "}\n"
            "export enum Status {\n"
            "  Pending = 'pending',\n"
            "  Completed = 'completed',\n"
            "}\n"
            "export const value = build(() => { return 1; }, options);\n"
        )
        result = handler.get_mask(code, language="typescript")
        assert result.metadata["parser"] == "tree-sitter"
        for line in (
            "export { compute, Service } from './service';",
            "export type RecordId = string | number;",
            "export const VERSION = '1.0.0';",
            "targetRatio: number;",
            "protectRecent: boolean;",
            "Pending = 'pending',",
            "Completed = 'completed',",
            "export const value = build(() => { return 1; }, options);",
        ):
            start = code.index(line)
            assert all(result.mask.mask[i] for i in range(start, start + len(line))), (
                f"non-implementation export segment {line!r} must stay preserved"
            )

    def test_grouped_exports_and_default_param_callbacks_keep_all_signatures(self, handler):
        """Grouped exports protect every binding name and ignore default-param callback blocks."""
        code = (
            "export const start = (x: number): number => {\n"
            "  const a = x + 1;\n"
            "  return a;\n"
            "}, stop = (y: number): number => {\n"
            "  const b = y - 1;\n"
            "  return b;\n"
            "};\n\n"
            "export default function(cb = () => { return 1; }) {\n"
            "  const inner = cb();\n"
            "  return inner;\n"
            "}\n"
        )
        result = handler.get_mask(code, language="typescript")
        assert result.metadata["parser"] == "tree-sitter"

        for sig in (
            "export const start = (x: number): number =>",
            "stop = (y: number): number =>",
            "export default function(cb = () => { return 1; })",
        ):
            start = code.index(sig)
            assert all(result.mask.mask[i] for i in range(start, start + len(sig))), (
                f"signature {sig!r} must stay preserved"
            )

        for body in ("const a = x + 1;", "const b = y - 1;", "const inner = cb();"):
            bstart = code.index(body)
            assert not any(result.mask.mask[i] for i in range(bstart, bstart + len(body))), (
                f"body {body!r} must stay compressible"
            )


class TestByteSpanToCharSpan:
    """_byte_spans_to_char_spans must map tree-sitter byte offsets to character
    offsets. The ASCII fast path returns spans unchanged (byte == char) without
    allocating a UTF-8 copy; the non-ASCII path derives each character's width
    from its code point instead of re-encoding it."""

    def test_ascii_returns_spans_unchanged(self):
        from headroom.compression.handlers.code_handler import CodeSpan

        spans = [
            CodeSpan(start=0, end=5, role="sig", is_structural=True),
            CodeSpan(start=6, end=11, role="body", is_structural=False),
        ]
        out = CodeStructureHandler._byte_spans_to_char_spans(spans, "def f():\n    pass\n")
        assert [(s.start, s.end) for s in out] == [(0, 5), (6, 11)]

    def test_non_ascii_remaps_byte_offsets_to_char_offsets(self):
        from headroom.compression.handlers.code_handler import CodeSpan

        # café (é = 2 bytes), 🚀 (4 bytes), 语言 (3 bytes each).
        content = "x = 'café 🚀 语言'\n"
        enc = content.encode("utf-8")
        # A structural span covering the whole line, plus one covering 'return'-like
        # region: give byte offsets and expect character offsets back.
        whole = CodeSpan(start=0, end=len(enc), role="body", is_structural=True)
        # byte offset of the closing quote vs its character offset
        quote_byte = enc.rindex(b"'")
        quote_char = content.rindex("'")
        marker = CodeSpan(start=quote_byte, end=len(enc), role="sig", is_structural=True)

        out = CodeStructureHandler._byte_spans_to_char_spans([whole, marker], content)
        assert out[0].start == 0
        assert out[0].end == len(content)  # exclusive end maps to char length
        assert out[1].start == quote_char  # byte offset correctly remapped
        assert out[1].end == len(content)
