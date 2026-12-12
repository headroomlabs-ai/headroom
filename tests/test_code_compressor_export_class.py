"""Exported JS/TS classes compress through the class path (#5087).

The `export_statement` branch sent a wrapped class to the function path,
which looks for a function body, finds a class body and keeps the class
whole. In ES-module code nearly every class is exported, so their methods
reached the model uncompressed while the same class without `export`
compressed normally.
"""

from __future__ import annotations

import pytest

from headroom.transforms import code_compressor as cc

pytestmark = pytest.mark.skipif(
    not cc._check_tree_sitter_available(), reason="tree-sitter not installed"
)


@pytest.fixture(autouse=True)
def _reset_breaker():
    cc._syntax_breaker_outcomes.clear()
    cc._syntax_breaker_open_until.clear()
    yield
    cc._syntax_breaker_outcomes.clear()
    cc._syntax_breaker_open_until.clear()


def _compress(code: str, language: str) -> cc.CodeCompressionResult:
    compressor = cc.CodeAwareCompressor(
        cc.CodeCompressorConfig(min_tokens_for_compression=1, enable_ccr=False)
    )
    return compressor.compress(code, language=language)


def _valid(code: str, language: str) -> bool:
    return cc.CodeAwareCompressor()._verify_syntax(code, cc.CodeLanguage(language))


_STEPS = "\n".join(f"    t += step({i});" for i in range(40))
_TS_METHOD = "  a(x: number): number {\n    let t = 0;\n" + _STEPS + "\n    return t;\n  }\n"
_JS_METHOD = "  a(x) {\n    let t = 0;\n" + _STEPS + "\n    return t;\n  }\n"

# (name, language, header line of the class, kept verbatim and exactly once)
EXPORTED_CLASSES = [
    ("ts-export", "typescript", "export class C {"),
    ("ts-export-default", "typescript", "export default class C {"),
    ("ts-export-default-anonymous", "typescript", "export default class {"),
    ("ts-export-abstract", "typescript", "export abstract class C {"),
    ("ts-abstract", "typescript", "abstract class C {"),
    ("ts-export-generic", "typescript", "export class C<T> extends B<T> implements I {"),
    ("ts-decorator-after-export", "typescript", "export @sealed class C {"),
    ("js-export", "javascript", "export class C {"),
    ("js-export-default", "javascript", "export default class C {"),
]


@pytest.mark.parametrize(
    ("language", "header"),
    [pytest.param(lang, header, id=name) for name, lang, header in EXPORTED_CLASSES],
)
def test_exported_class_methods_compress(language, header):
    method = _TS_METHOD if language == "typescript" else _JS_METHOD
    code = header + "\n" + method + "}\n"

    result = _compress(code, language)
    out = result.compressed

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert out.count(header) == 1, out
    assert result.compression_ratio < 0.5, result.compression_ratio
    assert _valid(out, language)


def test_decorator_before_export_stays_on_the_class():
    code = "@sealed\nexport class C {\n" + _TS_METHOD + "}\n"

    out = _compress(code, "typescript").compressed

    assert "// [" in out, out
    assert out.startswith("@sealed\nexport class C {\n"), out
    assert _valid(out, "typescript")


def test_one_line_exported_class_is_kept_once():
    # The class path's line-based rebuild repeats a one-line body after its
    # header; such a class has nothing to compress and stays as written.
    one_line = "export class A { run(): void { go(); } }"
    code = one_line + "\n\nexport function work(): number {\n  let t = 0;\n" + _STEPS + "\n}\n"

    result = _compress(code, "typescript")
    out = result.compressed

    assert "// [" in out, "the function should compress"
    assert out.count(one_line) == 1, out
    assert _valid(out, "typescript")


def test_exported_class_next_to_exported_function_and_imports():
    code = (
        "import { step } from './step';\n"
        "export function f(): number {\n  let t = 0;\n" + _STEPS + "\n  return t;\n}\n"
        "export class C {\n" + _TS_METHOD + "}\n"
    )

    out = _compress(code, "typescript").compressed

    assert out.count("// [") == 2, out
    assert out.count("export class C {") == 1, out
    assert out.count("export function f(): number {") == 1, out
    assert (
        out.index("import { step }") < out.index("export function f") < out.index("export class C")
    ), out
    assert _valid(out, "typescript")


# Review follow-up: method and member shapes the class path mishandled. A
# rejected candidate returned the whole file uncompressed and counted toward
# the syntax breaker; before routing exported classes here, such a class was
# kept whole and the rest of the file still compressed.
_OTHER_FUNCTION = (
    "\nexport function other(): number {\n  let t = 0;\n" + _STEPS + "\n  return t;\n}\n"
)

# (name, language, code, line that must appear exactly once)
METHOD_EDGE_ROWS = [
    (
        "brace-then-comment",
        "typescript",
        "export class C {\n" + _TS_METHOD.rstrip("\n") + " // end work\n}\n" + _OTHER_FUNCTION,
        "  } // end work",
    ),
    (
        "statement-on-signature-row",
        "typescript",
        "export class C {\n  a(): number { this.start();\n    let t = 0;\n"
        + _STEPS
        + "\n    return t;\n  }\n}\n"
        + _OTHER_FUNCTION,
        "  a(): number { this.start();",
    ),
    (
        "statement-on-closing-row",
        "typescript",
        "export class C {\n  a(): number {\n    let t = 0;\n" + _STEPS + "\n    return t; }\n}\n",
        "    return t; }",
    ),
    (
        "java-closing-row-and-comment",
        "java",
        "public class A {\n  int f() { int t = 0;\n" + _STEPS + "\n    return t; } // done\n}\n",
        "    return t; } // done",
    ),
]


@pytest.mark.parametrize(
    ("language", "code", "line"),
    [pytest.param(lang, code, line, id=name) for name, lang, code, line in METHOD_EDGE_ROWS],
)
def test_method_rows_shared_with_braces_compress(language, code, line):
    result = _compress(code, language)
    out = result.compressed

    assert "// [" in out, out
    assert out.splitlines().count(line) == 1, out
    assert result.compression_ratio < 0.5, result.compression_ratio
    assert _valid(out, language)


def _field_names(code: str) -> list[str]:
    tree = cc._get_parser("typescript").parse(code.encode("utf-8"))
    names: list[str] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "public_field_definition":
            names.append(node.children[0].text.decode("utf-8"))
        stack.extend(node.children)
    return sorted(names)


def test_standalone_semicolon_between_fields_is_kept():
    # Without its `;` row, `["y"] = 2` parses as part of `x`'s initializer.
    code = 'export class C {\n  x = 1\n  ;\n  ["y"] = 2;\n' + _TS_METHOD + "}\n"

    out = _compress(code, "typescript").compressed

    assert "// [" in out, out
    assert _field_names(out) == _field_names(code) == ['["y"]', "x"], out
    assert _valid(out, "typescript")


# The export owns what follows an exported class (a comment, a `;`), so it is
# emitted once: the class renderer stops at its own `}`.
DEFAULT_EXPORT_CLOSING_COMMENTS = [
    (
        "ts-line-comment-then-export",
        "typescript",
        "export default class {\n"
        + _TS_METHOD
        + "} // Default handler\nexport const enabled = true;\n",
        "// Default handler",
        "} // Default handler",
    ),
    (
        "ts-block-comment",
        "typescript",
        "export default class {\n" + _TS_METHOD + "} /* marker */\n",
        "/* marker */",
        "} /* marker */",
    ),
    (
        "js-line-comment",
        "javascript",
        "export default class {\n" + _JS_METHOD + "} // marker\n",
        "// marker",
        "} // marker",
    ),
    (
        "ts-comment-after-semicolon",
        "typescript",
        "export default class {\n" + _TS_METHOD + "}; // after the semicolon\n",
        "// after the semicolon",
        "};",
    ),
]


@pytest.mark.parametrize(
    ("language", "code", "comment", "closing_line"),
    [
        pytest.param(language, code, comment, line, id=name)
        for name, language, code, comment, line in DEFAULT_EXPORT_CLOSING_COMMENTS
    ],
)
def test_default_export_closing_comment_appears_once(language, code, comment, closing_line):
    out = _compress(code, language).compressed

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert out.count(comment) == 1, out
    assert closing_line in out.split("\n"), out
    assert _valid(out, language), out


# The TS/JS grammars put a same-row comment after the class body inside the
# class node (`class C {...} // note`). The class keeps it once: it is the
# class's own text, and nothing else emits it.
CLASS_NODE_CLOSING_COMMENTS = [
    (
        "ts-export-class",
        "typescript",
        "export class C {\n" + _TS_METHOD + "} // exported\nexport const x = 1;\n",
        "} // exported",
    ),
    (
        "ts-default-export-named",
        "typescript",
        "export default class Named {\n" + _TS_METHOD + "} // named\n",
        "} // named",
    ),
    (
        "ts-decorated-export",
        "typescript",
        "@sealed\nexport class D {\n" + _TS_METHOD + "} // decorated\n",
        "} // decorated",
    ),
    (
        "ts-plain-class",
        "typescript",
        "class P {\n" + _TS_METHOD + "} // plain\nconst y = 2;\n",
        "} // plain",
    ),
    (
        "js-plain-class",
        "javascript",
        "class P {\n" + _JS_METHOD + "} // plain js\n",
        "} // plain js",
    ),
]


@pytest.mark.parametrize(
    ("language", "code", "closing_line"),
    [
        pytest.param(language, code, line, id=name)
        for name, language, code, line in CLASS_NODE_CLOSING_COMMENTS
    ],
)
def test_class_closing_comment_inside_the_class_node_is_kept(language, code, closing_line):
    out = _compress(code, language).compressed
    comment = closing_line.split("}", 1)[1].strip()

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert closing_line in out.split("\n"), out
    assert out.count(comment) == 1, out
    assert _valid(out, language), out


_MULTILINE_COMMENT = "/* multi\n   line */"


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            "export class C {\n" + _TS_METHOD + "} " + _MULTILINE_COMMENT + "\n", id="export-class"
        ),
        pytest.param(
            "class C {\n" + _TS_METHOD + "} " + _MULTILINE_COMMENT + "\n", id="plain-class"
        ),
        pytest.param(
            "export default class Named {\n" + _TS_METHOD + "} " + _MULTILINE_COMMENT + "\n",
            id="named-default-export",
        ),
        pytest.param(
            "export default class {\n" + _TS_METHOD + "} " + _MULTILINE_COMMENT + "\n",
            id="anonymous-default-export",
        ),
        pytest.param(
            "export class C {\n"
            + _TS_METHOD
            + "} "
            + _MULTILINE_COMMENT
            + "\nexport const y = 2;\n",
            id="export-class-then-export",
        ),
    ],
)
def test_class_multiline_comment_inside_the_class_node_is_kept(code):
    # A block comment after the `}` that ends on a later row is inside the
    # class node when nothing follows it on that row; it is kept once.
    out = _compress(code, "typescript").compressed

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert out.count(_MULTILINE_COMMENT) == 1, out
    assert "} " + _MULTILINE_COMMENT in out, out
    assert _valid(out, "typescript"), out


_TS_WORK = "export function run(): void {\n" + _STEPS + "\n}\n"
_JS_WORK = "export function run() {\n" + _STEPS + "\n}\n"


@pytest.mark.parametrize(
    ("language", "code", "kept"),
    [
        pytest.param(
            "typescript",
            "@sealed\nclass C {} /* deployment notes:\nno side effects */\n",
            "class C {} /* deployment notes:\nno side effects */",
            id="decorated-multiline-comment",
        ),
        pytest.param(
            "typescript",
            "@sealed\nclass C {} // note\n",
            "class C {} // note",
            id="decorated-line-comment",
        ),
        pytest.param(
            "typescript",
            "@sealed\nclass C { x = 1; }\n",
            "class C { x = 1; }",
            id="decorated-member-on-brace-row",
        ),
        pytest.param(
            "typescript",
            "@sealed\nclass C { x = 1; } /* a\n   b */\n",
            "class C { x = 1; } /* a\n   b */",
            id="decorated-member-and-multiline-comment",
        ),
        pytest.param(
            "javascript",
            "@sealed\nclass C {} // note\n",
            "class C {} // note",
            id="js-decorated-line-comment",
        ),
    ],
)
def test_decorated_class_closing_on_its_header_row_is_kept_once(language, code, kept):
    # A decorated class whose body opens and closes on one row: the header
    # already holds that row, so the closing renderer must not emit it again.
    work = _TS_WORK if language == "typescript" else _JS_WORK
    out = _compress(code + work, language).compressed

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert out.count(kept) == 1, out
    assert out.count("class C") == 1, out
    assert _valid(out, language), out


@pytest.mark.parametrize(
    ("language", "kept"),
    [
        pytest.param("typescript", "export default class {} // note", id="line-comment"),
        pytest.param("typescript", "export default class {} /* a */ /* b */", id="two-comments"),
        pytest.param("typescript", "export default class {} /* a\n   b */", id="multiline-comment"),
        pytest.param("typescript", "export default class { x = 1; } // note", id="with-member"),
        pytest.param("javascript", "export default class {} // note", id="js-line-comment"),
    ],
)
def test_one_line_anonymous_default_export_comment_is_kept_once(language, kept):
    # `export default class {}` is an anonymous `class` node and the comment
    # after it is a child of the export, so the export suffix is its only
    # owner; the function path must not also keep it as a trailing comment.
    work = _TS_WORK if language == "typescript" else _JS_WORK
    out = _compress(kept + "\n" + work, language).compressed

    assert "// [" in out, out
    assert "step(30)" not in out, out
    assert out.count(kept) == 1, out
    assert out.count("/*") == kept.count("/*"), out
    assert out.count("note") == kept.count("note"), out
    assert _valid(out, language), out
