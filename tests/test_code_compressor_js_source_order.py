"""JavaScript and TypeScript output keeps the source's top-level order.

Grouped assembly put value exports (`export const`) with the imports, above
every class and function. A value that reads an earlier class
(`export const baseName = Base.name;`) then came before the class: the output
parsed, but read the class before it exists.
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
_TS_METHOD = "  work(): number {\n    let t = 0;\n" + _STEPS + "\n    return t;\n  }\n"
_JS_METHOD = "  work() {\n    let t = 0;\n" + _STEPS + "\n    return t;\n  }\n"

# (name, language, code, fragments that must appear in this order)
ORDERED = [
    (
        "ts-value-after-class",
        "typescript",
        "export class Base {\n" + _TS_METHOD + "}\nexport const baseName = Base.name;\n",
        ["export class Base {", "export const baseName = Base.name;"],
    ),
    (
        "ts-value-after-abstract-class",
        "typescript",
        "export abstract class Base {\n" + _TS_METHOD + "}\nexport const baseName = Base.name;\n",
        ["export abstract class Base {", "export const baseName = Base.name;"],
    ),
    (
        # Reviewed on #5088: a plain `abstract class` goes through the class
        # path, and grouped assembly put it above an exported class it extends.
        "ts-abstract-child-after-base",
        "typescript",
        "export class Base {}\nabstract class Child extends Base {\n" + _TS_METHOD + "}\n",
        ["export class Base {}", "abstract class Child extends Base {"],
    ),
    (
        "ts-abstract-class-after-function",
        "typescript",
        "function helper(): number { return 1; }\nabstract class Base {\n" + _TS_METHOD + "}\n",
        ["function helper(): number", "abstract class Base {"],
    ),
    (
        "ts-base-value-before-class",
        "typescript",
        "export const Mixin = make();\nexport class C extends Mixin {\n" + _TS_METHOD + "}\n",
        ["export const Mixin = make();", "export class C extends Mixin {"],
    ),
    (
        "js-instance-after-class",
        "javascript",
        "class Widget {\n" + _JS_METHOD + "}\nconst widget = new Widget();\n"
        "export default widget;\n",
        ["class Widget {", "const widget = new Widget();", "export default widget;"],
    ),
    (
        "js-function-between-values",
        "javascript",
        "const LIMIT = 10;\nexport function run() {\n  let t = 0;\n"
        + _STEPS
        + "\n  return t;\n}\nexport const result = run();\n",
        ["const LIMIT = 10;", "export function run() {", "export const result = run();"],
    ),
]


@pytest.mark.parametrize(
    ("language", "code", "fragments"),
    [pytest.param(lang, code, frags, id=name) for name, lang, code, frags in ORDERED],
)
def test_top_level_order_is_kept(language, code, fragments):
    result = _compress(code, language)
    out = result.compressed

    assert "// [" in out, out
    positions = [out.index(fragment) for fragment in fragments]
    assert positions == sorted(positions), out
    assert all(out.count(fragment) == 1 for fragment in fragments), out
    assert _valid(out, language)


def test_doc_comment_and_blank_lines_stay_with_their_declarations():
    code = (
        "import { step } from './step';\n\n"
        "/** The base. */\n"
        "export class Base {\n" + _TS_METHOD + "}\n\n"
        "export const baseName = Base.name;\n"
    )

    out = _compress(code, "typescript").compressed

    assert out.startswith(
        "import { step } from './step';\n\n/** The base. */\nexport class Base {\n"
    ), out
    assert out.endswith("}\n\nexport const baseName = Base.name;"), out
    assert _valid(out, "typescript")


def test_crlf_blank_lines_between_declarations_are_kept():
    # A CRLF file's blank line is `\r\n\r\n`; the gap check missed the `\r`.
    code = (
        "import { step } from './step';\n\n"
        "export class Base {\n" + _TS_METHOD + "}\n\n"
        "export const baseName = Base.name;\n"
    )

    lf = _compress(code, "typescript").compressed
    crlf = _compress(code.replace("\n", "\r\n"), "typescript").compressed

    # The input already has two blank lines, so also check that the method
    # body was compressed: returning the input unchanged must fail.
    assert len(lf) < len(code) // 2, lf
    assert lf.count("\n\n") == 2, lf
    assert crlf.replace("\r", "") == lf, crlf
