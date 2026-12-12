"""YAML scalar contents are data even when a line starts with a hash."""

import time

import pytest

from headroom.transforms.config_compressor import ConfigCompressor


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "header",
    [
        "  - |-",
        "  - >+",
        "  - | # literal script",
        "  - >2- # folded script",
        "  value: | # literal script",
        "  value: >- # folded script",
        "  value: |2-",
        "  value: >2+",
        "  value: |-2",
        "  value: !script |",
    ],
)
def test_yaml_scalar_hash_lines_survive_compression(header: str, newline: str) -> None:
    content = (
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: demo\nscripts:\n"
        + header
        + "\n"
        + "".join(
            f"    # note {i}: this is scalar content, not a removable YAML comment\n"
            for i in range(12)
        )
        + "    echo ready\n"
    )
    content = content.replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 0
    assert result.ccr_hash is None
    assert result.compressed == content


def test_plain_yaml_comments_remain_eligible_for_elision() -> None:
    content = "metadata:\n  name: demo\n  value: plain\n# ordinary comment\n"
    assert ConfigCompressor._elision_safe(content, "yaml")


_HASH_LINES = "".join(
    f"    # step {i}: this line is part of the quoted string\n" for i in range(12)
)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "opener",
    [
        '  script: "first',
        "  script: 'first",
        '  script: "say \\"hi\\" then',
        "  script: 'it''s first",
        '  script: "first\\',
        "  script: !!str 'first",
        '  - "first',
        "  args: [rock 'n, 'first",
        '  args: ["one", "first',
        "  env: {'a':'first",
        '  env: {"mode" :"first',
        "  env: {'mode' :'first",
        '  env: {?"first',
        '  env: {? :"first',
        '  env: [?"first',
        "  env: {a: b ,?'first",
    ],
)
def test_yaml_multiline_quoted_hash_lines_survive_compression(opener: str, newline: str) -> None:
    quote = '"' if '"first' in opener or "then" in opener else "'"
    # Close the flow collection too, so every fixture is a valid document.
    flow_end = {"{": "}", "[": "]"}.get(opener.split(": ", 1)[-1][0], "")
    closer = f"    last{quote}{flow_end}\n"
    content = "version: 2\nname: demo\njob:\n" + opener + "\n" + _HASH_LINES + closer + "tail: 1\n"
    content = content.replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 0
    assert result.ccr_hash is None
    assert result.compressed == content


def test_yaml_single_line_quoted_values_still_get_comments_elided() -> None:
    values = (
        '  script: "first # not a comment" # trailing comment\n'
        "  single: 'it''s # fine'\n"
        "  plain: it's fine, don't worry\n"
        "  run: echo \"hello\" && sh -c 'echo hi'\n"
        '  args: ["a", \'b\', "c \\" d"]\n'
        "  env: {\"a\":\"b\", 'c': ''}\n"
        '  empty: ""\n'
    )
    comments = "".join(f"# don't drop the 'value {i}, only this comment\n" for i in range(12))
    content = "version: 2\nname: demo\njob:\n" + values + comments + "tail: 1\n"
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 12
    assert result.ccr_hash is not None
    assert values in result.compressed
    assert "only this comment" not in result.compressed


def _scalar_comments(n: int = 12) -> str:
    return "".join(f"# comment line {i} that tier two may drop from this file\n" for i in range(n))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    ("body", "path", "value"),
    [
        (
            "job:\n  note: rotate keys\n\n    then restart\n",
            ("job", "note"),
            "rotate keys\nthen restart",
        ),
        ("job:\n  note: a\n    b\n\n\n    c\n", ("job", "note"), "a b\n\nc"),
        ("job:\n  - rotate keys\n\n    then restart\n", ("job", 0), "rotate keys\nthen restart"),
        ("job:\n  note: first\n\n    - not an item\n", ("job", "note"), "first\n- not an item"),
        ("job:\n  - name: first\n\n      second\n", ("job", 0, "name"), "first\nsecond"),
        (
            "job:\n  args: [rotate keys\n\n    then restart, b]\n",
            ("job", "args", 0),
            "rotate keys\nthen restart",
        ),
        (
            "job:\n  args: {a: rotate keys\n\n    then restart, b: 1}\n",
            ("job", "args", "a"),
            "rotate keys\nthen restart",
        ),
        (
            "job:\n  args: [rotate keys\n\n  then restart]\n",
            ("job", "args", 0),
            "rotate keys\nthen restart",
        ),
        ("job:\n  ---\n\n    rotate\n", ("job",), "---\nrotate"),
        ("job:\n  note: a\n\n    b  # c: x\n", ("job", "note"), "a\nb"),
        (
            "job: {\n  title: here's 'draft, delimiter: '}',\n  note: rotate keys\n\n"
            "  then restart}\n",
            ("job", "note"),
            "rotate keys\nthen restart",
        ),
        (
            "job:\n  docker:\n    note: needs the daemon\n      [see setup\n"
            "  note: then run] make\n\n    all\n",
            ("job", "note"),
            "then run] make\nall",
        ),
        ("job:\n  note: a\n    \xa0\n", ("job", "note"), "a \xa0"),
        ("job:\n  note: !!str \xa0\n\n    then restart\n", ("job", "note"), "\xa0\nthen restart"),
        ("job:\n  - &a \xa0\n\n    then restart\n", ("job", 0), "\xa0\nthen restart"),
    ],
)
def test_yaml_blank_line_inside_plain_scalar_survives(
    body: str, path: tuple[object, ...], value: str, newline: str
) -> None:
    yaml = pytest.importorskip("yaml")
    content = ("version: 2\n" + _scalar_comments() + body + "tail: 1\n").replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 12

    shown = result.compressed.rsplit("\n[", 1)[0]
    node = yaml.safe_load(shown)
    for key in path:
        node = node[key]
    assert node == value


def test_yaml_blank_lines_between_entries_are_still_elided() -> None:
    content = (
        "version: 2\n\njob:\n\n  note: rotate keys\n\n  steps:\n\n    - a\n\n    - b\n\n"
        "tail: 1\n" + _scalar_comments()
    )
    stripped, elided = ConfigCompressor._strip_comment_lines(content, "yaml")
    assert elided == 18
    assert "\n\n" not in stripped


def test_yaml_blank_line_after_a_key_holding_a_colon_is_still_elided() -> None:
    content = "pkgs:\n  asynckit@https://host/x:\n    version: 1\n\n  b@1:\n    version: 2\n"
    stripped, elided = ConfigCompressor._strip_comment_lines(content, "yaml")
    assert elided == 1
    assert "\n\n" not in stripped


@pytest.mark.parametrize("header", ["--- # settings\n", "%YAML 1.1\n---\n", "...\n---\n"])
def test_yaml_blank_lines_after_a_document_header_are_still_elided(header: str) -> None:
    content = header + "".join(f"opt{i}: {i}\n\n" for i in range(20))
    stripped, elided = ConfigCompressor._strip_comment_lines(content, "yaml")
    assert elided == 20
    assert "\n\n" not in stripped


@pytest.mark.parametrize("brk", ["\r", "\x85", "\u2028", "\u2029"])
def test_yaml_with_line_breaks_a_newline_split_misses_is_not_elided(brk: str) -> None:
    # YAML also breaks lines on these; a split on "\n" would misread the file.
    content = _scalar_comments() + f"key: value{brk}# header{brk}- a\n\n{brk}  b\n"
    assert not ConfigCompressor._elision_safe(content, "yaml")


@pytest.mark.parametrize(
    "body",
    [
        # escaped quotes inside a flow collection: each one is not an opener
        "  run: echo [" + " ".join(f'\\"arg{i}\\"' for i in range(4000)) + "\n",
        # a colon-free continuation with a long run of padding
        "  note: a\n    b" + " " * 40000 + "c\n",
        # many `#` read as text before a single closing brace
        "  style: body{" + ";".join(f"--c{i}:#{i:06x}" for i in range(8000)) + "}\n",
    ],
    ids=["escaped-quotes", "padding", "hash-colors"],
)
def test_yaml_blank_line_scan_is_linear(body: str) -> None:
    content = "version: 2\n" + _scalar_comments() + "job:\n" + body
    start = time.perf_counter()
    ConfigCompressor._strip_comment_lines(content, "yaml")
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "doc",
    [
        "--- {a: 1,\n  note: rotate keys\n\n  then restart}\n",
        "\ufeff{a: 1,\n  note: rotate keys\n\n  then restart}\n",
        'job: {?"}": filler, note: rotate keys\n\nthen restart}\ntail: 1\n',
        'job: { ? "key"\n  :"}", note: rotate keys\n\nthen restart}\ntail: 1\n',
        "job: {?\"k]\": 1, t: here's 'x, d: '}', note: rotate keys\n\nthen restart}\n",
        "--- {x, '}', note: rotate keys\n\nthen restart}\n",
        "k: [&a,'x]',[\n], a\n\nb]\n",
        'a b\n\n"k #": x\n',
        "job: &a\n  [!<tag:example.com,2026:a]> first\n\nsecond]\n",
        "!tag: a:b 'q' \\\n\n-\n",
        "&x !t: a\n\nb\n",
        "job: {t: 'it''s }', note: rotate keys\n\n  then restart}\n",
    ],
    ids=[
        "doc-start",
        "bom",
        "compact-key",
        "split-entry",
        "mixed",
        "doc-start-comma",
        "anchor-then-indicator",
        "root-scalar-then-quote",
        "anchor-only-value",
        "tag-ending-in-colon",
        "anchor-then-tag-ending-in-colon",
        "doubled-single-quote",
    ],
)
def test_yaml_blank_line_kept_when_flow_context_is_ambiguous(doc: str, newline: str) -> None:
    yaml = pytest.importorskip("yaml")
    bom = doc[:1] if doc.startswith("\ufeff") else ""  # a BOM stays first
    content = (bom + _scalar_comments() + doc[len(bom) :]).replace("\n", newline)
    assert ConfigCompressor._elision_safe(content, "yaml")
    stripped, elided = ConfigCompressor._strip_comment_lines(content, "yaml")
    assert elided > 0
    # BaseLoader: plain strings, so unknown tags still compare
    assert yaml.load(stripped, Loader=yaml.BaseLoader) == yaml.load(content, Loader=yaml.BaseLoader)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    ("before", "flow", "path"),
    [
        ("", "--- {\n  name: svc,\n    replicas: 2,\n  image: app,\n", ()),
        ("", "--- {a: '}',\n  name: svc,\n    replicas: 2,\n  image: app,\n", ()),
        ("", "--- {\n  name: svc,\n    replicas: 2,\n  image: app,\n  a: 'x'# }\n  ,\n", ()),
        ("version: 2\n", 'job: {?"}": filler,\n', ("job",)),
        ("version: 2\n", 'job: { ? "key"\n  :"}",\n', ("job",)),
        ("version: 2\n", "job: {\n  a: 'x'# }\n  ,\n", ("job",)),
    ],
    ids=[
        "doc-start",
        "doc-start-quoted-closer",
        "quote-then-comment",
        "compact-key",
        "split-entry",
        "mapping-quote-then-comment",
    ],
)
def test_yaml_flow_blank_line_survives_compress(
    before: str, flow: str, path: tuple[str, ...], newline: str
) -> None:
    yaml = pytest.importorskip("yaml")
    tail = "  note: rotate keys\n\n  then restart}\n"
    content = (before + _scalar_comments() + flow + tail).replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 12

    node = yaml.safe_load(result.compressed.rsplit("\n[", 1)[0])
    for key in path:
        node = node[key]
    assert node["note"] == "rotate keys\nthen restart"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_yaml_anchor_only_value_then_flow_survives_compress(newline: str) -> None:
    yaml = pytest.importorskip("yaml")
    content = (
        _scalar_comments() + "version: 2\nname: demo\nmetadata:\n  name: svc\n"
        "  namespace: default\njob: &a\n  [!<tag:example.com,2026:a]> first\n\nsecond]\n"
        "tail: 1\n"
    ).replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 12

    # BaseLoader: plain strings, so the unknown tag still loads
    node = yaml.load(result.compressed.rsplit("\n[", 1)[0], Loader=yaml.BaseLoader)
    assert node["job"] == ["first\nsecond"]


def test_yaml_blank_lines_after_a_directive_are_elided_by_compress() -> None:
    yaml = pytest.importorskip("yaml")
    content = "%YAML 1.1\n---\n" + "".join(f"option_{i}: value {i}\n\n" for i in range(100))
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 100

    shown = result.compressed.rsplit("\n[", 1)[0]
    assert list(yaml.safe_load_all(shown)) == list(yaml.safe_load_all(content))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_yaml_blank_lines_after_a_bom_comment_are_elided_by_compress(newline: str) -> None:
    yaml = pytest.importorskip("yaml")
    content = (
        "\ufeff# settings\nversion: 2\nname: demo\nmetadata:\n  name: svc\njob:\n"
        + "".join(f"  option_{i}: value {i}\n\n" for i in range(100))
    ).replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 100
    assert result.compressed.startswith("\ufeff# settings")

    shown = result.compressed.rsplit("\n[", 1)[0]
    assert yaml.safe_load(shown) == yaml.safe_load(content)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("quote", ['"', "'"])
def test_yaml_bom_before_a_multiline_root_quote_survives_compress(quote: str, newline: str) -> None:
    yaml = pytest.importorskip("yaml")
    content = (
        f"\ufeff{quote}Deployment notes\n\n  name: demo{quote}\n---\n"
        + "".join(f"option_{i}: value {i}\n\n" for i in range(100))
    ).replace("\n", newline)
    result = ConfigCompressor().compress(content)
    shown = result.compressed.rsplit("\n[", 1)[0] if result.was_modified else result.compressed
    shown_docs = list(yaml.safe_load_all(shown))
    assert shown_docs == list(yaml.safe_load_all(content))
    assert shown_docs[0] == "Deployment notes\nname: demo"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("props", ["!!str", "&a"])
def test_yaml_no_break_space_after_node_properties_survives_compress(
    props: str, newline: str
) -> None:
    yaml = pytest.importorskip("yaml")
    content = (
        _scalar_comments() + "version: 2\nname: demo\nmetadata:\n  name: svc\n"
        f"  namespace: default\njob: {props} \xa0\n\n  then restart\ntail: 1\n"
    ).replace("\n", newline)
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 12
    assert yaml.safe_load(result.compressed.rsplit("\n[", 1)[0])["job"] == "\xa0\nthen restart"
