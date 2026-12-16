"""YAML scalar contents are data even when a line starts with a hash."""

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


def test_yaml_comments_outside_block_scalar_are_elided_while_inside_preserved() -> None:
    outer_comments = "".join(
        f"# top-level workflow documentation comment line {i}\n" for i in range(15)
    )
    content = (
        outer_comments
        + "name: ci\non: [push]\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n"
        + "      - name: test\n"
        + "        run: | # inline header comment\n"
        + "          # keep this shell comment inside run block\n"
        + '          echo "running tests"\n'
        + "          pytest -q\n"
    )
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.was_modified
    assert result.lines_elided == 15
    assert "# keep this shell comment inside run block" in result.compressed
    assert "top-level workflow documentation comment" not in result.compressed


def test_standalone_yaml_block_indicator_preserves_hash_lines() -> None:
    content = (
        "apiVersion: v1\nkind: ConfigMap\ndata:\n  payload:\n"
        "    |\n"
        + "".join(f"    # line {i} inside standalone scalar\n" for i in range(12))
        + "    value\n"
    )
    result = ConfigCompressor().compress(content)
    assert result.lines_elided == 0
    assert result.compressed == content


def test_inline_comment_ending_in_pipe_does_not_hide_multiline_quote() -> None:
    content = (
        "version: 2\nitems: [\n  first, # alternative |\n"
        '    "first\n'
        + "".join(f"  # line {i} inside quoted string\n" for i in range(12))
        + '  # last"\n]\n'
    )
    result = ConfigCompressor().compress(content)
    assert result.lines_elided == 0
    assert result.compressed == content


def test_trailing_clip_scalar_without_final_newline_not_mutated() -> None:
    comments = "".join(f"# header comment {i} for configmap\n" for i in range(15))
    content = comments + "apiVersion: v1\nkind: ConfigMap\ndata:\n  payload: |\n    value"
    result = ConfigCompressor().compress(content)
    assert result.lines_elided == 0
    assert result.compressed == content


def test_yaml_anchored_custom_tag_block_scalar_preserves_script_and_elides_outer() -> None:
    outer = "".join(f"# cloudformation doc comment line {i}\n" for i in range(15))
    content = (
        outer
        + "Resources:\n  Instance:\n    Properties:\n"
        + "      UserData: &startup !Sub |\n"
        + "        #!/bin/bash\n"
        + "        # keep this startup script note\n"
        + "        echo hello\n"
    )
    result = ConfigCompressor().compress(content)
    assert result.was_modified
    assert "#!/bin/bash" in result.compressed
    assert "# keep this startup script note" in result.compressed
    assert "cloudformation doc comment" not in result.compressed


def test_recursive_yaml_alias_does_not_raise_recursion_error() -> None:
    outer = "".join(f"# recursive alias test comment line {i}\n" for i in range(15))
    content = outer + "root:\n  node: &node\n    child: *node\n"
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert "child: *node" in result.compressed


def test_compact_sequence_mapping_sibling_comments_elided_even_without_final_newline() -> None:
    sibling_comments = "".join(
        f"        # sibling comment line {i} outside run block\n" for i in range(12)
    )
    content = (
        "name: ci\non: [push]\njobs:\n  build:\n    steps:\n"
        "      - run: &script |\n"
        "          # keep inside script\n"
        "          echo hi\n" + sibling_comments + "        name: Test"
    )
    result = ConfigCompressor().compress(content)
    assert result.was_modified
    assert "# keep inside script" in result.compressed
    assert "sibling comment line" not in result.compressed


def test_yaml_tab_before_inline_comment_still_elides_outer_comments() -> None:
    outer = "".join(f"# tab-aligned header comment line {i}\n" for i in range(15))
    content = (
        outer
        + "apiVersion: v1\nkind: ConfigMap\nmetadata:\n"
        + "  name: Demo\t# aligned comment\n"
        + "  namespace: default\n"
        + "data:\n  mode: prod\n"
    )
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.was_modified
    assert "tab-aligned header comment" not in result.compressed


def test_tagged_sequence_scalar_without_final_newline_not_mutated() -> None:
    outer = "".join(f"# header comment line {i} before tagged sequence\n" for i in range(15))
    content = (
        outer
        + "apiVersion: v1\nkind: ConfigMap\nscripts:\n"
        + "  - !<tag:yaml.org,2002:str> |\n"
        + "    echo hi"
    )
    result = ConfigCompressor().compress(content)
    assert result.lines_elided == 0
    assert result.compressed == content


def _configmap_with_quoted_hash_key(final_newline: str) -> str:
    comments = "".join(
        f"  # comment {i}: a sufficiently long whole-line comment worth eliding\n"
        for i in range(12)
    )
    return (
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: demo\ndata:\n"
        + comments
        + '  "some # key": |\n    hello'
        + final_newline
    )


def _displayed_yaml_value(compressed: str) -> object:
    yaml = pytest.importorskip("yaml")
    # The CCR marker is the last line; a reader sees the YAML before it.
    prefix = compressed
    if "comment/blank lines elided" in compressed:
        prefix = compressed[: compressed.rindex("\n[") + 1]
    return yaml.safe_load(prefix)["data"]["some # key"]


def test_quoted_hash_key_block_scalar_without_final_newline_keeps_value(monkeypatch) -> None:
    from headroom.cache.compression_store import CompressionStore

    store = CompressionStore()
    monkeypatch.setattr("headroom.cache.compression_store.get_compression_store", lambda: store)
    content = _configmap_with_quoted_hash_key("")
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert _displayed_yaml_value(result.compressed) == "hello"
    assert result.lines_elided == 0
    assert result.compressed == content


def test_quoted_hash_key_block_scalar_with_final_newline_still_elides(monkeypatch) -> None:
    from headroom.cache.compression_store import CompressionStore

    store = CompressionStore()
    monkeypatch.setattr("headroom.cache.compression_store.get_compression_store", lambda: store)
    content = _configmap_with_quoted_hash_key("\n")
    result = ConfigCompressor().compress(content)
    assert result.lines_elided == 12
    assert result.ccr_hash is not None
    assert _displayed_yaml_value(result.compressed) == "hello\n"
    assert store.retrieve(result.ccr_hash).original_content == content


def _commented_configmap(value_line: str) -> str:
    comments = "".join(
        f"# note {i}: a long whole-line comment that elision would normally drop\n"
        for i in range(12)
    )
    return (
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: demo\n"
        + comments
        + "data:\n"
        + value_line
        + "\n"
    )


def test_yaml_parser_value_error_declines_elision(monkeypatch) -> None:
    yaml = pytest.importorskip("yaml")
    # The pure-Python loader raises ValueError (not YAMLError) on this escape.
    monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    content = _commented_configmap('  bad: "\\U00110000"')
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 0
    assert result.ccr_hash is None


def test_yaml_parser_unicode_encode_error_declines_elision() -> None:
    yaml = pytest.importorskip("yaml")
    if not hasattr(yaml, "CSafeLoader"):
        pytest.skip("LibYAML C loader not available")
    # The C loader raises UnicodeEncodeError on a lone surrogate.
    content = _commented_configmap('  bad: "x\ud800y"')
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 0
    assert result.ccr_hash is None


def test_elision_skipped_when_separator_and_marker_eat_all_savings(monkeypatch) -> None:
    from headroom.cache.compression_store import CompressionStore

    store = CompressionStore()
    monkeypatch.setattr("headroom.cache.compression_store.get_compression_store", lambda: store)
    comment = "# " + "c" * 78 + "\n"  # 81 chars including its newline
    content = "apiVersion: v1\nkind: ConfigMap\n" + comment + "metadata:\n  name: demo"
    result = ConfigCompressor().compress(content)
    assert result.flavor == "yaml"
    assert result.lines_elided == 0
    assert result.ccr_hash is None
    assert store.write_seq == 0
