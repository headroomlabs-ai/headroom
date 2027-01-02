import json

import pytest

from headroom.transforms.command_layout import close_up_layout
from headroom.transforms.content_router import CompressionStrategy, ContentRouter

LS = """total 48
-rw-r--r--@   1 sam  staff    912 Dec 31 21:33 a  name with  two spaces.txt
drwxr-xr-x  143 sam  staff   4576 Dec  1  2025 src
-rwxr-xr-x    1 sam  staff     12 Dec  1 09:05 run.sh"""
PS = """USER               PID  %CPU %MEM      VSZ    RSS   TT  STAT STARTED      TIME COMMAND
sam              79482   2.0  1.0 412345  502336   ??  S    7:03PM  27:17.52 python  -m  x
root                 1   0.0  0.1 400000   11111   ??  Ss   21Dec26 10:00.00 /sbin/launchd"""
SHA = "2d0fb057b7fd1c5e0f3a9b8c7d6e5f4a3b2c1d0e"
LOG = f"""commit {SHA} (HEAD -> main)
Author: Sam Lee <sam@example.com>
Date:   Thu Dec 31 22:21:00 2026 -0800

    fix: a thing

      - an indented  point

 src/a.py | 2 +-
commit {SHA[::-1]}
Merge: 1111111 2222222
Author: Sam Lee <sam@example.com>
Date:   Wed Dec 30 10:00:00 2026 -0800

    docs: another"""


def test_a_listing_keeps_every_value_and_the_spaces_in_names():
    assert close_up_layout(LS) == (
        "total 48\n"
        "-rw-r--r--@ 1 sam staff 912 Dec 31 21:33 a  name with  two spaces.txt\n"
        "drwxr-xr-x 143 sam staff 4576 Dec 1 2025 src\n"
        "-rwxr-xr-x 1 sam staff 12 Dec 1 09:05 run.sh"
    )


def test_a_table_keeps_its_last_column():
    closed = close_up_layout("Warning: truncated output\n\n" + PS)
    assert closed.splitlines()[3].endswith("27:17.52 python  -m  x")
    assert closed.split()[3:] == PS.split()


def test_git_log_keeps_the_message_and_what_follows_it():
    assert close_up_layout(LOG) == (
        "commit 2d0fb057b7fd (HEAD -> main) | Sam Lee <sam@example.com>"
        " | Thu Dec 31 22:21:00 2026 -0800\n"
        "    fix: a thing\n\n"
        "      - an indented  point\n\n"
        " src/a.py | 2 +-\n"
        "commit e0d1c2b3a4f5 merge 1111111 2222222 | Sam Lee | Wed Dec 30 10:00:00 2026 -0800\n"
        "    docs: another"
    )


@pytest.mark.parametrize(
    "text",
    [
        "CONTAINER ID   IMAGE     PORTS     NAMES\nabc            web                 web-1\n" * 3,
        "x  = 1\ny  = 2\nz  = 3\n",
        f"commit {SHA}\ntree {SHA}\nparent {SHA}\n",  # git cat-file
        json.dumps({"a": LS}),
        "",
    ],
)
def test_other_output_is_left_alone(text):
    assert close_up_layout(text) is None


def test_the_router_uses_it_whatever_it_takes_the_text_for():
    router = ContentRouter()
    for strategy in (CompressionStrategy.TEXT, CompressionStrategy.CODE_AWARE):
        assert router._lossless_first(LS, strategy)[1] == "lossless_layout"


PIP = """Package        Version
-------------- -------
aiohttp        3.9.1
headroom-ai    0.47.0  /work/headroom"""


@pytest.mark.parametrize("output", [LOG, PIP, PS])
def test_what_another_command_wrote_keeps_its_bytes(output):
    source = "    def f(x):\n        y    = 1\nkey:     value\nitems   = [1,  2]"
    for joined in (f"{output}\n{source}", f"{output}\n\n{source}"):
        assert close_up_layout(joined).endswith(source)


def test_a_listing_quoted_in_a_document_keeps_its_bytes():
    assert close_up_layout("# Notes\n" + "Some prose.\n" * 9 + LS) is None


def test_pip_list_keeps_names_versions_and_paths():
    assert close_up_layout(PIP).split() == PIP.split()
