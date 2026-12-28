"""`.claude/hooks/writing_check.py` against text with a known answer: a word is planted and
must be found, and the same word in code type, or inside a longer word, must not be."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOOK = REPO / ".claude" / "hooks" / "writing_check.py"
GUIDE = REPO / ".claude" / "rules" / "writing.md"

spec = importlib.util.spec_from_file_location("writing_check", HOOK)
writing_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writing_check)

ROWS = writing_check.never_written(GUIDE.read_text())


def run(mode: str, payload: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HOOK), mode], input=json.dumps(payload), capture_output=True, text=True
    )


def test_the_guide_lists_the_ruled_words_and_five_rules():
    assert {"clock", "energy", "onset", "tipping point"} <= {word for word, _, _ in ROWS}
    rules = writing_check.rules(GUIDE.read_text())
    assert [line[:2] for line in rules.splitlines() if line[:1].isdigit()] == [
        "1.",
        "2.",
        "3.",
        "4.",
        "5.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The result held on both clocks.",
        "The level Clock keeps only the order.",
        "Its energy was small.",
        "the tipping\npoint of each word",
        "<p>Each word's onset was recorded.</p>",
    ],
)
def test_a_planted_word_is_found(text):
    assert len(writing_check.findings(text, ROWS)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "The columns `cross_clock_cosine` and `clock` hold it.",
        "```\nclock = 'level'\n```",
        "The hands turn clockwise at nine o'clock.",
        "See [the table](docs/clock.md) and https://example.org/energy for more.",
        "<pre>energy</pre> <code>onset</code>",
        "The learner-by-word interaction held 1.7% of the variance.",
    ],
)
def test_code_type_longer_words_and_clean_prose_pass(text):
    assert writing_check.findings(text, ROWS) == []


@pytest.mark.parametrize("text", ["a word \u2014 a rule", "`a \u2014 b`", "<p>a &mdash; b</p>"])
def test_an_em_dash_is_found_even_in_code_type(text):
    assert len(writing_check.findings(text, ROWS)) == 1


def test_other_dashes_pass():
    assert writing_check.findings("spelling\u2013sound, 2 \u2212 1, word-level", ROWS) == []


def test_remind_prints_the_rules_and_the_register_of_the_paper():
    done = run("remind", {})
    assert done.returncode == 0
    assert writing_check.rules(GUIDE.read_text()) in done.stdout
    assert "The manuscript: The paper is connected prose" in done.stdout


def test_file_mode_reports_only_prose_files_in_the_repo_and_not_the_guide():
    planted = "The result held on both clocks."

    def payload(path):
        return {"tool_input": {"file_path": str(path), "content": planted}}

    flagged = run("file", payload(REPO / "docs" / "new.md"))
    assert flagged.returncode == 0
    told = json.loads(flagged.stdout)
    assert '"clock"' in told["systemMessage"]
    assert '"clock"' in told["hookSpecificOutput"]["additionalContext"]
    edit = {"tool_input": {"file_path": str(REPO / "README.md"), "new_string": planted}}
    assert '"clock"' in json.loads(run("file", edit).stdout)["systemMessage"]
    for exempt in (REPO / "src" / "lexlearn" / "x.py", GUIDE, Path("/tmp/elsewhere.md")):
        assert run("file", payload(exempt)).stdout == ""


def test_reply_mode_warns_on_text_since_the_last_prompt_and_never_blocks(tmp_path):
    def row(kind, content):
        return json.dumps({"type": kind, "message": {"content": content}})

    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        "\n".join(
            [
                row("user", "an earlier prompt"),
                row("assistant", [{"type": "text", "text": "An earlier reply about energy."}]),
                row("user", [{"type": "text", "text": "the prompt of this turn"}]),
                row("assistant", [{"type": "text", "text": "A first note on both clocks."}]),
                row("user", [{"type": "tool_result", "content": "tipping point"}]),
                row("assistant", [{"type": "text", "text": "A clean closing message."}]),
            ]
        )
    )
    told = json.loads(run("reply", {"transcript_path": str(transcript)}).stdout)
    assert "decision" not in told
    warning = told["systemMessage"]
    assert '"clock"' in warning
    assert '"energy"' not in warning and '"tipping point"' not in warning

    last = {"last_assistant_message": "Its onset came late."}
    assert '"onset"' in json.loads(run("reply", last).stdout)["systemMessage"]
    assert run("reply", {**last, "stop_hook_active": True}).stdout == ""
    assert run("reply", {"last_assistant_message": "A clean message."}).stdout == ""
