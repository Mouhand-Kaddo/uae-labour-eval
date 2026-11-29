import json

import pytest
from corpus_fixture import write_corpus
from fake_openrouter import FAKE_KEY, FakeOpenRouter, tool_call_response

from eval_harness.cli import main

HAIKU = "anthropic/claude-haiku-5.5"


def test_ask_command_runs_single_question_logs_ledger_and_shows_trace(
    tmp_path, monkeypatch, capsys
):
    pack = tmp_path / "pack"
    (pack / "evals" / "cases").mkdir(parents=True)
    (pack / "system_prompt.md").write_text("You answer questions about the corpus.")
    write_corpus(tmp_path)
    (tmp_path / "config.toml").write_text(
        f"""
pack = "pack"
runs_dir = "runs"

[models]
agent = "{HAIKU}"
judge = "openai/gpt-5.6-terra"
embedding = "baai/bge-m3"

[agent]
max_turns = 6
max_tokens = 1024
reasoning_effort = "low"

[budget]
ceiling_usd = 20.0
safety_margin = 1.5
assumed_prompt_tokens_per_case = 6000
assumed_completion_tokens_per_case = 1500
"""
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "probation"}, cost=0.0002),
            tool_call_response(
                "final_answer",
                {
                    "answer": "Probation may not exceed six months (Art 9).",
                    "citations": [{"instrument": "statute", "article": "9"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                cost=0.0003,
                call_id="call_2",
            ),
        ],
        embedding_cost=0.00001,
    )

    code = main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "ask",
            "How long is probation?",
            "--show-trace",
        ],
        transport=fake.transport,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Probation may not exceed six months" in out
    assert "statute Art 9" in out
    assert "[retrieval:search_sources] statute:en:9:1" in out
    assert "USD 0.000510" in out
    ledger_path = tmp_path / "runs" / "ledger.jsonl"
    records = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    assert [r["purpose"] for r in records] == ["agent", "embedding", "agent"]
    assert not any(p.is_dir() for p in (tmp_path / "runs").iterdir())


def test_ask_aborts_after_recording_response_when_spend_crosses_remaining_budget(
    tmp_path, monkeypatch, capsys
):
    pack = tmp_path / "pack"
    (pack / "evals" / "cases").mkdir(parents=True)
    (pack / "system_prompt.md").write_text("You answer questions about the corpus.")
    write_corpus(tmp_path)
    # Tight ceiling just above the initial preflight estimate (~0.002), crossed by the first reply.
    (tmp_path / "config.toml").write_text(
        f"""
pack = "pack"
runs_dir = "runs"

[models]
agent = "{HAIKU}"
judge = "openai/gpt-5.6-terra"
embedding = "baai/bge-m3"

[agent]
max_turns = 6
max_tokens = 1024
reasoning_effort = "low"

[budget]
ceiling_usd = 0.01
safety_margin = 1.0
assumed_prompt_tokens_per_case = 6000
assumed_completion_tokens_per_case = 1500
"""
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "probation"}, cost=0.02),
            tool_call_response(
                "final_answer",
                {
                    "answer": "Should never be requested",
                    "citations": [{"instrument": "statute", "article": "9"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                cost=0.02,
                call_id="call_2",
            ),
        ]
    )

    code = main(
        ["--config", str(tmp_path / "config.toml"), "ask", "How long is probation?"],
        transport=fake.transport,
    )

    assert code == 3
    assert "ask aborted" in capsys.readouterr().err
    assert len(fake.chat_requests) == 1
    records = [
        json.loads(line) for line in (tmp_path / "runs" / "ledger.jsonl").read_text().splitlines()
    ]
    assert [r["cost"] for r in records] == [pytest.approx(0.02)]
