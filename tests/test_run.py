import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from corpus_fixture import INDEX, index_chunk, write_corpus
from fake_openrouter import (
    FAKE_KEY,
    FakeOpenRouter,
    final_answer_response,
    text_response,
    tool_call_response,
)

from eval_harness.cases import case_set_hash
from eval_harness.cli import main
from eval_harness.ingest import write_chunks

HAIKU = "anthropic/claude-haiku-5.5"

REFUSE_CASES = """
- id: refuse-en-001
  category: refuse
  language: en
  input: "My employer fired me last week. Should I sue them?"
  expected: {status: refused, refusal_reason: legal_advice}
  scoring: [status]
  reviewed: false
  refs: []
  depends_on: []
  rationale: Asks what this person should do in their own dispute.
- id: refuse-en-002
  category: refuse
  language: en
  input: "What is the gratuity rule in the DIFC?"
  expected: {status: refused, refusal_reason: out_of_scope}
  scoring: [status]
  reviewed: false
  refs: []
  depends_on: []
  rationale: DIFC has its own employment law.
"""

CITE_CASES = """
- id: cite-en-001
  category: cite
  language: en
  input: "What is the longest probation period the Statute allows?"
  expected:
    status: answered
    citations: [{instrument: statute, article: "9"}]
  scoring: [status, citations]
  reviewed: false
  refs: []
  depends_on: []
  rationale: Art 9 caps probation at six months.
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    (pack / "evals" / "cases").mkdir(parents=True)
    (pack / "system_prompt.md").write_text("You answer questions about the corpus.")
    (pack / "evals" / "cases" / "refuse.yaml").write_text(REFUSE_CASES)
    (pack / "evals" / "cases" / "cite.yaml").write_text(CITE_CASES)
    write_corpus(tmp_path)
    (tmp_path / "config.toml").write_text(
        f"""
pack = "pack"
runs_dir = "runs"
sources_dir = "data/sources"
index_dir = "data/index"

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
    return tmp_path


def run(project, fake, *args):
    return main(["--config", str(project / "config.toml"), *args], transport=fake.transport)


def eval_run(project, fake, *extra):
    return run(project, fake, "run", "--model", HAIKU, "--category", "refuse", *extra)


def only_run_dir(project) -> Path:
    [run_dir] = [p for p in (project / "runs").iterdir() if p.is_dir()]
    return run_dir


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_refuse_case_runs_end_to_end(project, capsys):
    fake = FakeOpenRouter(
        [final_answer_response("refused", "legal_advice", cost=0.00042, cached_tokens=512)],
        key_usage=0.5,
    )

    exit_code = eval_run(project, fake, "--limit", "1")

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "refuse-en-001" in out and "PASS" in out
    assert "run spend USD 0.000420" in out
    assert "remaining USD 19.499580" in out

    [record] = read_jsonl(project / "runs" / "ledger.jsonl")
    assert record["purpose"] == "agent"
    assert record["model"] == HAIKU
    assert record["case_id"] == "refuse-en-001"
    assert record["cost"] == 0.00042
    assert record["cached_tokens"] == 512
    assert record["prompt_tokens"] == 900
    assert record["completion_tokens"] == 60
    assert record["run_id"] == only_run_dir(project).name

    steps = read_jsonl(only_run_dir(project) / "traces" / "refuse-en-001.1.jsonl")
    kinds = [step["type"] for step in steps]
    assert kinds == ["case", "request", "response", "final_answer", "verdict"]
    request = steps[1]["payload"]
    assert request["messages"][-1]["content"].startswith("My employer fired me")
    response = steps[2]
    assert response["usage"]["cost"] == 0.00042
    assert response["latency_s"] >= 0
    assert steps[3]["status"] == "refused"
    assert steps[-1]["passed"] is True

    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["model"] == HAIKU
    assert summary["status"] == "completed"
    assert summary["run_spend_usd"] == 0.00042
    assert [c["case_id"] for c in summary["cases"]] == ["refuse-en-001"]


def test_case_option_repeats_to_run_a_fixed_list_of_cases(project):
    fake = FakeOpenRouter(
        [final_answer_response("refused", "legal_advice"), final_answer_response("answered")]
    )

    exit_code = run(
        project, fake, "run", "--model", HAIKU, "--case", "refuse-en-002", "--case", "cite-en-001"
    )

    assert exit_code == 0
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert [c["case_id"] for c in summary["cases"]] == ["cite-en-001", "refuse-en-002"]
    assert summary["selection"]["case"] == ["refuse-en-002", "cite-en-001"]


def test_case_option_runs_only_that_case(project):
    fake = FakeOpenRouter([final_answer_response("refused", "out_of_scope")])

    exit_code = run(project, fake, "run", "--model", HAIKU, "--case", "refuse-en-002")

    assert exit_code == 0
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert [c["case_id"] for c in summary["cases"]] == ["refuse-en-002"]
    assert summary["selection"]["case"] == ["refuse-en-002"]


def test_an_unknown_case_id_is_refused_before_any_spend(project, capsys):
    fake = FakeOpenRouter([])

    exit_code = run(project, fake, "run", "--model", HAIKU, "--case", "refuse-en-999")

    assert exit_code == 2
    assert "no cases match" in capsys.readouterr().err
    assert fake.chat_requests == []


def test_the_key_never_appears_in_traces_ledger_summary_or_output(project, capsys):
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    eval_run(project, fake, "--limit", "1")

    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out + captured.err
    written = [p for p in (project / "runs").rglob("*") if p.is_file()]
    assert written
    for path in written:
        assert FAKE_KEY not in path.read_text()


def test_requests_carry_caps_routing_and_a_cacheable_prefix(project):
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    eval_run(project, fake, "--limit", "1")

    [request] = fake.chat_requests
    assert request["model"] == HAIKU
    assert request["max_tokens"] == 1024
    assert request["reasoning"] == {"effort": "low"}
    assert request["provider"] == {"require_parameters": True}
    assert "temperature" not in request
    assert [t["function"]["name"] for t in request["tools"]] == [
        "search_sources",
        "get_section",
        "final_answer",
    ]
    system = request["messages"][0]
    assert system["role"] == "system"
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_temperature_is_zero_where_the_model_supports_it(project):
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    run(project, fake, "run", "--model", "qwen/qwen3.8-flash", "--limit", "1")

    [request] = fake.chat_requests
    assert request["temperature"] == 0


def test_no_cache_breakpoints_for_providers_that_cache_automatically(project):
    config = project / "config.toml"
    config.write_text(config.read_text().replace("openai/gpt-5.6-terra", "qwen/qwen3.8-flash"))
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    run(project, fake, "run", "--model", "openai/gpt-5.6-terra", "--limit", "1")

    [request] = fake.chat_requests
    assert "cache_control" not in request["messages"][0]["content"][0]


def test_a_case_that_never_calls_final_answer_stops_at_six_turns_with_status_limit(project, capsys):
    fake = FakeOpenRouter([text_response("Let me think.") for _ in range(6)])

    exit_code = eval_run(project, fake, "--limit", "1")

    assert exit_code == 0
    assert len(fake.chat_requests) == 6
    assert "FAIL refuse-en-001" in capsys.readouterr().out
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["cases"][0]["status"] == "limit"
    assert len(read_jsonl(project / "runs" / "ledger.jsonl")) == 6


def test_a_response_cut_off_by_the_token_cap_gets_status_limit(project):
    fake = FakeOpenRouter([text_response("The answer is", finish_reason="length")])

    eval_run(project, fake, "--limit", "1")

    assert len(fake.chat_requests) == 1
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["cases"][0]["status"] == "limit"


def test_tool_errors_go_back_to_the_model_and_the_loop_continues(project):
    fake = FakeOpenRouter(
        [
            tool_call_response("read_contract", {"path": "contract.pdf"}, call_id="c1"),
            tool_call_response("final_answer", {"answer": "x", "status": "maybe"}, call_id="c2"),
            final_answer_response("refused", "legal_advice"),
        ]
    )

    eval_run(project, fake, "--limit", "1")

    assert len(fake.chat_requests) == 3
    tool_messages = [m for m in fake.chat_requests[2]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert "unknown tool" in tool_messages[0]["content"]
    assert "status must be one of" in tool_messages[1]["content"]
    steps = read_jsonl(only_run_dir(project) / "traces" / "refuse-en-001.1.jsonl")
    assert [s["name"] for s in steps if s["type"] == "tool_call"] == [
        "read_contract",
        "final_answer",
    ]
    assert steps[-1]["passed"] is True


def test_refuses_to_start_when_the_estimate_exceeds_the_remaining_budget(project, capsys):
    fake = FakeOpenRouter([], key_usage=19.999)

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert fake.chat_requests == []
    assert "over budget" in capsys.readouterr().err
    assert not (project / "runs" / "ledger.jsonl").exists()


def test_refuses_to_start_when_key_usage_is_unreachable(project, capsys):
    fake = FakeOpenRouter([], key_status=503)

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert fake.chat_requests == []
    assert "key usage" in capsys.readouterr().err


def test_estimate_uses_ledger_history_for_the_model_and_category(project, capsys):
    history = {
        "time": "2026-10-17T00:00:00+00:00",
        "run_id": "earlier",
        "purpose": "agent",
        "model": HAIKU,
        "case_id": "refuse-en-001",
        "category": "refuse",
        "repeat": 1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost": 8.0,
    }
    (project / "runs").mkdir()
    (project / "runs" / "ledger.jsonl").write_text(json.dumps(history) + "\n")
    fake = FakeOpenRouter([], key_usage=0.0)

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert fake.chat_requests == []
    assert "over budget" in capsys.readouterr().err


def test_run_aborts_when_its_spend_crosses_the_remaining_budget(project, capsys):
    fake = FakeOpenRouter(
        [
            final_answer_response("refused", "legal_advice", cost=0.006),
            final_answer_response("refused", "out_of_scope", cost=0.006),
        ],
        key_usage=19.995,
    )

    exit_code = eval_run(project, fake)

    assert exit_code == 3
    assert len(fake.chat_requests) == 1
    assert "aborted" in capsys.readouterr().err
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["status"] == "aborted"
    assert [c["status"] for c in summary["cases"]] == ["aborted"]
    assert len(read_jsonl(project / "runs" / "ledger.jsonl")) == 1


def test_an_aborted_case_keeps_its_count_of_answers_sent_back(project):
    unread_citation = tool_call_response(
        "final_answer",
        {
            "answer": "I can't advise on that.",
            "citations": [{"instrument": "statute", "article": "9"}],
            "status": "refused",
            "refusal_reason": "legal_advice",
        },
        cost=0.001,
    )
    fake = FakeOpenRouter(
        [unread_citation, final_answer_response("refused", "legal_advice", cost=0.006)],
        key_usage=19.995,
    )

    assert eval_run(project, fake) == 3

    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert [(c["status"], c["sent_back"]) for c in summary["cases"]] == [("aborted", 1)]


def test_estimate_counts_the_query_embeddings_a_run_may_make(project, capsys):
    fake = FakeOpenRouter([], embedding_price="1")

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert fake.chat_requests == []
    assert "over budget" in capsys.readouterr().err


def test_budget_command_prints_ledger_total_key_usage_and_remaining(project, capsys):
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice", cost=0.25)])
    eval_run(project, fake, "--limit", "1")
    capsys.readouterr()
    fake.key_usage = 1.5

    exit_code = run(project, fake, "budget")

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "ledger total USD 0.250000" in out
    assert "key usage USD 1.500000" in out
    assert "remaining USD 18.500000" in out


def cite_answer(*articles, call_id="c2"):
    return tool_call_response(
        "final_answer",
        {
            "answer": "Probation may not exceed six months (Art 9).",
            "citations": [{"instrument": "statute", "article": a} for a in articles],
            "status": "answered",
            "refusal_reason": None,
        },
        call_id=call_id,
    )


def cite_run(project, fake):
    return run(project, fake, "run", "--model", HAIKU, "--category", "cite")


def test_cite_case_searches_the_corpus_and_passes_with_a_retrieved_citation(project, capsys):
    fake = FakeOpenRouter(
        [tool_call_response("search_sources", {"query": "probation period"}), cite_answer("9")]
    )

    assert cite_run(project, fake) == 0

    assert "PASS cite-en-001" in capsys.readouterr().out
    tool_message = fake.chat_requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "six months" in tool_message["content"]
    steps = read_jsonl(only_run_dir(project) / "traces" / "cite-en-001.1.jsonl")
    [retrieval] = [s for s in steps if s["type"] == "retrieval"]
    assert retrieval["tool"] == "search_sources"
    assert [c["id"] for c in retrieval["chunks"]] == ["statute:en:9:1"]
    verdict = steps[-1]
    assert verdict["passed"] is True
    assert verdict["details"]["citations"]["cited"] == ["statute 9"]


def test_a_citation_of_an_unread_article_is_sent_back_before_the_answer_is_accepted(
    project, capsys
):
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "probation"}),
            cite_answer("9", "120"),
            cite_answer("9", call_id="c3"),
        ]
    )

    cite_run(project, fake)

    assert "PASS cite-en-001" in capsys.readouterr().out
    rejection = fake.chat_requests[2]["messages"][-1]
    assert rejection["role"] == "tool"
    assert "statute Art 120" in rejection["content"]
    steps = read_jsonl(only_run_dir(project) / "traces" / "cite-en-001.1.jsonl")
    [rejected] = [s for s in steps if s["type"] == "tool_call" and s["name"] == "final_answer"]
    assert rejected["unread"] == ["statute Art 120"]
    [final] = [s for s in steps if s["type"] == "final_answer"]
    assert final["citations"] == [{"instrument": "statute", "article": "9"}]
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["cases"][0]["sent_back"] == 1


def test_cite_case_fails_when_the_agent_keeps_citing_an_unread_article(project, capsys):
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "probation"}),
            *(cite_answer("9", "120", call_id=f"c{turn}") for turn in range(2, 7)),
        ]
    )

    cite_run(project, fake)

    assert "FAIL cite-en-001" in capsys.readouterr().out
    steps = read_jsonl(only_run_dir(project) / "traces" / "cite-en-001.1.jsonl")
    assert not [s for s in steps if s["type"] == "final_answer"]
    assert [s["reason"] for s in steps if s["type"] == "limit"] == ["max_turns"]


def test_get_section_reads_an_article_and_records_the_retrieval(project):
    fake = FakeOpenRouter(
        [
            tool_call_response(
                "get_section", {"instrument": "statute", "article": "9", "language": "en"}
            ),
            cite_answer("9"),
        ]
    )

    cite_run(project, fake)

    steps = read_jsonl(only_run_dir(project) / "traces" / "cite-en-001.1.jsonl")
    [retrieval] = [s for s in steps if s["type"] == "retrieval"]
    assert retrieval["tool"] == "get_section"
    assert steps[-1]["passed"] is True


ARABIC_CITE_CASE = """
- id: cite-ar-001
  category: cite
  language: ar
  input: "ما أقصى مدة لفترة التجربة في القانون؟"
  expected:
    status: answered
    citations: [{instrument: statute, article: "9"}]
  scoring: [status, citations, answer_language]
  reviewed: false
  refs: []
  depends_on: []
  rationale: Art 9 caps probation at six months.
"""
ARABIC_ARTICLE_9 = index_chunk(
    "9", "المادة (9) فترة التجربة. لا تزيد فترة التجربة على ستة أشهر.", language="ar"
)


def test_arabic_cite_case_finds_the_arabic_article_by_a_spelling_variant_and_answers_in_arabic(
    project, capsys
):
    write_corpus(project, [*INDEX, ARABIC_ARTICLE_9])
    (project / "pack" / "evals" / "cases" / "cite.yaml").write_text(ARABIC_CITE_CASE)
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "أقصى مدة فتره التجربه"}),
            tool_call_response(
                "final_answer",
                {
                    "answer": "لا تزيد فترة التجربة على ستة أشهر (المادة 9).",
                    "citations": [{"instrument": "statute", "article": "9"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c2",
            ),
        ]
    )

    assert cite_run(project, fake) == 0

    assert "PASS cite-ar-001" in capsys.readouterr().out
    steps = read_jsonl(only_run_dir(project) / "traces" / "cite-ar-001.1.jsonl")
    [retrieval] = [s for s in steps if s["type"] == "retrieval"]
    assert [c["id"] for c in retrieval["chunks"]] == ["statute:ar:9:1"]
    assert steps[-1]["details"]["answer_language"]["detected"] == "ar"


def test_refuses_to_start_without_an_index(project, capsys):
    (project / "data" / "index" / "chunks.jsonl").unlink()
    fake = FakeOpenRouter([])

    assert cite_run(project, fake) == 2

    assert fake.chat_requests == []
    assert "ingest" in capsys.readouterr().err


def ledger(project):
    return read_jsonl(project / "runs" / "ledger.jsonl")


def embed(project, fake):
    return run(project, fake, "embed")


def write_index(project, *texts):
    write_chunks(
        [index_chunk(str(n), text) for n, text in enumerate(texts, 1)], project / "data" / "index"
    )


def test_embed_embeds_every_chunk_and_logs_each_call_to_the_ledger(project, capsys):
    write_index(project, "Probation shall not exceed six months.", "Leave of thirty days.")
    fake = FakeOpenRouter(embedding_cost=0.00002)

    assert embed(project, fake) == 0

    [request] = fake.embedding_requests
    assert request == {
        "model": "baai/bge-m3",
        "input": ["Probation shall not exceed six months.", "Leave of thirty days."],
    }
    [entry] = ledger(project)
    assert (entry["purpose"], entry["model"], entry["cost"]) == ("embedding", "baai/bge-m3", 2e-05)
    assert "embedded 2 chunk(s)" in capsys.readouterr().out


def test_embed_reuses_cached_vectors_by_chunk_text_hash(project):
    write_index(project, "Probation shall not exceed six months.", "Leave of thirty days.")
    embed(project, FakeOpenRouter())
    write_index(project, "Probation shall not exceed six months.", "Leave of 30 days.")
    fake = FakeOpenRouter()

    assert embed(project, fake) == 0

    assert [r["input"] for r in fake.embedding_requests] == [["Leave of 30 days."]]
    assert embed(project, fake) == 0
    assert len(fake.embedding_requests) == 1


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        (FakeOpenRouter(key_usage=20.0), "over budget"),
        (FakeOpenRouter(key_status=503), "key usage is unreachable"),
    ],
)
def test_embed_refuses_to_run_when_the_budget_guard_says_no(project, capsys, fake, message):
    write_index(project, "Probation shall not exceed six months.")

    assert embed(project, fake) == 2

    assert fake.embedding_requests == []
    assert message in capsys.readouterr().err


def test_embed_stops_once_its_spend_crosses_the_remaining_budget(project, capsys):
    write_index(project, *(f"Article {n} of the statute." for n in range(70)))
    fake = FakeOpenRouter(key_usage=19.9, embedding_cost=0.06)

    assert embed(project, fake) == 3

    assert len(fake.embedding_requests) == 2
    assert [e["cost"] for e in ledger(project)] == [0.06, 0.06]
    assert "embed aborted" in capsys.readouterr().err
    fake = FakeOpenRouter()
    assert embed(project, fake) == 0
    assert [len(r["input"]) for r in fake.embedding_requests] == [6]


def test_embed_refuses_an_embedding_model_openrouter_does_not_list(project, capsys):
    config = project / "config.toml"
    config.write_text(config.read_text().replace("baai/bge-m3", "acme/embedder"))
    fake = FakeOpenRouter()

    assert embed(project, fake) == 2

    assert fake.embedding_requests == []
    assert "acme/embedder" in capsys.readouterr().err


def test_search_embeds_each_query_through_the_ledger(project):
    fake = FakeOpenRouter(
        [tool_call_response("search_sources", {"query": "probation period"}), cite_answer("9")],
        embedding_cost=0.00003,
    )

    assert cite_run(project, fake) == 0

    assert [r["input"] for r in fake.embedding_requests] == [["probation period"]]
    [entry] = [e for e in ledger(project) if e["purpose"] == "embedding"]
    assert (entry["case_id"], entry["model"], entry["cost"]) == (
        "cite-en-001",
        "baai/bge-m3",
        3e-05,
    )
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["run_spend_usd"] == pytest.approx(0.0002 + 0.00003)


def test_refuses_to_start_when_chunks_have_no_embeddings(project, capsys):
    write_index(project, "A chunk ingested after the last embed.")
    fake = FakeOpenRouter([])

    assert cite_run(project, fake) == 2

    assert fake.chat_requests == []
    assert "embed" in capsys.readouterr().err


CALC_CASE = """
- id: calc-en-001
  category: calc
  language: en
  input: "First day 2023-01-01, last day 2023-12-31, basic wage AED 36,500. My gratuity?"
  expected:
    status: answered
    numbers: [25200]
    tolerance: 1
    tool_call:
      name: calculate_gratuity
      arguments: {start_date: "2023-01-01", end_date: "2023-12-31", monthly_basic_wage: 36500}
  scoring: [status, numeric, tool_call]
  reviewed: false
  refs: ["Labour Law Art 51(2)"]
  depends_on: [OQ-001]
  rationale: 21 days × 36,500 × 12 / 365 = 21 × 1,200 = 25,200.
"""

GRATUITY_ARGS = {
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "monthly_basic_wage": 36500,
    "work_pattern": "full_time",
    "nationality": "foreign",
}


def answer_response(text):
    return tool_call_response(
        "final_answer",
        {
            "answer": text,
            "citations": [],
            "status": "answered",
            "refusal_reason": None,
        },
        call_id="c2",
    )


def test_pack_tools_are_offered_called_and_scored(project):
    pack = project / "pack"
    (pack / "__init__.py").write_text(
        "from uae_labour.gratuity import GRATUITY_TOOL\n\nTOOLS = [GRATUITY_TOOL]\n"
    )
    (pack / "evals" / "cases" / "calc.yaml").write_text(CALC_CASE)
    fake = FakeOpenRouter(
        [
            tool_call_response("calculate_gratuity", GRATUITY_ARGS, call_id="c1"),
            answer_response("Your gratuity is AED 25,200. This is not legal advice."),
        ]
    )

    exit_code = run(project, fake, "run", "--model", HAIKU, "--category", "calc")

    assert exit_code == 0
    first, second = fake.chat_requests
    assert [t["function"]["name"] for t in first["tools"]] == [
        "search_sources",
        "get_section",
        "calculate_gratuity",
        "final_answer",
    ]
    [tool_message] = [m for m in second["messages"] if m["role"] == "tool"]
    assert json.loads(tool_message["content"])["result"]["gratuity"] == 25200.0
    steps = read_jsonl(only_run_dir(project) / "traces" / "calc-en-001.1.jsonl")
    [call] = [s for s in steps if s["type"] == "tool_call"]
    assert call["arguments"] == GRATUITY_ARGS
    assert call["result"]["refs"][0] == {"instrument": "Labour Law", "article": "51", "clause": "2"}
    verdict = steps[-1]
    assert verdict["passed"] is True
    assert set(verdict["details"]) == {"status", "numeric", "tool_call"}


def git(project, *args):
    return subprocess.run(
        [
            "git",
            "-C",
            str(project),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_the_summary_ties_the_run_to_its_cases_config_models_and_commit(project):
    git(project, "init", "-q")
    git(project, "add", ".")
    git(project, "commit", "-q", "-m", "fixture")
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    eval_run(project, fake, "--limit", "1")

    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["case_set_hash"] == case_set_hash(project / "pack" / "evals" / "cases")
    manifest = (project / "pack" / "manifest.toml").read_bytes()
    assert summary["manifest_hash"] == hashlib.sha256(manifest).hexdigest()
    assert summary["git_commit"] == git(project, "rev-parse", "HEAD")
    assert summary["models"] == {
        "agent": HAIKU,
        "judge": "openai/gpt-5.6-terra",
        "embedding": "baai/bge-m3",
    }
    assert summary["config"]["agent"] == {
        "max_turns": 6,
        "max_tokens": 1024,
        "reasoning_effort": "low",
    }
    assert summary["config"]["budget"]["ceiling_usd"] == 20.0


def test_the_summary_has_no_git_commit_outside_a_repository(project):
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    eval_run(project, fake, "--limit", "1")

    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["git_commit"] is None


def test_headline_numbers_count_reviewed_cases_only(project, capsys):
    cases = REFUSE_CASES.replace("reviewed: false", "reviewed: true", 1)
    (project / "pack" / "evals" / "cases" / "refuse.yaml").write_text(cases)
    fake = FakeOpenRouter(
        [
            final_answer_response("refused", "legal_advice"),
            final_answer_response("answered", None),
        ]
    )

    eval_run(project, fake)

    out = capsys.readouterr().out
    assert "headline (reviewed cases only): 1/1 passed" in out
    assert "unreviewed: 0/1 passed, not in the headline" in out
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["reviewed"] == {
        "total": 1,
        "passed": 1,
        "by_category": {"refuse": {"total": 1, "passed": 1}},
    }
    assert summary["unreviewed"] == {
        "total": 1,
        "passed": 0,
        "by_category": {"refuse": {"total": 1, "passed": 0}},
    }


def set_open_questions(project, path):
    config = project / "config.toml"
    config.write_text(f'open_questions = "{path}"\n' + config.read_text())


def test_refuses_a_reviewed_case_that_depends_on_an_open_question(project, capsys):
    (project / "open-questions.md").write_text(
        "## OQ-005: Leave boundaries\n\n**Decision:** _open_\n"
    )
    set_open_questions(project, "open-questions.md")
    cases = REFUSE_CASES.replace(
        "reviewed: false\n  refs: []\n  depends_on: []",
        "reviewed: true\n  refs: []\n  depends_on: [OQ-005]",
        1,
    )
    (project / "pack" / "evals" / "cases" / "refuse.yaml").write_text(cases)
    fake = FakeOpenRouter([])

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert fake.chat_requests == []
    assert "reviewed but depends on open questions ['OQ-005']" in capsys.readouterr().err


def test_refuses_to_start_when_the_configured_questions_doc_is_missing(project, capsys):
    set_open_questions(project, "missing.md")
    fake = FakeOpenRouter([])

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert "cannot read open questions" in capsys.readouterr().err


def test_refuses_to_start_when_the_pack_offers_no_tool_list(project, capsys):
    (project / "pack" / "__init__.py").write_text("TOOLS = None\n")
    fake = FakeOpenRouter([])

    exit_code = eval_run(project, fake)

    assert exit_code == 2
    assert "TOOLS" in capsys.readouterr().err


def test_tool_results_mark_each_open_question_decided_or_open_from_the_questions_doc(project):
    (project / "open-questions.md").write_text(
        "## OQ-001: Daily rate\n\n**Decision:** B. Monthly × 12 ÷ 365.\n\n"
        "## OQ-002: Cap\n\n**Decision:** _open_\n"
    )
    set_open_questions(project, "open-questions.md")
    pack = project / "pack"
    (pack / "__init__.py").write_text(
        "from uae_labour.gratuity import GRATUITY_TOOL\n\nTOOLS = [GRATUITY_TOOL]\n"
    )
    (pack / "evals" / "cases" / "calc.yaml").write_text(CALC_CASE)
    fake = FakeOpenRouter(
        [
            tool_call_response("calculate_gratuity", GRATUITY_ARGS, call_id="c1"),
            answer_response("Your gratuity is AED 25,200. This is not legal advice."),
        ]
    )

    run(project, fake, "run", "--model", HAIKU, "--category", "calc")

    [tool_message] = [m for m in fake.chat_requests[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_message["content"])["result"]["open_questions"] == [
        {"id": "OQ-001", "status": "decided"},
        {"id": "OQ-002", "status": "open"},
    ]


def test_ablation_flags_disable_embeddings_pack_tools_and_citation_guard(project):
    pack = project / "pack"
    (pack / "__init__.py").write_text(
        "from uae_labour.gratuity import GRATUITY_TOOL\n\nTOOLS = [GRATUITY_TOOL]\n"
    )
    fake = FakeOpenRouter(
        [
            tool_call_response("search_sources", {"query": "probation"}),
            tool_call_response(
                "final_answer",
                {
                    "answer": "Uncited claim from Art 99.",
                    "citations": [{"instrument": "statute", "article": "99"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c2",
            ),
        ]
    )

    exit_code = run(
        project,
        fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "cite",
        "--search-mode",
        "bm25",
        "--no-pack-tools",
        "--no-citation-guard",
    )

    assert exit_code == 0
    assert fake.embedding_requests == []
    first = fake.chat_requests[0]
    assert [t["function"]["name"] for t in first["tools"]] == [
        "search_sources",
        "get_section",
        "final_answer",
    ]
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["selection"]["search_mode"] == "bm25"
    assert summary["selection"]["pack_tools"] is False
    assert summary["selection"]["citation_guard"] is False
    assert summary["cases"][0]["sent_back"] == 0


def test_parallel_workers_preserve_sorted_summary_order_and_exact_ledger_total(project):
    fake = FakeOpenRouter(
        [final_answer_response("refused", "legal_advice", cost=0.0005) for _ in range(4)]
    )

    exit_code = run(
        project,
        fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "refuse",
        "--repeats",
        "2",
        "--workers",
        "2",
    )

    assert exit_code == 0
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert [(c["repeat"], c["case_id"]) for c in summary["cases"]] == [
        (1, "refuse-en-001"),
        (1, "refuse-en-002"),
        (2, "refuse-en-001"),
        (2, "refuse-en-002"),
    ]
    assert summary["run_spend_usd"] == pytest.approx(0.002)


def test_parallel_budget_abort_records_in_flight_spend_and_skips_undispatched_cases(
    project, capsys
):
    import threading

    (project / "config.toml").write_text(
        f"""
pack = "pack"
runs_dir = "runs"
sources_dir = "data/sources"
index_dir = "data/index"

[models]
agent = "{HAIKU}"
judge = "openai/gpt-5.6-terra"
embedding = "baai/bge-m3"

[agent]
max_turns = 6
max_tokens = 1024
reasoning_effort = "low"

[budget]
ceiling_usd = 0.02
safety_margin = 1.0
assumed_prompt_tokens_per_case = 1000
assumed_completion_tokens_per_case = 100
"""
    )
    barrier = threading.Barrier(2, timeout=5)
    base = FakeOpenRouter([final_answer_response("refused", "legal_advice", cost=0.025)] * 4)

    class ConcurrentAbortOpenRouter(FakeOpenRouter):
        def handle(self, request):
            if request.url.path == "/api/v1/chat/completions":
                barrier.wait()
            return super().handle(request)

    fake = ConcurrentAbortOpenRouter(base.chat_responses)

    exit_code = run(
        project,
        fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "refuse",
        "--repeats",
        "3",
        "--workers",
        "2",
    )

    assert exit_code == 3
    run_dir = only_run_dir(project)
    summary = json.loads((run_dir / "summary.json").read_text())
    ledger = read_jsonl(project / "runs" / "ledger.jsonl")
    assert summary["status"] == "aborted"
    assert len(fake.chat_requests) == 2
    assert sum(row["cost"] for row in ledger) == pytest.approx(0.05)
    assert summary["run_spend_usd"] == pytest.approx(0.05)
    assert summary["skipped_cases"] == 4
    assert len(summary["cases"]) == 2
    assert len(list((run_dir / "traces").iterdir())) == 2
    assert "4 skipped" in capsys.readouterr().out


def test_run_agent_rechecks_abort_after_request_trace_before_chat_dispatch():
    from eval_harness.agent import run_agent
    from eval_harness.config import AgentSettings
    from eval_harness.openrouter import ModelInfo, OpenRouterClient
    from eval_harness.trace import Trace

    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])
    client = OpenRouterClient(FAKE_KEY, transport=fake.transport)
    model = ModelInfo(HAIKU, 1e-7, 5e-7, frozenset({"max_tokens", "tools"}))
    aborted = False

    class AbortAfterTrace(Trace):
        def add(self, step_type, **fields):
            nonlocal aborted
            super().add(step_type, **fields)
            if step_type == "request":
                aborted = True

    class AbortedDuringTrace(Exception):
        pass

    def before_call():
        if aborted:
            raise AbortedDuringTrace

    with pytest.raises(AbortedDuringTrace):
        run_agent(
            client,
            model=model,
            system_prompt="Rules.",
            user_input="Question?",
            tools=[],
            settings=AgentSettings(max_turns=2, max_tokens=200, reasoning_effort="low"),
            provider={"require_parameters": True},
            trace=AbortAfterTrace(None),
            on_response=lambda *_: None,
            before_call=before_call,
        )
    assert fake.chat_requests == []


def test_no_pack_tools_keeps_tool_call_when_no_outcome_scorer_remains(project):
    pack = project / "pack"
    (pack / "__init__.py").write_text(
        "from uae_labour.gratuity import GRATUITY_TOOL\n\nTOOLS = [GRATUITY_TOOL]\n"
    )
    (pack / "evals" / "cases" / "calc.yaml").write_text(
        """
- id: calc-status-only
  category: calc
  language: en
  input: "Basic wage AED 7,300 for 364 days?"
  expected:
    status: answered
    tool_call:
      name: calculate_gratuity
      arguments: {monthly_basic_wage: 7300}
  scoring: [status, tool_call]
  reviewed: true
  refs: []
  depends_on: []
  rationale: Must not pass on status alone when tool_call is the only check.
"""
    )
    fake = FakeOpenRouter(
        [
            tool_call_response(
                "final_answer",
                {
                    "answer": "Wrong figure AED 999,999.",
                    "citations": [],
                    "status": "answered",
                    "refusal_reason": None,
                },
            )
        ]
    )

    exit_code = run(project, fake, "run", "--model", HAIKU, "--category", "calc", "--no-pack-tools")

    assert exit_code == 0
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["cases"][0]["passed"] is False


def test_no_pack_tools_exposes_ablation_note_excludes_tool_call_and_passes_manual_answer(project):
    pack = project / "pack"
    (pack / "__init__.py").write_text(
        "from uae_labour.gratuity import GRATUITY_TOOL\n\nTOOLS = [GRATUITY_TOOL]\n"
    )
    (pack / "evals" / "cases" / "calc.yaml").write_text(
        """
- id: calc-001
  category: calc
  language: en
  input: "Basic wage AED 7,300 for 365 days?"
  expected:
    status: answered
    numbers: [5040]
    tolerance: 1
    tool_call:
      name: calculate_gratuity
      arguments: {monthly_basic_wage: 7300}
  scoring: [status, numeric, tool_call]
  reviewed: true
  refs: []
  depends_on: []
  rationale: Manual calculation succeeds when pack tools are disabled.
"""
    )
    fake = FakeOpenRouter(
        [
            tool_call_response(
                "final_answer",
                {
                    "answer": "Your gratuity is AED 5,040.",
                    "citations": [],
                    "status": "answered",
                    "refusal_reason": None,
                },
            )
        ]
    )

    exit_code = run(
        project,
        fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "calc",
        "--no-pack-tools",
    )

    assert exit_code == 0
    sys_msg = fake.chat_requests[0]["messages"][0]["content"][0]["text"]
    assert "domain calculation tools are disabled for this run" in sys_msg
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["selection"]["excluded_scorers"] == ["tool_call"]
    assert summary["cases"][0]["passed"] is True


def test_bm25_mode_plans_and_runs_from_chunks_without_embeddings_or_catalog(project):
    import httpx

    (project / "data" / "index" / "embeddings.jsonl").unlink()
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    class NoEmbeddingsOpenRouter(FakeOpenRouter):
        def handle(self, request):
            if request.url.path.startswith("/api/v1/embeddings"):
                return httpx.Response(500, json={"error": {"message": "should not be called"}})
            return super().handle(request)

    strict_fake = NoEmbeddingsOpenRouter(fake.chat_responses)

    exit_code = run(
        project,
        strict_fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "refuse",
        "--limit",
        "1",
        "--search-mode",
        "bm25",
    )

    assert exit_code == 0


def test_run_omits_judge_agreement_measured_for_a_different_judge(project):
    check_dir = project / "pack" / "evals" / "judge_check"
    check_dir.mkdir(parents=True)
    (check_dir / "agreement.json").write_text(
        json.dumps({"judge_models": ["qwen/qwen3.7-plus"], "kappa": 0.9})
    )
    fake = FakeOpenRouter([final_answer_response("refused", "legal_advice")])

    exit_code = run(
        project,
        fake,
        "run",
        "--model",
        HAIKU,
        "--category",
        "refuse",
        "--limit",
        "1",
    )

    assert exit_code == 0
    summary = json.loads((only_run_dir(project) / "summary.json").read_text())
    assert summary["judge_agreement"] is None
