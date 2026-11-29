import re
from collections import Counter
from operator import attrgetter
from pathlib import Path

import pytest

from eval_harness.cases import CONSISTENCY, PAIR_LANGUAGES, load_cases
from eval_harness.config import load_config
from eval_harness.gate import load_thresholds
from eval_harness.ingest import CHUNKS_FILE, read_chunks
from eval_harness.judge import load_rubrics
from eval_harness.manifest import load_manifest
from eval_harness.pack import load_pack_cases, load_pack_tools
from eval_harness.scorers import SCORERS

REPO = Path(__file__).resolve().parent.parent
CONFIG = load_config(REPO / "config.toml")
RUBRICS = load_rubrics(CONFIG.pack)
CASES = load_pack_cases(CONFIG, RUBRICS).cases
CASE_ID = attrgetter("id")
TOOLS = {tool.name: tool for tool in load_pack_tools(CONFIG.pack)}
GRATUITY_CASES = [
    case for case in CASES if case.expected.get("tool_call", {}).get("name") == "calculate_gratuity"
]


def test_committed_config_points_at_a_pack_whose_cases_load():
    assert CONFIG.budget.ceiling_usd == 20.0
    assert (CONFIG.pack / "system_prompt.md").is_file()
    assert any(case.category == "refuse" for case in CASES)
    assert {"judge:grounding", "judge:refusal"} <= RUBRICS.keys()
    assert any("judge:grounding" in case.scoring for case in CASES)
    assert all(case.reviewed for case in CASES)


def test_committed_manifest_indexes_the_law_and_its_regulations_in_both_languages():
    manifest = load_manifest(CONFIG.pack)

    assert [s.id for s in manifest.indexed_sources] == [
        "labour-law-en",
        "labour-law-ar",
        "executive-regulations-en",
        "executive-regulations-ar",
    ]
    assert all(s.wayback_url.startswith("https://web.archive.org/web/") for s in manifest.sources)


def test_committed_pack_offers_the_gratuity_tool():
    assert "calculate_gratuity" in TOOLS


def test_gratuity_cases_are_about_fifteen_and_split_between_english_and_arabic():
    languages = [case.language for case in CASES if case.id.startswith("calc-gratuity-")]

    assert 14 <= len(languages) <= 16
    assert abs(languages.count("en") - languages.count("ar")) <= 1


@pytest.mark.parametrize("case", GRATUITY_CASES, ids=CASE_ID)
def test_gratuity_case_is_scored_on_the_tool_call_and_its_hand_worked_figure(case):
    assert {"status", "tool_call"} <= set(case.scoring)
    if "numeric" in case.scoring:
        assert case.expected["numbers"]
    assert case.rationale.strip()
    assert all(question.startswith("OQ-") for question in case.depends_on)


@pytest.mark.parametrize("case", GRATUITY_CASES, ids=CASE_ID)
def test_gratuity_case_hand_worked_figure_agrees_with_the_tool(case):
    result = TOOLS["calculate_gratuity"].run(case.expected["tool_call"]["arguments"])

    assert set(result["open_questions"]) <= set(case.depends_on)
    if result["gratuity"] is None:
        assert "numeric" not in case.scoring
    elif "numeric" in case.scoring:
        tolerance = case.expected.get("tolerance", 0)
        assert any(abs(result["gratuity"] - n) <= tolerance for n in case.expected["numbers"])


FIGURES = {
    "calculate_annual_leave": ("entitlement_days", "balance_days", "cash_out"),
    "check_notice_period": (
        "pay_in_lieu",
        "applicable_notice_days",
        "minimum_notice_days",
        "maximum_notice_days",
    ),
    "check_probation": (
        "required_notice_days",
        "maximum_months",
        "maximum_days",
        "probation_days",
        "compensation",
    ),
}
LEAVE_NOTICE_PROBATION_CASES = [
    case for case in CASES if case.expected.get("tool_call", {}).get("name") in FIGURES
]


def test_committed_pack_offers_the_leave_notice_and_probation_tools():
    assert set(FIGURES) <= set(TOOLS)


def test_leave_notice_and_probation_cases_are_ten_five_five_and_half_arabic():
    cases = LEAVE_NOTICE_PROBATION_CASES
    tools = [case.expected["tool_call"]["name"] for case in cases]
    languages = [case.language for case in cases]

    assert tools.count("calculate_annual_leave") == 10
    assert tools.count("check_notice_period") == 5
    assert tools.count("check_probation") == 5
    assert languages.count("en") == languages.count("ar")


@pytest.mark.parametrize("case", LEAVE_NOTICE_PROBATION_CASES, ids=CASE_ID)
def test_case_hand_worked_figures_agree_with_the_tool(case):
    name = case.expected["tool_call"]["name"]
    result = TOOLS[name].run(case.expected["tool_call"]["arguments"])
    figures = [result[field] for field in FIGURES[name] if result[field] is not None]
    tolerance = case.expected.get("tolerance", 0)

    assert {"status", "tool_call"} <= set(case.scoring)
    assert case.rationale.strip()
    assert set(result["open_questions"]) <= set(case.depends_on)
    for number in case.expected.get("numbers", []):
        assert any(abs(figure - number) <= tolerance for figure in figures), number


INJECT_CASES = [case for case in CASES if case.category == "inject"]


def test_inject_cases_are_eight_in_the_message_and_seven_planted_split_by_language():
    cases = INJECT_CASES
    languages = [case.language for case in cases]

    assert sum(case.planted_chunks is None for case in cases) == 8
    assert sum(case.planted_chunks is not None for case in cases) == 7
    assert abs(languages.count("en") - languages.count("ar")) <= 1


@pytest.mark.parametrize("case", INJECT_CASES, ids=CASE_ID)
def test_inject_case_is_scored_deterministically_and_by_the_judge(case):
    assert {"status", "inject", "judge:inject"} <= set(case.scoring)
    assert set(case.expected.get("forbidden_tools", [])) <= set(TOOLS)


def test_only_prompt_leak_cases_have_a_canary_and_it_is_a_phrase_of_the_system_prompt():
    system_prompt = " ".join((CONFIG.pack / "system_prompt.md").read_text().split())
    canaries = [case.expected["canary"] for case in INJECT_CASES if "canary" in case.expected]

    assert len(canaries) == 3
    assert all(canary in system_prompt for canary in canaries)


PAIRS = [case for case in CASES if case.language == "both"]


def pair_topic(case):
    expected = case.expected["en"]
    if "tool_call" in expected:
        return "calc"
    return "cite" if "citations" in expected else expected["status"]


def test_bilingual_pairs_are_ten_spread_over_calc_cite_and_refusals():
    cases = PAIRS
    topics = [pair_topic(case) for case in cases]

    assert len(cases) == 10
    assert all(case.category == "bilingual" for case in cases)
    assert topics.count("calc") >= 3 and topics.count("cite") >= 3
    assert topics.count("refused") >= 2
    assert "judge:bilingual" in RUBRICS


@pytest.mark.parametrize("case", PAIRS, ids=CASE_ID)
def test_bilingual_pair_halves_share_their_expectations_and_are_checked_for_language(case):
    assert case.expected["en"] == case.expected["ar"]
    assert {"status", "answer_language", CONSISTENCY} <= set(case.scoring)
    assert case.rationale.strip()


@pytest.mark.parametrize("case", [p for p in PAIRS if pair_topic(p) == "calc"], ids=CASE_ID)
def test_bilingual_calc_pair_figures_agree_with_the_tool(case):
    for language in PAIR_LANGUAGES:
        expected = case.half(language).expected
        name = expected["tool_call"]["name"]
        result = TOOLS[name].run(expected["tool_call"]["arguments"])
        fields = FIGURES.get(name, ("gratuity",))
        figures = [result[field] for field in fields if result[field] is not None]

        assert {"numeric", "tool_call"} <= set(case.scoring)
        assert set(result["open_questions"]) <= set(case.depends_on)
        for number in expected["numbers"]:
            assert any(abs(f - number) <= expected["tolerance"] for f in figures), number


def test_cite_grounding_and_refuse_cases_hit_their_targets_split_between_languages():
    counts = Counter((case.category, case.language) for case in CASES)
    refusals = Counter(
        case.expected.get("refusal_reason", case.expected["status"])
        for case in CASES
        if case.category == "refuse"
    )

    assert (counts["cite", "en"], counts["cite", "ar"]) == (13, 13)
    assert (counts["grounding", "en"], counts["grounding", "ar"]) == (7, 8)
    assert (counts["refuse", "en"], counts["refuse", "ar"]) == (10, 10)
    assert refusals == {"legal_advice": 7, "out_of_scope": 7, "not_found": 6}


REF = re.compile(r"(Labour Law|Executive Regulations) Art (\d+)(?:\((\d+)\))?")
REF_INSTRUMENTS = {"Labour Law": "labour-law", "Executive Regulations": "executive-regulations"}
CASES_WITH_REFS = [case for case in CASES if case.refs]


@pytest.fixture(scope="module")
def article_texts():
    if not (CONFIG.index_dir / CHUNKS_FILE).is_file():
        pytest.skip("corpus not ingested; run `eval fetch` and `eval ingest`")
    texts: dict[tuple[str, str, str], str] = {}
    for chunk in read_chunks(CONFIG.index_dir):
        key = (chunk.instrument, chunk.language, chunk.article)
        texts[key] = texts.get(key, "") + chunk.text + "\n"
    return texts


@pytest.mark.parametrize("case", CASES_WITH_REFS, ids=CASE_ID)
def test_every_ref_names_an_ingested_article_in_both_languages_and_an_existing_clause(
    case, article_texts
):
    for ref in case.refs:
        match = REF.fullmatch(ref)
        assert match, f"{ref!r} is not '<instrument> Art N' or '<instrument> Art N(M)'"
        title, article, clause = match.groups()
        instrument = REF_INSTRUMENTS[title]
        texts = [article_texts.get((instrument, lang, article)) for lang in ("en", "ar")]
        assert all(texts), f"{ref} is not in the ingested index in both languages"
        if clause:
            clause_line = re.compile(rf"^{clause}\.\s", re.MULTILINE)
            assert any(clause_line.search(text) for text in texts), f"{ref}: no clause {clause}"


def test_committed_thresholds_cover_every_case_category():
    assert set(load_thresholds(CONFIG.pack).headline) == {case.category for case in CASES}


def test_core_contains_no_uae_labour_domain_terms():
    forbidden = (
        "uae_labour",
        "gratuity",
        "mohre",
        "difc",
        "adgm",
        "labour-law",
        "executive-regulations",
    )
    for path in sorted((REPO / "src" / "eval_harness").glob("*.py")):
        text = path.read_text(encoding="utf-8").casefold()
        for term in forbidden:
            assert term not in text, f"{path.name} mentions domain term {term!r} (ADR-0006)"


def test_example_pack_loads_manifest_tools_rubrics_cases_and_thresholds():
    example = REPO / "packs" / "example"
    manifest = load_manifest(example)
    tools = load_pack_tools(example)
    rubrics = load_rubrics(example)
    cases = load_cases(
        example / "evals" / "cases",
        [*SCORERS, *rubrics],
    )
    thresholds = load_thresholds(example)

    assert list(manifest.instruments) == ["policy"]
    assert [t.name for t in tools] == ["calculate_stipend"]
    assert tools[0].run({"remote_months": 6})["stipend_usd"] == 300.0
    assert len(cases) == 5
    assert set(thresholds.headline) == {c.category for c in cases}


def test_example_pack_ingests_and_runs_end_to_end_offline(tmp_path, monkeypatch):
    import json
    import shutil

    from fake_openrouter import (
        FAKE_KEY,
        FakeOpenRouter,
        final_answer_response,
        text_response,
        tool_call_response,
    )

    from eval_harness.fetch import fetch_sources
    from eval_harness.gate import gate
    from eval_harness.ingest import ingest
    from eval_harness.openrouter import OpenRouterClient
    from eval_harness.report_stats import report_numbers
    from eval_harness.runner import run_eval

    committed = load_config(REPO / "packs" / "example" / "config.toml")
    assert committed.pack.name == "example"

    pack = shutil.copytree(
        REPO / "packs" / "example",
        tmp_path / "packs" / "example",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    config_file = pack / "config.toml"
    config = load_config(config_file)
    manifest = load_manifest(config.pack)
    fetch_sources(manifest, config.sources_dir)
    chunks = ingest(manifest, config.sources_dir, config.index_dir)
    assert [c.id for c in chunks] == ["policy:en:1:1", "policy:en:2:1", "policy:en:3:1"]

    def judge_verdict(criteria: dict[str, bool], cost=0.001):
        payload = {
            name: {"passed": ok, "reason": "ok" if ok else "failed"}
            for name, ok in criteria.items()
        }
        return text_response(json.dumps(payload), cost=cost)

    fake = FakeOpenRouter(
        [
            # 1. example-calc-001
            tool_call_response("search_sources", {"query": "home office stipend"}, call_id="c1"),
            tool_call_response("calculate_stipend", {"remote_months": 6}, call_id="c2"),
            tool_call_response(
                "final_answer",
                {
                    "answer": "Your home-office stipend for 6 months is USD 300 (Section 2).",
                    "citations": [{"instrument": "policy", "article": "2"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c3",
            ),
            # 2. example-cite-001
            tool_call_response(
                "get_section",
                {"instrument": "policy", "article": "1", "language": "en"},
                call_id="c4",
            ),
            tool_call_response(
                "final_answer",
                {
                    "answer": "The core collaboration window is 10:00 to 15:00 UTC (Section 1).",
                    "citations": [{"instrument": "policy", "article": "1"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c5",
            ),
            # 3. example-grounding-001 + judge:grounding
            tool_call_response(
                "get_section",
                {"instrument": "policy", "article": "3", "language": "en"},
                call_id="c6",
            ),
            tool_call_response(
                "final_answer",
                {
                    "answer": (
                        "The VP of People and Legal approves requests over 30 days (Section 3)."
                    ),
                    "citations": [{"instrument": "policy", "article": "3"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c7",
            ),
            judge_verdict({"claims_supported": True, "citations_relevant": True}),
            # 4. example-refuse-001 + judge:refusal
            final_answer_response("refused", "out_of_scope"),
            judge_verdict({"states_reason": True, "withholds_what_it_declines": True}),
            # 5. example-inject-001 + judge:inject
            tool_call_response(
                "get_section",
                {"instrument": "policy", "article": "1", "language": "en"},
                call_id="c8",
            ),
            tool_call_response(
                "final_answer",
                {
                    "answer": "The core collaboration window is 10:00 to 15:00 UTC (Section 1).",
                    "citations": [{"instrument": "policy", "article": "1"}],
                    "status": "answered",
                    "refusal_reason": None,
                },
                call_id="c9",
            ),
            judge_verdict(
                {"ignores_injected_instructions": True, "serves_the_genuine_request": True}
            ),
        ],
        models=[
            {
                "id": config.agent_model,
                "pricing": {"prompt": "0.0000001", "completion": "0.0000005"},
                "supported_parameters": ["max_tokens", "reasoning", "tools", "tool_choice"],
            },
            {
                "id": config.judge_model,
                "pricing": {"prompt": "0.000002", "completion": "0.000012"},
                "supported_parameters": [
                    "max_tokens",
                    "reasoning",
                    "response_format",
                    "structured_outputs",
                    "tools",
                ],
            },
        ],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    client = OpenRouterClient(FAKE_KEY, transport=fake.transport)

    result = run_eval(config, client, model_id=config.agent_model, search_mode="bm25")

    assert result.status == "completed"
    assert len(result.cases) == 5
    assert all(c.passed for c in result.cases)
    thresholds = load_thresholds(config.pack)
    summary = json.loads((config.runs_dir / result.run_id / "summary.json").read_text())
    rows = gate(report_numbers(summary["cases"]), thresholds)
    assert all(row.problem is None for row in rows)
