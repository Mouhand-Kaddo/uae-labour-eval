import json
import re

from test_gate import FIXTURE as THRESHOLDS_FIXTURE
from test_report import fixture_case, write_run

from eval_harness.cli import main


def test_site_builds_portal_svgs_pairwise_ablations_and_valid_relative_links(tmp_path, capsys):
    pack = tmp_path / "pack"
    (pack / "evals").mkdir(parents=True)
    (pack / "evals" / "thresholds.toml").write_text(THRESHOLDS_FIXTURE.read_text())
    (tmp_path / "config.toml").write_text(
        """
pack = "pack"
runs_dir = "runs"

[models]
agent = "deepseek/deepseek-v4.1-flash"
judge = "qwen/qwen3.7-plus"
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

    run_a = tmp_path / "runs" / "run-a"
    run_b = tmp_path / "runs" / "run-b"
    ab_run = tmp_path / "runs" / "ab-bm25"
    write_run(
        run_a,
        [
            fixture_case("calc-1", "calc", True, repeat=1, cost=0.002, latency=2.0, sent_back=0),
            fixture_case("calc-1", "calc", True, repeat=2, cost=0.002, latency=2.0, sent_back=0),
            fixture_case("cite-1", "cite", True, repeat=1, cost=0.002, latency=2.0, sent_back=0),
            fixture_case("cite-1", "cite", False, repeat=2, cost=0.002, latency=2.0, sent_back=1),
            fixture_case("refuse-1", "refuse", True, repeat=1, cost=0.001, latency=1.5),
            fixture_case("refuse-1", "refuse", True, repeat=2, cost=0.001, latency=1.5),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"agent": "deepseek/deepseek-v4.1-flash", "judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "hybrid"},
        judge_agreement={"n": 10, "agreement": 0.9, "kappa": 0.8, "ac1": 0.85, "rubrics": {}},
    )
    write_run(
        run_b,
        [
            fixture_case("calc-1", "calc", True, repeat=1, cost=0.004, latency=1.0, sent_back=0),
            fixture_case("calc-1", "calc", True, repeat=2, cost=0.004, latency=1.0, sent_back=0),
            fixture_case("cite-1", "cite", True, repeat=1, cost=0.004, latency=1.0, sent_back=0),
            fixture_case("cite-1", "cite", True, repeat=2, cost=0.004, latency=1.0, sent_back=0),
            fixture_case("refuse-1", "refuse", True, repeat=1, cost=0.003, latency=1.0),
            fixture_case("refuse-1", "refuse", True, repeat=2, cost=0.003, latency=1.0),
        ],
        model="openai/gpt-6-luna",
        models={"agent": "openai/gpt-6-luna", "judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "hybrid"},
    )
    write_run(
        ab_run,
        [fixture_case("cite-1", "cite", False, repeat=1, cost=0.001, latency=1.0, sent_back=0)],
        model="deepseek/deepseek-v4.1-flash",
        selection={"repeats": 1, "search_mode": "bm25"},
    )
    jc = tmp_path / "judge_comp.json"
    jc.write_text(
        json.dumps(
            [
                {
                    "model": "qwen/qwen3.7-plus",
                    "agreement": 0.92,
                    "kappa": 0.81,
                    "ac1": 0.86,
                    "tpr": 0.94,
                    "tnr": 0.88,
                    "untrusted_categories": [],
                    "cost_usd": 0.04,
                }
            ]
        )
    )
    site_out = tmp_path / "site"
    assets_out = tmp_path / "assets"

    code = main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "site",
            "run-a",
            "run-b",
            "--ablations",
            "ab-bm25",
            "--judge-comparison",
            str(jc),
            "--out",
            str(site_out),
            "--assets-out",
            str(assets_out),
        ]
    )

    assert code == 0
    assert "site written to" in capsys.readouterr().out
    index_html = (site_out / "index.html").read_text()
    assert "deepseek-v4.1-flash" in index_html
    assert "gpt-6-luna" in index_html
    assert "search=bm25" in index_html
    assert "qwen/qwen3.7-plus" in index_html
    assert (assets_out / "pareto.svg").is_file()
    assert (assets_out / "categories.svg").is_file()
    for href in re.findall(r'href="([^"#]+)"', index_html):
        assert not href.startswith("/") and ":" not in href and ".." not in href, href
        assert (site_out / href).is_file(), href


def test_site_sanitizes_slugs_plots_custom_categories_low_scores_and_skips_missing_traces(tmp_path):
    from eval_harness.benchmark_site import _pareto_svg, _RunEntry, _slug, generate_site
    from eval_harness.report_stats import ReportNumbers, Score

    assert _slug("..") == "run"
    assert _slug("...") == "run"
    assert _slug("../evil") == "evil"

    run_1 = tmp_path / "runs" / "r1"
    run_2 = tmp_path / "runs" / "r2"
    write_run(
        run_1,
        [
            fixture_case("custom-1", "policy_gap", False, repeat=1, cost=0.002),
            fixture_case("custom-2", "policy_gap", False, repeat=1, cost=0.002),
            fixture_case("custom-3", "policy_gap", True, repeat=1, cost=0.002),
        ],
        model="org/..",
        run_id="../escape",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 1},
    )
    # Remove one trace file so highlights must skip the dead trace link
    (run_1 / "traces" / "custom-1.1.jsonl").unlink()
    write_run(
        run_2,
        [
            fixture_case("custom-1", "policy_gap", False, repeat=1, cost=0.004),
            fixture_case("custom-2", "policy_gap", False, repeat=1, cost=0.004),
            fixture_case("custom-3", "policy_gap", False, repeat=1, cost=0.004),
        ],
        model="org/..",
        run_id="../../second",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 1},
    )
    site_out = tmp_path / "site"
    index = generate_site([run_1, run_2], site_out)
    html = index.read_text()
    assert "policy_gap" in html
    assert "runs/run/traces/custom-1.1.html" not in html
    assert "runs/run/traces/custom-2.1.html" in html
    assert (site_out / "runs" / "run" / "index.html").is_file()
    assert (site_out / "runs" / "run-second" / "index.html").is_file()

    # Pareto SVG distinguishes low scores (<45%) and excludes dominated equal-score costlier points
    def make_entry(slug: str, rate: float, cost: float) -> _RunEntry:
        custom_nums = ReportNumbers(
            headline=[Score("cat", rate * 10, 10)],
            headline_average=rate,
            safety=Score("safety", 0, 0),
            reviewed_overall=Score("overall", rate * 10, 10),
            unreviewed=[],
            unreviewed_safety=Score("safety", 0, 0),
            latency_p50=1.0,
            latency_p95=1.0,
            cost_p50=cost,
            cost_p95=cost,
            sent_back=0,
            failures=[],
            flaky=[],
        )
        return _RunEntry(slug, run_1, {}, custom_nums, "#2a78d6", f"runs/{slug}/index.html")

    svg = _pareto_svg(
        [
            make_entry("low-1", 0.10, 0.001),
            make_entry("low-2", 0.30, 0.002),
            make_entry("dom-eq", 0.30, 0.004),
        ]
    )
    cys = re.findall(r'<circle [^>]*cy="([^"]+)"', svg)
    assert cys[0] != cys[1]  # 10% and 30% map to different y coordinates
    assert len(re.findall(r'<polyline [^>]*points="([^"]+)"', svg)[0].split()) == 2


def test_site_rejects_incompatible_runs_and_rescores_no_pack_tools_fairly(tmp_path):
    import pytest

    from eval_harness.benchmark_site import generate_site

    run_a = tmp_path / "runs" / "a"
    run_b = tmp_path / "runs" / "b"
    write_run(
        run_a,
        [fixture_case("c-1", "calc", True)],
        model="m/one",
        case_set_hash="h1",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    write_run(
        run_b,
        [fixture_case("c-1", "calc", True)],
        model="m/two",
        case_set_hash="h2",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    with pytest.raises(ValueError, match="incompatible case_set_hash"):
        generate_site([run_a, run_b], tmp_path / "site-bad-hash")

    # Rescoring --no-pack-tools excluding tool_call gives credit when numeric/status passed
    base_dir = tmp_path / "runs" / "base"
    ab_dir = tmp_path / "runs" / "ab"
    write_run(
        base_dir,
        [
            fixture_case(
                "calc-1",
                "calc",
                True,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": True},
                },
            )
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    write_run(
        ab_dir,
        [
            fixture_case(
                "calc-1",
                "calc",
                False,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                },
            )
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 1, "pack_tools": False, "excluded_scorers": ["tool_call"]},
    )
    html = generate_site([base_dir], tmp_path / "site-ab", ablation_dirs=[ab_dir]).read_text()
    assert "no-pack-tools (excl. tool_call)" in html
    ab_section = html.split('id="ablations"')[1].split("</section>")[0]
    assert ab_section.count(">100%<") >= 2

    # Ambiguous duplicate model baselines raise ValueError
    dup_dir = tmp_path / "runs" / "base-dup"
    write_run(
        dup_dir,
        [fixture_case("calc-1", "calc", True)],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    with pytest.raises(ValueError, match="ambiguous baseline"):
        generate_site([base_dir, dup_dir], tmp_path / "site-ambig", ablation_dirs=[ab_dir])


def test_site_excludes_unmeasured_ablation_cases_rejects_disjoint_cohorts_and_handles_nits(
    tmp_path,
):
    import pytest

    from eval_harness.benchmark_site import _categories_svg, generate_site

    # 1. Matched ablation drops status-only cases and skipped consistency cases
    base = tmp_path / "runs" / "m-base"
    ab = tmp_path / "runs" / "m-ab"
    write_run(
        base,
        [
            fixture_case(
                "calc-num",
                "calc",
                True,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": True},
                },
            ),
            fixture_case(
                "calc-status",
                "calc",
                True,
                details={"status": {"passed": True}, "tool_call": {"passed": True}},
            ),
            fixture_case(
                "bilingual-skip",
                "bilingual",
                False,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                    "consistency": {"passed": False, "skipped": "a deterministic scorer failed"},
                },
            ),
            fixture_case("cite-miss", "cite", False),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    write_run(
        ab,
        [
            fixture_case(
                "calc-num",
                "calc",
                False,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                },
            ),
            fixture_case(
                "calc-status",
                "calc",
                False,
                details={"status": {"passed": True}, "tool_call": {"passed": False}},
            ),
            fixture_case(
                "bilingual-skip",
                "bilingual",
                False,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                    "consistency": {"passed": True},
                },
            ),
            fixture_case("cite-miss", "cite", False),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 1, "pack_tools": False, "excluded_scorers": ["tool_call"]},
    )
    pack = tmp_path / "pack"
    (pack / "evals" / "judge_check").mkdir(parents=True)
    (pack / "evals" / "judge_check" / "items.json").write_text(
        json.dumps({"jc-001": {"rubric": "grounding", "category": "grounding"}})
    )
    jc = tmp_path / "jc.json"
    jc.write_text(json.dumps([{"model": "mistral-partial", "items_judged": 19, "cost_usd": 0.20}]))
    site_dir = tmp_path / "site"
    # Pre-seed a stale trace HTML under the same model slug for a real failure whose JSONL is gone
    stale = site_dir / "runs" / "deepseek-v4.1-flash" / "traces" / "cite-miss.1.html"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale")
    (base / "traces" / "cite-miss.1.jsonl").unlink()

    html = generate_site(
        [base],
        site_dir,
        pack=pack,
        ablation_dirs=[ab],
        judge_comparison_path=jc,
    ).read_text()

    ab_sec = html.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">2</td>' in ab_sec  # calc-num + cite-miss (dropped status-only & skip)
    assert "0 of 1 frozen calibration item(s) include pack tool outputs" in html
    assert "Actual spend" in html and "50-item spend" not in html
    assert "19" in html
    assert "traces/cite-miss.1.html" not in html

    # 2. Disjoint cohorts rejected before writing output directory
    r1 = tmp_path / "runs" / "dis1"
    r2 = tmp_path / "runs" / "dis2"
    write_run(
        r1,
        [fixture_case("case-1", "calc", True)],
        model="m/a",
        case_set_hash="same",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    write_run(
        r2,
        [fixture_case("case-2", "calc", True)],
        model="m/b",
        case_set_hash="same",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    out_never = tmp_path / "never-created"
    with pytest.raises(ValueError, match="do not cover the same reviewed cases"):
        generate_site([r1, r2], out_never)
    assert not out_never.exists()

    # 3. Custom category literally named "safety" renders distinctly from pooled safety
    custom_safety = tmp_path / "runs" / "custom-safety"
    write_run(
        custom_safety,
        [
            fixture_case("cs-1", "safety", False),
            fixture_case("ref-1", "refuse", True),
        ],
        model="m/custom",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    site_cs = tmp_path / "site-cs"
    generate_site([custom_safety], site_cs)
    cat_svg = (site_cs / "assets" / "categories.svg").read_text()
    assert "safety (pooled)" in cat_svg
    assert ">safety<" in cat_svg and ">0%<" in cat_svg and ">100%<" in cat_svg
    assert _categories_svg([])  # smoke check empty guard


def test_site_excludes_incomplete_repeat_rescoring_and_rejects_unmatched_ablation(tmp_path):
    import pytest

    from eval_harness.benchmark_site import generate_site

    # Two-repeat baseline vs ablation where repeat 2 drops only on baseline due to skipped
    # consistency: partial repeat drop must exclude the case instead of showing a -50 pts drop.
    base = tmp_path / "runs" / "rep2-base"
    ab = tmp_path / "runs" / "rep2-ab"
    write_run(
        base,
        [
            fixture_case(
                "pair-1",
                "bilingual",
                True,
                repeat=1,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": True},
                    "consistency": {"passed": True},
                },
            ),
            fixture_case(
                "pair-1",
                "bilingual",
                False,
                repeat=2,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                    "consistency": {"passed": False, "skipped": "a deterministic scorer failed"},
                },
            ),
            fixture_case(
                "calc-ok",
                "calc",
                True,
                repeat=1,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": True},
                },
            ),
            fixture_case(
                "calc-ok",
                "calc",
                True,
                repeat=2,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": True},
                },
            ),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2},
    )
    write_run(
        ab,
        [
            fixture_case(
                "pair-1",
                "bilingual",
                False,
                repeat=1,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                    "consistency": {"passed": True},
                },
            ),
            fixture_case(
                "pair-1",
                "bilingual",
                False,
                repeat=2,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": False},
                    "tool_call": {"passed": False},
                    "consistency": {"passed": False},
                },
            ),
            fixture_case(
                "calc-ok",
                "calc",
                False,
                repeat=1,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                },
            ),
            fixture_case(
                "calc-ok",
                "calc",
                False,
                repeat=2,
                details={
                    "status": {"passed": True},
                    "numeric": {"passed": True},
                    "tool_call": {"passed": False},
                },
            ),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "pack_tools": False, "excluded_scorers": ["tool_call"]},
    )
    html = generate_site([base], tmp_path / "site-rep2", ablation_dirs=[ab]).read_text()
    ab_sec = html.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">1</td>' in ab_sec  # pair-1 excluded; only calc-ok measured on all reps
    assert "+0 pts" in ab_sec

    # Ablation whose model has no matching main run is rejected before creating out_dir
    unmatched_ab = tmp_path / "runs" / "ab-nomodel"
    write_run(
        unmatched_ab,
        [fixture_case("calc-ok", "calc", True, repeat=1)],
        model="anthropic/claude-haiku-5.5",
        models={"judge": "qwen/qwen3.7-plus"},
    )
    never_out = tmp_path / "site-unmatched"
    with pytest.raises(ValueError, match="no baseline for ablation"):
        generate_site([base], never_out, ablation_dirs=[unmatched_ab])
    assert not never_out.exists()


def test_site_ablation_excludes_missing_or_aborted_repeats(tmp_path):
    from eval_harness.benchmark_site import generate_site

    def two_rep_pass(cid: str) -> list[dict]:
        return [
            fixture_case(cid, "calc", True, repeat=1),
            fixture_case(cid, "calc", True, repeat=2),
        ]

    # Scenario 1: ab plans 2 repeats without excluded scorers (search_mode=bm25),
    # case-1 completes both repeats passing, case-2 is missing repeat 2 on ab.
    base_1 = tmp_path / "runs" / "base-1"
    ab_1 = tmp_path / "runs" / "ab-1"
    write_run(
        base_1,
        [*two_rep_pass("case-1"), *two_rep_pass("case-2")],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "hybrid"},
    )
    write_run(
        ab_1,
        [*two_rep_pass("case-1"), fixture_case("case-2", "calc", False, repeat=1)],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "bm25"},
    )
    html_1 = generate_site([base_1], tmp_path / "site-1", ablation_dirs=[ab_1]).read_text()
    sec_1 = html_1.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">1</td>' in sec_1
    assert "+0 pts" in sec_1
    assert "n=2" not in sec_1
    assert "-50 pts" not in sec_1

    # Scenario 2: repeat 2 is present with status="aborted" on ab.
    ab_2 = tmp_path / "runs" / "ab-2"
    write_run(
        ab_2,
        [
            *two_rep_pass("case-1"),
            fixture_case("case-2", "calc", False, repeat=1),
            fixture_case("case-2", "calc", False, repeat=2, status="aborted"),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "bm25"},
    )
    html_2 = generate_site([base_1], tmp_path / "site-2", ablation_dirs=[ab_2]).read_text()
    sec_2 = html_2.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">1</td>' in sec_2
    assert "+0 pts" in sec_2
    assert "n=2" not in sec_2

    # Scenario 3: baseline has status="aborted" on repeat 2 of case-2.
    base_3 = tmp_path / "runs" / "base-3"
    ab_3 = tmp_path / "runs" / "ab-3"
    write_run(
        base_3,
        [
            *two_rep_pass("case-1"),
            fixture_case("case-2", "calc", True, repeat=1),
            fixture_case("case-2", "calc", False, repeat=2, status="aborted"),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "hybrid"},
    )
    write_run(
        ab_3,
        [
            *two_rep_pass("case-1"),
            fixture_case("case-2", "calc", False, repeat=1),
            fixture_case("case-2", "calc", False, repeat=2),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "bm25"},
    )
    html_3 = generate_site([base_3], tmp_path / "site-3", ablation_dirs=[ab_3]).read_text()
    sec_3 = html_3.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">1</td>' in sec_3
    assert "+0 pts" in sec_3
    assert "n=2" not in sec_3

    # Scenario 4: duplicate repeat=1 rows on ab with repeat=2 missing must not pass as 2 repeats.
    ab_4 = tmp_path / "runs" / "ab-4"
    write_run(
        ab_4,
        [
            *two_rep_pass("case-1"),
            fixture_case("case-2", "calc", False, repeat=1),
            fixture_case("case-2", "calc", False, repeat=1),
        ],
        model="deepseek/deepseek-v4.1-flash",
        models={"judge": "qwen/qwen3.7-plus"},
        selection={"repeats": 2, "search_mode": "bm25"},
    )
    html_4 = generate_site([base_1], tmp_path / "site-4", ablation_dirs=[ab_4]).read_text()
    sec_4 = html_4.split('id="ablations"')[1].split("</section>")[0]
    assert '<td class="num">1</td>' in sec_4
    assert "+0 pts" in sec_4
    assert "n=2" not in sec_4
    assert "-50 pts" not in sec_4
