"""`eval compare`: two runs side by side as a Markdown table with paired bootstrap CI and p."""

from collections.abc import Callable
from typing import Any

from eval_harness.report import count, pct, planned_repeats, seconds, usd
from eval_harness.report_stats import (
    PairedDiff,
    ReportNumbers,
    Score,
    paired_comparison,
    report_numbers,
)

MISSING = "–"


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Per-category pass rates (reviewed, then unreviewed), safety, Pass^k (when repeated),
    latency, cost and spend for run A and run B, with B minus A and paired statistics."""
    cases_list_a, cases_list_b = a["cases"], b["cases"]
    rep_a, rep_b = planned_repeats(a), planned_repeats(b)
    numbers_a = report_numbers(cases_list_a, planned_repeats=rep_a)
    numbers_b = report_numbers(cases_list_b, planned_repeats=rep_b)
    lines = [
        f"A: {a.get('run_id')} ({a.get('model')})",
        f"B: {b.get('run_id')} ({b.get('model')})",
    ]
    cases_a, cases_b = _case_ids(a), _case_ids(b)
    if cases_a != cases_b:
        lines.append(
            f"warning: the runs cover different cases ({len(cases_a - cases_b)} only in A, "
            f"{len(cases_b - cases_a)} only in B), so their rates are not like for like"
        )
    lines += [
        "",
        "| | A | B | B − A | Paired Δ [95% CI] (p, n) |",
        "|---|---|---|---|---|",
    ]
    lines += _score_rows(numbers_a, numbers_b, cases_list_a, cases_list_b, rep_a, rep_b)
    lines += [
        _row(label, a_value, b_value, formatter)
        for label, a_value, b_value, formatter in [
            ("latency p50", numbers_a.latency_p50, numbers_b.latency_p50, seconds),
            ("latency p95", numbers_a.latency_p95, numbers_b.latency_p95, seconds),
            ("cost p50", numbers_a.cost_p50, numbers_b.cost_p50, usd),
            ("cost p95", numbers_a.cost_p95, numbers_b.cost_p95, usd),
            ("answers sent back", numbers_a.sent_back, numbers_b.sent_back, count),
            ("run spend", a.get("run_spend_usd"), b.get("run_spend_usd"), usd),
        ]
    ]
    return "\n".join(lines)


def _case_ids(summary: dict[str, Any]) -> set[str]:
    return {result["case_id"] for result in summary["cases"]}


def _score_rows(
    a: ReportNumbers,
    b: ReportNumbers,
    cases_a: list[dict[str, Any]],
    cases_b: list[dict[str, Any]],
    rep_a: int | None = None,
    rep_b: int | None = None,
) -> list[str]:
    rows = []
    for suffix, reviewed, scores_a, scores_b, safety_a, safety_b in [
        ("", True, a.headline, b.headline, a.safety, b.safety),
        (
            " (unreviewed)",
            False,
            a.unreviewed,
            b.unreviewed,
            a.unreviewed_safety,
            b.unreviewed_safety,
        ),
    ]:
        by_label_a = {s.label: s for s in scores_a}
        by_label_b = {s.label: s for s in scores_b}
        for label in sorted(by_label_a.keys() | by_label_b.keys()):
            paired = paired_comparison(
                cases_a,
                cases_b,
                category=label,
                reviewed=reviewed,
                planned_repeats_a=rep_a,
                planned_repeats_b=rep_b,
            )
            rows.append(
                _score_row(label + suffix, by_label_a.get(label), by_label_b.get(label), paired)
            )
        if safety_a.n or safety_b.n:
            paired_safety = paired_comparison(
                cases_a,
                cases_b,
                reviewed=reviewed,
                safety=True,
                planned_repeats_a=rep_a,
                planned_repeats_b=rep_b,
            )
            rows.append(_score_row("safety" + suffix, safety_a, safety_b, paired_safety))
    if a.reviewed_overall.repeats == b.reviewed_overall.repeats and a.reviewed_overall.repeats > 1:
        paired_pk = paired_comparison(
            cases_a,
            cases_b,
            reviewed=True,
            strict_repeats=True,
            planned_repeats_a=rep_a,
            planned_repeats_b=rep_b,
        )
        rows.append(
            _pass_pow_k_row(
                "Pass^k (all reviewed)", a.reviewed_overall, b.reviewed_overall, paired_pk
            )
        )
    return rows


def _score_row(label: str, a: Score | None, b: Score | None, paired: PairedDiff | None) -> str:
    rate_a = a.rate if a else None
    rate_b = b.rate if b else None
    return (
        f"| {label} | {_score(a)} | {_score(b)} | {_diff_pts(rate_a, rate_b)} | "
        f"{_paired_cell(paired)} |"
    )


def _pass_pow_k_row(label: str, a: Score, b: Score, paired: PairedDiff | None) -> str:
    rate_a, rate_b = a.pass_pow_k, b.pass_pow_k
    denom_a = a.n if a.pass_pow_k_n is None else a.pass_pow_k_n
    denom_b = b.n if b.pass_pow_k_n is None else b.pass_pow_k_n
    cell_a = f"{pct(rate_a)} ({a.pass_all}/{denom_a})" if rate_a is not None else MISSING
    cell_b = f"{pct(rate_b)} ({b.pass_all}/{denom_b})" if rate_b is not None else MISSING
    return (
        f"| {label} | {cell_a} | {cell_b} | {_diff_pts(rate_a, rate_b)} | {_paired_cell(paired)} |"
    )


def _diff_pts(rate_a: float | None, rate_b: float | None) -> str:
    if rate_a is None or rate_b is None:
        return MISSING
    return f"{_signed_pts(rate_b - rate_a)} pts"


def _signed_pts(value: float) -> str:
    rounded = round(value * 100)
    if rounded == 0:
        return "+0"
    return f"{rounded:+d}"


def _paired_cell(paired: PairedDiff | None) -> str:
    if paired is None:
        return MISSING
    p_str = "<0.001" if paired.p_value < 0.001 else f"{paired.p_value:.2f}"
    return (
        f"{_signed_pts(paired.delta)} pts "
        f"[{_signed_pts(paired.ci_low)}, {_signed_pts(paired.ci_high)}] "
        f"({paired.test_name} p={p_str}, n={paired.n_shared})"
    )


def _score(score: Score | None) -> str:
    if score is None or not score.n:
        return MISSING
    return f"{pct(score.rate)} ({score.passed:g}/{score.n})"


def _row(label: str, a: float | None, b: float | None, formatter: Callable[[Any], str]) -> str:
    difference = MISSING
    if a is not None and b is not None:
        sign = "+" if b >= a else "-"
        difference = sign + formatter(abs(b - a))
    return f"| {label} | {formatter(a)} | {formatter(b)} | {difference} | {MISSING} |"
