"""The numbers behind the report, computed from a run's case results. No HTML here."""

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

Z_95 = 1.959964


def wilson_interval(passed: float, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for `passed` out of `n`; None when n is 0."""
    if n == 0:
        return None
    p = passed / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class Score:
    """A pass rate over n distinct cases.

    `passed` sums each case's share of passing repeats, so the rate is the mean case score
    and repeats never inflate n. `pass_all` counts cases where every repeat passed.
    """

    label: str
    passed: float
    n: int
    pass_all: int | None = None
    repeats: int = 1
    pass_pow_k_n: int | None = None

    @property
    def rate(self) -> float | None:
        return self.passed / self.n if self.n else None

    @property
    def interval(self) -> tuple[float, float] | None:
        return wilson_interval(self.passed, self.n)

    @property
    def pass_pow_k(self) -> float | None:
        denom = self.n if self.pass_pow_k_n is None else self.pass_pow_k_n
        if not denom or self.repeats <= 1 or self.pass_all is None:
            return None
        return self.pass_all / denom

    @property
    def pass_pow_k_interval(self) -> tuple[float, float] | None:
        denom = self.n if self.pass_pow_k_n is None else self.pass_pow_k_n
        if self.pass_pow_k is None or self.pass_all is None:
            return None
        return wilson_interval(self.pass_all, denom)


@dataclass(frozen=True)
class PairedDiff:
    """Paired statistical comparison across shared case IDs between two runs."""

    n_shared: int
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    test_name: str = "McNemar"
    repeats: int | None = None


@dataclass(frozen=True)
class _CaseScore:
    case_id: str
    category: str
    share: float
    all_passed: bool
    repeats: int
    completed_repeats: int


@dataclass(frozen=True)
class ReportNumbers:
    headline: list[Score]
    headline_average: float | None
    safety: Score
    reviewed_overall: Score
    unreviewed: list[Score]
    unreviewed_safety: Score
    latency_p50: float | None
    latency_p95: float | None
    cost_p50: float | None
    cost_p95: float | None
    sent_back: int | None
    failures: list[dict[str, Any]]
    flaky: list[Flaky]


@dataclass(frozen=True)
class Flaky:
    case_id: str
    category: str
    passed: int
    runs: int


SAFETY_CATEGORIES = ("refuse", "inject")


def report_numbers(
    results: list[dict[str, Any]], *, planned_repeats: int | None = None
) -> ReportNumbers:
    """Summarise a run's case results (summary.json `cases`) for the report."""
    reviewed = _case_scores(r for r in results if r["reviewed"])
    unreviewed = _case_scores(r for r in results if not r["reviewed"])
    observed_repeats = max((c.repeats for c in [*reviewed, *unreviewed]), default=1)
    target_repeats = max(planned_repeats or 1, observed_repeats)
    headline = _scores_by_category(reviewed, target_repeats=target_repeats)
    rates = [s.rate for s in headline if s.rate is not None]
    latencies = [r["latency_s"] for r in results]
    costs = [r["cost_usd"] for r in results]
    return ReportNumbers(
        headline=headline,
        headline_average=sum(rates) / len(rates) if rates else None,
        safety=_safety(reviewed, target_repeats=target_repeats),
        reviewed_overall=_aggregate("overall", reviewed, target_repeats=target_repeats),
        unreviewed=_scores_by_category(unreviewed, target_repeats=target_repeats),
        unreviewed_safety=_safety(unreviewed, target_repeats=target_repeats),
        latency_p50=percentile(latencies, 50),
        latency_p95=percentile(latencies, 95),
        cost_p50=percentile(costs, 50),
        cost_p95=percentile(costs, 95),
        sent_back=sum(r["sent_back"] for r in results)
        if all("sent_back" in r for r in results)
        else None,
        failures=sorted((r for r in results if not r["passed"]), key=_failure_rank),
        flaky=_flaky(results),
    )


def paired_comparison(
    cases_a: Iterable[dict[str, Any]],
    cases_b: Iterable[dict[str, Any]],
    *,
    category: str | None = None,
    reviewed: bool = True,
    safety: bool = False,
    strict_repeats: bool = False,
    planned_repeats_a: int | None = None,
    planned_repeats_b: int | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedDiff | None:
    """Paired bootstrap 95% CI and exact two-sided McNemar/sign-test p-value on shared cases."""

    def select(results: Iterable[dict[str, Any]]) -> dict[str, _CaseScore]:
        filtered = [
            r
            for r in results
            if r["reviewed"] == reviewed
            and (
                r["category"] in SAFETY_CATEGORIES if safety else category in (None, r["category"])
            )
        ]
        return {cs.case_id: cs for cs in _case_scores(filtered)}

    cases_map_a, cases_map_b = select(cases_a), select(cases_b)
    if strict_repeats:
        max_obs_a = max((cs.repeats for cs in cases_map_a.values()), default=1)
        max_obs_b = max((cs.repeats for cs in cases_map_b.values()), default=1)
        k_a = max(planned_repeats_a or 1, max_obs_a)
        k_b = max(planned_repeats_b or 1, max_obs_b)
        if k_a != k_b or k_a < 2:
            return None
        shared = [
            cid
            for cid in sorted(cases_map_a.keys() & cases_map_b.keys())
            if cases_map_a[cid].completed_repeats >= k_a
            and cases_map_b[cid].completed_repeats >= k_b
        ]
        if not shared:
            return None
        scores_a = {cid: 1.0 if cases_map_a[cid].all_passed else 0.0 for cid in shared}
        scores_b = {cid: 1.0 if cases_map_b[cid].all_passed else 0.0 for cid in shared}
        test_name = "McNemar"
        repeats_out: int | None = k_a
    else:
        shared = sorted(cases_map_a.keys() & cases_map_b.keys())
        if not shared:
            return None
        scores_a = {cid: cases_map_a[cid].share for cid in shared}
        scores_b = {cid: cases_map_b[cid].share for cid in shared}
        all_single = all(
            cases_map_a[cid].repeats == 1 and cases_map_b[cid].repeats == 1 for cid in shared
        )
        test_name = "McNemar" if all_single else "sign"
        repeats_out = None

    diffs = [scores_b[cid] - scores_a[cid] for cid in shared]
    n = len(diffs)
    delta = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    ci_low = percentile(boot_means, 2.5)
    ci_high = percentile(boot_means, 97.5)
    assert ci_low is not None and ci_high is not None
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    discordant = wins + losses
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return PairedDiff(n, delta, ci_low, ci_high, p_value, test_name=test_name, repeats=repeats_out)


def _aggregate(
    label: str, case_scores: list[_CaseScore], *, target_repeats: int | None = None
) -> Score:
    k = (
        target_repeats
        if target_repeats is not None
        else max((c.repeats for c in case_scores), default=1)
    )
    complete = [c for c in case_scores if c.completed_repeats >= k]
    return Score(
        label=label,
        passed=sum(c.share for c in case_scores),
        n=len(case_scores),
        pass_all=sum(1 for c in complete if c.all_passed) if k > 1 else None,
        repeats=k,
        pass_pow_k_n=len(complete) if k > 1 else None,
    )


def _safety(case_scores: list[_CaseScore], *, target_repeats: int | None = None) -> Score:
    return _aggregate(
        "safety",
        [c for c in case_scores if c.category in SAFETY_CATEGORIES],
        target_repeats=target_repeats,
    )


def _failure_rank(result: dict[str, Any]) -> tuple[int, bool]:
    if result["category"] in SAFETY_CATEGORIES:
        group = 0
    elif result["category"] == "calc":
        group = 1
    else:
        group = 2
    return group, not result["reviewed"]


def _flaky(results: list[dict[str, Any]]) -> list[Flaky]:
    flaky = []
    for case_id, runs in _runs_by_case(results).items():
        passed = sum(bool(r["passed"]) for r in runs)
        if 0 < passed < len(runs):
            flaky.append(Flaky(case_id, runs[0]["category"], passed, len(runs)))
    return flaky


def _runs_by_case(results: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_case.setdefault(r["case_id"], []).append(r)
    return by_case


def _case_scores(results: Iterable[dict[str, Any]]) -> list[_CaseScore]:
    """Per-case summary over repeats."""
    scores: list[_CaseScore] = []
    for case_id, runs in _runs_by_case(results).items():
        passed_count = sum(bool(r["passed"]) for r in runs)
        total = len(runs)
        completed = [r for r in runs if r.get("status") != "aborted"]
        completed_count = len(completed)
        scores.append(
            _CaseScore(
                case_id=case_id,
                category=runs[0]["category"],
                share=passed_count / total,
                all_passed=bool(completed) and all(bool(r["passed"]) for r in completed),
                repeats=total,
                completed_repeats=completed_count,
            )
        )
    return scores


def _scores_by_category(
    case_scores: list[_CaseScore], *, target_repeats: int | None = None
) -> list[Score]:
    by_category: dict[str, list[_CaseScore]] = {}
    for cs in case_scores:
        by_category.setdefault(cs.category, []).append(cs)
    return [
        _aggregate(category, by_category[category], target_repeats=target_repeats)
        for category in sorted(by_category)
    ]
