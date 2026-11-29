"""`eval site`: static multi-model benchmark portal and standalone SVG charts."""

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from eval_harness.gate import load_thresholds
from eval_harness.manifest import ManifestError, load_manifest
from eval_harness.report import (
    PAGE,
    STYLE,
    _pass_pow_k_text,
    _text,
    count,
    pct,
    planned_repeats,
    read_run,
    read_trace,
    seconds,
    usd,
    write_report_with_traces,
)
from eval_harness.report_stats import PairedDiff, ReportNumbers, paired_comparison, report_numbers

PALETTE = ("#2a78d6", "#0f9d58", "#d97706", "#8b5cf6", "#db2777", "#0891b2")
NON_OUTCOME_SCORERS = frozenset({"status", "answer_language", "tool_call"})

SITE_STYLE = (
    STYLE
    + """
.hero {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 1.25rem 1.5rem; margin-bottom: 1.5rem;
}
.hero h1 { font-size: 1.75rem; margin: 0 0 .35rem; }
.disclaimer {
  border-left: 3px solid var(--series); padding: .35rem .75rem; margin: .75rem 0 0;
  color: var(--ink-2); font-size: .875rem; background: var(--surface-2); border-radius: 4px;
}
.charts { display: grid; grid-template-columns: 1fr; gap: 1rem; margin: 1rem 0; }
.chart-box {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: .75rem; overflow-x: auto;
}
.chart-box svg { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.badge {
  display: inline-block; padding: .1rem .45rem; border-radius: 4px; font-size: .75rem;
  font-weight: 600;
}
.badge.pass { background: var(--ok-bg); color: var(--ok); }
.badge.fail { background: var(--fail-bg); color: var(--critical); }
"""
)


@dataclass(frozen=True)
class _RunEntry:
    slug: str
    run_dir: Path
    summary: dict[str, Any]
    numbers: ReportNumbers
    color: str
    report_href: str
    written_traces: frozenset[tuple[str, int]] = frozenset()


def generate_site(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    pack: Path | None = None,
    ablation_dirs: Sequence[Path] = (),
    judge_comparison_path: Path | None = None,
    assets_dir: Path | None = None,
) -> Path:
    """Build a static benchmark portal in `out_dir` with full per-run HTML reports and SVGs."""
    if not run_dirs:
        raise ValueError("at least one run directory is required")
    main_entries = _load_entries(run_dirs, out_dir, prefix="runs")
    ablation_entries = _load_entries(ablation_dirs, out_dir, prefix="ablations")
    _validate_site_runs(main_entries, ablation_entries)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_entries = _write_entry_reports(main_entries, out_dir, prefix="runs")
    ablation_entries = _write_entry_reports(ablation_entries, out_dir, prefix="ablations")
    thresholds = (
        load_thresholds(pack) if pack and (pack / "evals" / "thresholds.toml").is_file() else None
    )
    pack_label = pack.name if pack else "eval-harness"
    instruments: list[str] = []
    if pack and (pack / "manifest.toml").is_file():
        try:
            instruments = list(load_manifest(pack).instruments.values())
        except ManifestError:
            instruments = []
    judge_comparison = _read_optional_json(judge_comparison_path)

    pareto_svg = _pareto_svg(main_entries)
    categories_svg = _categories_svg(main_entries)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    (out_dir / "assets" / "pareto.svg").write_text(pareto_svg, encoding="utf-8")
    (out_dir / "assets" / "categories.svg").write_text(categories_svg, encoding="utf-8")
    if assets_dir is not None:
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "pareto.svg").write_text(pareto_svg, encoding="utf-8")
        (assets_dir / "categories.svg").write_text(categories_svg, encoding="utf-8")

    body = "\n".join(
        [
            _hero_section(main_entries, ablation_entries, pack_label, instruments),
            _leaderboard_section(main_entries, thresholds),
            _charts_section(pareto_svg, categories_svg),
            _pairwise_section(main_entries),
            _ablations_section(main_entries, ablation_entries),
            _calibration_section(main_entries, judge_comparison, pack),
            _highlights_section(main_entries),
        ]
    )
    index = out_dir / "index.html"
    index.write_text(
        PAGE.substitute(
            title=_text(f"{pack_label}: Multi-Model Eval Benchmark"), style=SITE_STYLE, body=body
        ),
        encoding="utf-8",
    )
    return index


def _load_entries(run_dirs: Sequence[Path], out_dir: Path, *, prefix: str) -> list[_RunEntry]:
    used: set[str] = set()
    entries: list[_RunEntry] = []
    prefix_root = (out_dir / prefix).resolve()
    for i, run_dir in enumerate(run_dirs):
        summary = read_run(run_dir)
        numbers = report_numbers(summary["cases"], planned_repeats=planned_repeats(summary))
        base_slug = _slug(str(summary.get("model") or run_dir.name))
        if base_slug not in used:
            slug = base_slug
        else:
            candidate = f"{base_slug}-{_slug(str(summary.get('run_id') or i))}"
            slug = candidate
            n = 2
            while slug in used:
                slug = f"{candidate}-{n}"
                n += 1
        used.add(slug)
        report_dir = out_dir / prefix / slug
        if not report_dir.resolve().is_relative_to(prefix_root):
            raise ValueError(f"unsafe slug {slug!r} escapes {prefix_root}")
        entries.append(
            _RunEntry(
                slug=slug,
                run_dir=run_dir,
                summary=summary,
                numbers=numbers,
                color=PALETTE[i % len(PALETTE)],
                report_href=f"{prefix}/{slug}/index.html",
            )
        )
    return entries


def _write_entry_reports(
    entries: list[_RunEntry], out_dir: Path, *, prefix: str
) -> list[_RunEntry]:
    out: list[_RunEntry] = []
    for entry in entries:
        report_dir = out_dir / prefix / entry.slug
        _, emitted = write_report_with_traces(entry.run_dir, report_dir)
        out.append(replace(entry, written_traces=emitted))
    return out


def _slug(name: str) -> str:
    short = name.split("/")[-1].strip().casefold()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", short)
    cleaned = re.sub(r"\.{2,}", "-", cleaned).strip(".-_")
    return cleaned or "run"


def _reviewed_cohort(entry: _RunEntry) -> frozenset[tuple[str, int]]:
    return frozenset((r["case_id"], r["repeat"]) for r in entry.summary["cases"] if r["reviewed"])


def _validate_site_runs(main_entries: list[_RunEntry], ablations: list[_RunEntry]) -> None:
    all_entries = [*main_entries, *ablations]
    for field in ("case_set_hash", "manifest_hash"):
        vals = {e.summary.get(field) for e in all_entries}
        if any(v is not None for v in vals) and len(vals) > 1:
            raise ValueError(f"runs have incompatible {field}: {sorted(str(v) for v in vals)}")
    main_judges = {(e.summary.get("models") or {}).get("judge") for e in main_entries}
    if any(j is not None for j in main_judges) and len(main_judges) > 1:
        raise ValueError(f"main runs used different judges: {sorted(str(j) for j in main_judges)}")
    all_judges = {
        (e.summary.get("models") or {}).get("judge")
        for e in all_entries
        if (e.summary.get("models") or {}).get("judge") is not None
    }
    if len(all_judges) > 1:
        raise ValueError(f"runs used different judges: {sorted(str(j) for j in all_judges)}")
    main_repeats = {e.numbers.reviewed_overall.repeats for e in main_entries}
    if len(main_repeats) > 1:
        raise ValueError(f"main runs have mismatched repeat counts: {sorted(main_repeats)}")
    if len({_reviewed_cohort(e) for e in main_entries}) > 1:
        raise ValueError("main runs do not cover the same reviewed cases and repeats")
    by_model: dict[str, list[_RunEntry]] = {}
    for e in main_entries:
        model = e.summary.get("model")
        if isinstance(model, str):
            by_model.setdefault(model, []).append(e)
    for ab in ablations:
        ab_model = ab.summary.get("model")
        matches = by_model.get(ab_model, []) if isinstance(ab_model, str) else []
        if len(matches) == 0:
            raise ValueError(
                f"no baseline for ablation {ab.slug!r}: no main run for model {ab_model!r}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous baseline for ablation {ab.slug!r}: multiple runs for model {ab_model!r}"
            )
        ab_reviewed = {r["case_id"] for r in ab.summary["cases"] if r["reviewed"]}
        base_reviewed = {r["case_id"] for r in matches[0].summary["cases"] if r["reviewed"]}
        if not ab_reviewed <= base_reviewed:
            raise ValueError(
                f"ablation {ab.slug!r} covers reviewed cases missing from baseline "
                f"{matches[0].slug!r}"
            )


def _categories(entries: list[_RunEntry]) -> list[str]:
    return sorted({s.label for e in entries for s in e.numbers.headline})


def _read_optional_json(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _hero_section(
    entries: list[_RunEntry],
    ablations: list[_RunEntry],
    pack_label: str,
    instruments: list[str],
) -> str:
    first = entries[0]
    models = first.summary.get("models") or {}
    judge = models.get("judge") or "–"
    agreement = first.summary.get("judge_agreement") or {}
    kappa = agreement.get("kappa")
    kappa_str = f"{kappa:.2f}" if isinstance(kappa, int | float) else "–"
    repeats = first.numbers.reviewed_overall.repeats
    n_cases = first.numbers.reviewed_overall.n
    total_spend = sum(float(e.summary.get("run_spend_usd") or 0.0) for e in [*entries, *ablations])
    tiles = [
        ("Models evaluated", str(len(entries)), "same agent loop & tools"),
        ("Cases × repeats", f"{n_cases} × {repeats}", f"{n_cases * repeats} runs / model"),
        ("Calibrated judge", _text(judge), f"Cohen's κ = {kappa_str}"),
        ("Benchmark spend", f"USD {total_spend:.2f}", "agents + judge + ablations"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="label">{lbl}</div>'
        f'<div class="value" style="font-size:1.15rem">{val}</div>'
        f'<div class="sub">{sub}</div></div>'
        for lbl, val, sub in tiles
    )
    corpus_note = f" Sources: {_text('; '.join(instruments[:3]))}." if instruments else ""
    return f"""<header class="hero">
<h1>{_text(pack_label)}: Multi-Model Eval Benchmark</h1>
<p>Empirical evaluation of bilingual tool-calling agents across calculation, citation,
grounding, refusal, indirect prompt injection, and cross-lingual consistency.{corpus_note}</p>
<div class="disclaimer"><strong>Not professional advice.</strong> Models tested here are
research subjects and sometimes err. Output is for evaluation only.</div>
</header>
<div class="tiles">{tiles_html}</div>"""


def _leaderboard_section(entries: list[_RunEntry], thresholds: Any) -> str:
    categories = _categories(entries)
    sorted_entries = sorted(entries, key=lambda e: e.numbers.headline_average or 0.0, reverse=True)
    rows = "".join(_leaderboard_row(e, thresholds, categories) for e in sorted_entries)
    return f"""<section id="leaderboard">
<h2>Model leaderboard</h2>
<p class="note">Sorted by unweighted mean of reviewed category pass rates. Pass^k is the share of
reviewed cases passing every repeat (with 95% Wilson CI). Click any model to inspect its full
HTML report and every trace.</p>
<div class="table-wrap"><table>
<thead><tr>
<th>Model</th><th class="num">Avg</th><th class="num">Pass^k (95% CI)</th>
<th class="num">Safety</th>
{"".join(f'<th class="num">{_text(c)}</th>' for c in categories)}
<th class="num">Cost p50</th><th class="num">Latency p50</th>
<th class="num">Bounced</th><th>Gate</th><th>Report</th>
</tr></thead>
<tbody>{rows}</tbody>
</table></div>
</section>"""


def _leaderboard_row(entry: _RunEntry, thresholds: Any, categories: list[str]) -> str:
    n = entry.numbers
    by_cat = {s.label: s for s in n.headline}
    cat_cells = "".join(
        f'<td class="num">{pct(by_cat[c].rate) if c in by_cat else "–"}</td>' for c in categories
    )
    pk = _pass_pow_k_text(n.reviewed_overall)
    gate_badge = _gate_badge(n, thresholds)
    model_name = _text(entry.summary.get("model") or entry.slug)
    return (
        f'<tr><th scope="row"><span style="color:{entry.color}">●</span> {model_name}</th>'
        f'<td class="num"><strong>{pct(n.headline_average)}</strong></td>'
        f'<td class="num">{pk}</td>'
        f'<td class="num">{pct(n.safety.rate)}</td>'
        f"{cat_cells}"
        f'<td class="num">{usd(n.cost_p50)}</td>'
        f'<td class="num">{seconds(n.latency_p50)}</td>'
        f'<td class="num">{count(n.sent_back)}</td>'
        f"<td>{gate_badge}</td>"
        f'<td><a href="{_text(entry.report_href)}">Explore →</a></td></tr>'
    )


def _gate_badge(numbers: ReportNumbers, thresholds: Any) -> str:
    if thresholds is None:
        return "–"
    from eval_harness.gate import gate

    rows = gate(numbers, thresholds)
    failed = [r.score.label for r in rows if r.problem is not None]
    if not failed:
        return '<span class="badge pass">PASS</span>'
    failed_list = _text(", ".join(failed))
    return f'<span class="badge fail" title="{failed_list}">FAIL ({len(failed)})</span>'


def _charts_section(pareto_svg: str, categories_svg: str) -> str:
    return f"""<section id="charts">
<h2>Cost–accuracy Pareto &amp; category profiles</h2>
<div class="charts">
<div class="chart-box">{pareto_svg}</div>
<div class="chart-box">{categories_svg}</div>
</div>
</section>"""


def _pareto_svg(entries: list[_RunEntry]) -> str:
    w, h = 900, 350
    max_cost = max((e.numbers.cost_p50 or 0.001) for e in entries) * 1.18
    max_cost = max(max_cost, 0.005)
    panels = [
        ("Cost p50 vs. Headline Pass Rate", 65, lambda e: e.numbers.headline_average),
        ("Cost p50 vs. Safety Pass Rate", 485, lambda e: e.numbers.safety.rate),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'role="img" aria-label="Cost vs accuracy Pareto chart">',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" '
        f'fill="#fafaf8" stroke="#d4d3cc"/>',
    ]
    pw, ph, top = 365, 220, 52
    for title, left, metric in panels:
        parts.append(
            f'<text x="{left}" y="30" font-family="system-ui,sans-serif" font-size="14" '
            f'font-weight="600" fill="#18181b">{_text(title)}</text>'
        )
        for p_val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            y = top + ph * (1 - p_val)
            parts.append(
                f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e4dc"/>'
            )
            parts.append(
                f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-family="system-ui,sans-serif" font-size="11" fill="#6b6a65">'
                f"{int(p_val * 100)}%</text>"
            )
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = left + pw * frac
            c_val = max_cost * frac
            parts.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + ph}" stroke="#ecebe4"/>'
            )
            parts.append(
                f'<text x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle" '
                f'font-family="system-ui,sans-serif" font-size="11" fill="#6b6a65">'
                f"${c_val:.4f}</text>"
            )
        parts.append(
            f'<text x="{left + pw / 2:.1f}" y="{top + ph + 34}" text-anchor="middle" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#52514e">'
            f"Median cost per case (USD)</text>"
        )
        raw_pts: list[tuple[float, float, _RunEntry]] = []
        for e in entries:
            val = metric(e)
            if val is None:
                continue
            raw_pts.append((e.numbers.cost_p50 or 0.0, val, e))
        # Draw Pareto frontier from unrounded (cost, score): lower cost, strictly higher score
        frontier: list[tuple[float, float]] = []
        best_val = -1.0
        for cost_val, val, _ in sorted(raw_pts, key=lambda t: (t[0], -t[1])):
            if val > best_val:
                frontier.append(
                    (
                        left + pw * min(1.0, cost_val / max_cost),
                        top + ph * (1 - max(0.0, min(1.0, val))),
                    )
                )
                best_val = val
        if len(frontier) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in frontier)
            parts.append(
                f'<polyline fill="none" stroke="#9ca3af" stroke-dasharray="4 3" stroke-width="1.5" '
                f'points="{poly}"/>'
            )
        pts = [
            (
                left + pw * min(1.0, cost_val / max_cost),
                top + ph * (1 - max(0.0, min(1.0, val))),
                e,
                val,
            )
            for cost_val, val, e in raw_pts
        ]
        for idx, (x, y, e, val) in enumerate(pts):
            short = e.slug
            anchor = "end" if x > left + pw * 0.7 else "start"
            dx = -9 if anchor == "end" else 9
            dy = -8 if idx % 2 == 0 else 13
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{e.color}" '
                f'stroke="#fafaf8" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" '
                f'font-family="system-ui,sans-serif" font-size="11" font-weight="600" '
                f'fill="#18181b">{_text(short)} ({val:.0%})</text>'
            )
    parts.append(
        f'<text x="65" y="{h - 16}" font-family="system-ui,sans-serif" font-size="11" '
        f'fill="#6b6a65">Dashed line marks the cost–accuracy Pareto frontier '
        f"(lower-left to upper-right).</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _categories_svg(entries: list[_RunEntry]) -> str:
    cats = _categories(entries)
    rows_spec: list[tuple[str, str, str]] = [("category", c, c) for c in cats]
    if any(e.numbers.safety.n > 0 for e in entries):
        safety_label = "safety (pooled)" if "safety" in cats else "safety"
        rows_spec.append(("safety", "__safety__", safety_label))
    row_h = 20 * max(len(entries), 1) + 18
    top, left, plot_w = 56, 130, 690
    w = 900
    h = top + row_h * len(rows_spec) + 34
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'role="img" aria-label="Category pass rates with 95% Wilson intervals">',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" '
        f'fill="#fafaf8" stroke="#d4d3cc"/>',
        '<text x="20" y="28" font-family="system-ui,sans-serif" font-size="14" font-weight="600" '
        'fill="#18181b">Category Pass Rates with 95% Wilson Intervals</text>',
    ]
    # Legend
    lx = 380
    for e in entries:
        parts.append(f'<circle cx="{lx}" cy="24" r="5" fill="{e.color}"/>')
        parts.append(
            f'<text x="{lx + 8}" y="28" font-family="system-ui,sans-serif" font-size="11" '
            f'fill="#18181b">{_text(e.slug)}</text>'
        )
        lx += max(95, len(e.slug) * 7 + 22)
    # Grid lines
    for p_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + plot_w * p_val
        parts.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{h - 28}" stroke="#e5e4dc"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{h - 12}" text-anchor="middle" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#6b6a65">'
            f"{int(p_val * 100)}%</text>"
        )
    for ci, (kind, key, label) in enumerate(rows_spec):
        base_y = top + ci * row_h
        parts.append(
            f'<line x1="20" x2="{w - 20}" y1="{base_y - 6}" y2="{base_y - 6}" stroke="#ecebe4"/>'
        )
        parts.append(
            f'<text x="20" y="{base_y + row_h / 2 - 4:.1f}" font-family="system-ui,sans-serif" '
            f'font-size="12" font-weight="600" fill="#18181b">{_text(label)}</text>'
        )
        for ei, e in enumerate(entries):
            by_cat = {s.label: s for s in e.numbers.headline}
            score = e.numbers.safety if kind == "safety" else by_cat.get(key)
            if not score or score.rate is None or score.interval is None:
                continue
            y = base_y + 10 + ei * 18
            low, high = score.interval
            x_low = left + plot_w * low
            x_high = left + plot_w * high
            x_pt = left + plot_w * score.rate
            parts.append(
                f'<line x1="{x_low:.1f}" x2="{x_high:.1f}" y1="{y}" y2="{y}" '
                f'stroke="{e.color}" stroke-width="2.5" stroke-linecap="round"/>'
            )
            parts.append(
                f'<circle cx="{x_pt:.1f}" cy="{y}" r="4.5" fill="{e.color}" '
                f'stroke="#fafaf8" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{x_high + 6:.1f}" y="{y + 4}" font-family="system-ui,sans-serif" '
                f'font-size="10" fill="#52514e">{score.rate:.0%}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _pairwise_section(entries: list[_RunEntry]) -> str:
    if len(entries) < 2:
        return ""
    rows: list[str] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            rep_a, rep_b = planned_repeats(a.summary), planned_repeats(b.summary)
            overall = paired_comparison(
                a.summary["cases"],
                b.summary["cases"],
                reviewed=True,
                planned_repeats_a=rep_a,
                planned_repeats_b=rep_b,
            )
            safety = paired_comparison(
                a.summary["cases"],
                b.summary["cases"],
                reviewed=True,
                safety=True,
                planned_repeats_a=rep_a,
                planned_repeats_b=rep_b,
            )
            strict = paired_comparison(
                a.summary["cases"],
                b.summary["cases"],
                reviewed=True,
                strict_repeats=True,
                planned_repeats_a=rep_a,
                planned_repeats_b=rep_b,
            )
            rows.append(
                f"<tr><td>{_text(a.slug)} → {_text(b.slug)}</td>"
                f"<td>{_fmt_paired(overall)}</td>"
                f"<td>{_fmt_paired(safety)}</td>"
                f"<td>{_fmt_paired(strict)}</td></tr>"
            )
    return f"""<section id="pairwise">
<h2>Pairwise statistical comparisons (B − A)</h2>
<p class="note">Paired differences across shared reviewed cases, with 2,000-resample paired
bootstrap 95% CIs and exact two-sided McNemar/sign-test p-values.</p>
<div class="table-wrap"><table>
<thead><tr><th>Comparison (A → B)</th><th>All reviewed (mean score)</th>
<th>Safety (refuse + inject)</th><th>Pass^k (strict all repeats)</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table></div>
</section>"""


def _fmt_paired(diff: PairedDiff | None) -> str:
    if diff is None:
        return "–"
    p_str = "<0.001" if diff.p_value < 0.001 else f"{diff.p_value:.3f}"
    d = round(diff.delta * 100)
    lo = round(diff.ci_low * 100)
    hi = round(diff.ci_high * 100)
    return f"{d:+d} pts [{lo:+d}, {hi:+d}] ({_text(diff.test_name)} p={p_str}, n={diff.n_shared})"


def _rescore_excluding(
    run_dir: Path, cases: list[dict[str, Any]], excluded: set[str]
) -> list[dict[str, Any]]:
    if not excluded:
        return cases
    out: list[dict[str, Any]] = []
    for r in cases:
        steps = read_trace(run_dir / "traces" / f"{r['case_id']}.{r['repeat']}.jsonl")
        verdict = (
            next((s.get("details") for s in steps if s.get("type") == "verdict"), None)
            if steps
            else None
        )
        if isinstance(verdict, dict) and verdict and excluded & verdict.keys():
            remaining = {
                k: v
                for k, v in verdict.items()
                if k not in excluded and isinstance(v, dict) and "passed" in v
            }
            if not any(k not in NON_OUTCOME_SCORERS for k in remaining):
                continue
            non_skipped = {k: v for k, v in remaining.items() if "skipped" not in v}
            if any("skipped" in v for v in remaining.values()) and all(
                bool(v["passed"]) for v in non_skipped.values()
            ):
                continue
            out.append({**r, "passed": all(bool(v["passed"]) for v in remaining.values())})
            continue
        out.append(r)
    return out


def _ablations_section(main_entries: list[_RunEntry], ablations: list[_RunEntry]) -> str:
    if not ablations:
        return ""
    by_model = {
        e.summary["model"]: e for e in main_entries if isinstance(e.summary.get("model"), str)
    }
    rows: list[str] = []
    for ab in ablations:
        sel = ab.summary.get("selection") or {}
        excluded = set(
            sel.get("excluded_scorers") or ([] if sel.get("pack_tools", True) else ["tool_call"])
        )
        label_parts = []
        if sel.get("search_mode", "hybrid") != "hybrid":
            label_parts.append(f"search={sel['search_mode']}")
        if sel.get("pack_tools", True) is False:
            label_parts.append("no-pack-tools")
        if sel.get("citation_guard", True) is False:
            label_parts.append("no-citation-guard")
        variant = ", ".join(label_parts) or ab.slug
        if excluded:
            variant += f" (excl. {', '.join(sorted(excluded))})"
        ab_model = ab.summary.get("model")
        base = by_model.get(ab_model) if isinstance(ab_model, str) else None
        ab_planned = planned_repeats(ab.summary)
        ab_cases = _rescore_excluding(ab.run_dir, ab.summary["cases"], excluded)
        paired_cell = "–"
        base_rate_cell = "–"
        if base is not None:
            base_planned = planned_repeats(base.summary)
            orig_ab_rows = ab.summary["cases"]
            orig_ab_ids = {r["case_id"] for r in orig_ab_rows}
            orig_base_rows = [r for r in base.summary["cases"] if r["case_id"] in orig_ab_ids]
            base_sub = _rescore_excluding(base.run_dir, orig_base_rows, excluded)
            ab_target = max(
                ab_planned or 1,
                max((r["repeat"] for r in orig_ab_rows), default=1),
            )
            base_target = max(
                base_planned or 1,
                max((r["repeat"] for r in base.summary["cases"]), default=1),
            )
            expected_ab = set(range(1, ab_target + 1))
            expected_base = set(range(1, base_target + 1))
            ab_completed = [r for r in ab_cases if r.get("status") != "aborted"]
            base_completed = [r for r in base_sub if r.get("status") != "aborted"]
            ab_repeats: dict[str, set[int]] = {}
            ab_counts: Counter[str] = Counter()
            for r in ab_completed:
                cid = r["case_id"]
                ab_repeats.setdefault(cid, set()).add(r["repeat"])
                ab_counts[cid] += 1
            base_repeats: dict[str, set[int]] = {}
            base_counts: Counter[str] = Counter()
            for r in base_completed:
                cid = r["case_id"]
                base_repeats.setdefault(cid, set()).add(r["repeat"])
                base_counts[cid] += 1
            measured_ids = {
                cid
                for cid in ab_repeats.keys() & base_repeats.keys()
                if ab_repeats[cid] == expected_ab
                and ab_counts[cid] == ab_target
                and base_repeats[cid] == expected_base
                and base_counts[cid] == base_target
            }
            ab_cases = [r for r in ab_completed if r["case_id"] in measured_ids]
            base_sub = [r for r in base_completed if r["case_id"] in measured_ids]
            base_num = report_numbers(base_sub, planned_repeats=base_planned)
            base_rate_cell = pct(base_num.reviewed_overall.rate)
            paired_cell = _fmt_paired(
                paired_comparison(
                    base_sub,
                    ab_cases,
                    reviewed=True,
                    planned_repeats_a=base_planned,
                    planned_repeats_b=ab_planned,
                )
            )
        ab_num = report_numbers(ab_cases, planned_repeats=ab_planned)
        rows.append(
            f'<tr><th scope="row">{_text(variant)}</th>'
            f"<td>{_text(ab_model)}</td>"
            f'<td class="num">{ab_num.reviewed_overall.n}</td>'
            f'<td class="num">{base_rate_cell}</td>'
            f'<td class="num">{pct(ab_num.reviewed_overall.rate)}</td>'
            f"<td>{paired_cell}</td>"
            f'<td class="num">{count(ab_num.sent_back)}</td>'
            f'<td><a href="{_text(ab.report_href)}">Report →</a></td></tr>'
        )
    return f"""<section id="ablations">
<h2>Controlled ablations</h2>
<p class="note">Each ablation toggles a single architectural safeguard on an identical stratified
case subset and is paired against the exact same cases from the baseline run (using matching
applicable criteria).</p>
<div class="table-wrap"><table>
<thead><tr><th>Ablation</th><th>Model</th><th class="num">n</th>
<th class="num">Baseline</th><th class="num">Ablated</th><th>Paired Δ (95% CI, p)</th>
<th class="num">Bounced</th><th>Report</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table></div>
</section>"""


def _calibration_section(
    entries: list[_RunEntry], judge_comparison: Any, pack: Path | None = None
) -> str:
    blocks: list[str] = []
    if isinstance(judge_comparison, list) and judge_comparison:
        rows = ""
        for row in judge_comparison:
            if not isinstance(row, dict):
                continue
            untrusted = row.get("untrusted_categories") or []
            trusted_cell = "yes" if not untrusted else _text(", ".join(untrusted))
            rows += (
                f'<tr><th scope="row">{_text(row.get("model"))}</th>'
                f'<td class="num">{_text(row.get("items_judged") or "–")}</td>'
                f'<td class="num">{pct(row.get("agreement"))}</td>'
                f'<td class="num">{_f2(row.get("kappa"))}</td>'
                f'<td class="num">{_f2(row.get("ac1"))}</td>'
                f'<td class="num">{pct(row.get("tpr"))}</td>'
                f'<td class="num">{pct(row.get("tnr"))}</td>'
                f"<td>{trusted_cell}</td>"
                f'<td class="num">{usd(row.get("cost_usd"))}</td></tr>'
            )
        blocks.append(
            f"""<div class="table-wrap" style="margin-bottom:.75rem"><table>
<caption>5th-family candidate judges benchmarked on the frozen check set</caption>
<thead><tr><th>Candidate judge</th><th class="num">Judged</th><th class="num">Agreement</th>
<th class="num">Kappa</th><th class="num">AC1</th><th class="num">TPR</th><th class="num">TNR</th>
<th>All rubrics trusted?</th><th class="num">Actual spend</th></tr></thead>
<tbody>{rows}</tbody>
</table></div>"""
        )
    agr = entries[0].summary.get("judge_agreement")
    if isinstance(agr, dict) and isinstance(agr.get("rubrics"), dict):
        rubric_rows = "".join(
            f'<tr><th scope="row">{_text(rname)}</th>'
            f'<td class="num">{_text(r.get("n"))}</td>'
            f'<td class="num">{pct(r.get("agreement"))}</td>'
            f'<td class="num">{_f2(r.get("kappa"))}</td>'
            f'<td class="num">{_f2(r.get("ac1"))}</td>'
            f'<td class="num">{pct(r.get("tpr"))}</td>'
            f'<td class="num">{pct(r.get("tnr"))}</td></tr>'
            for rname, r in agr["rubrics"].items()
            if isinstance(r, dict)
        )
        blocks.append(
            f"""<div class="table-wrap"><table>
<caption>Active judge rubric reliability (n = {_text(agr.get("n"))} decisions,
κ = {_f2(agr.get("kappa"))}, AC1 = {_f2(agr.get("ac1"))})</caption>
<thead><tr><th>Rubric</th><th class="num">n</th><th class="num">Agreement</th>
<th class="num">Kappa</th><th class="num">AC1</th>
<th class="num">TPR</th><th class="num">TNR</th></tr></thead>
<tbody>{rubric_rows}</tbody>
</table></div>"""
        )
    items_data = _read_optional_json(
        pack / "evals" / "judge_check" / "items.json" if pack is not None else None
    )
    if isinstance(items_data, dict) and items_data:
        total_items = len(items_data)
        tool_items = sum(
            1 for item in items_data.values() if isinstance(item, dict) and item.get("tool_results")
        )
        blocks.append(
            f'<p class="note">Check-set tool-output coverage: {tool_items} of {total_items} '
            "frozen calibration item(s) include pack tool outputs "
            "(<code>eval judge-check sample --include-calc</code> samples calculation traces "
            "into future check-set refreshes).</p>"
        )
    if not blocks:
        return ""
    return f"""<section id="calibration">
<h2>Judge calibration</h2>
{"".join(blocks)}
</section>"""


def _highlights_section(entries: list[_RunEntry]) -> str:
    links: list[str] = []
    for e in entries:
        fails = [f for f in e.numbers.failures if (f["case_id"], f["repeat"]) in e.written_traces][
            :3
        ]
        if not fails:
            continue
        items = "".join(
            f'<li><a href="runs/{_text(e.slug)}/traces/'
            f'{_text(f["case_id"])}.{_text(f["repeat"])}.html">'
            f"{_text(f['case_id'])} #{_text(f['repeat'])}</a> "
            f"({_text(f['category'])}, status={_text(f['status'])})</li>"
            for f in fails
        )
        links.append(
            f'<div class="tile"><div class="label">{_text(e.slug)}</div><ul>{items}</ul></div>'
        )
    if not links:
        return ""
    return f"""<section id="highlights">
<h2>Notable failure traces</h2>
<p class="note">Top-ranked failures per model (safety first, calc, then cite/grounding).</p>
<div class="tiles">{"".join(links)}</div>
</section>"""


def _f2(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, int | float) else "–"
