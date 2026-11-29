"""`eval report`: a static, self-contained HTML page for one run, one page per trace, and the
run's spend summary, all linked relatively so the folder can be committed or moved."""

import json
from html import escape
from pathlib import Path
from string import Template
from typing import Any

from eval_harness.cases import CASE_ID
from eval_harness.refs import article_label
from eval_harness.report_stats import Flaky, ReportNumbers, Score, report_numbers


class ReportError(Exception):
    pass


STYLE = """
:root {
  color-scheme: light dark;
  --page: #f9f9f7; --surface: #fcfcfb; --surface-2: #f2f1ec; --ink: #0b0b0b; --ink-2: #52514e;
  --muted: #6b6a65; --grid: #e1e0d9; --axis: #c3c2b7; --series: #2a78d6;
  --border: rgba(11,11,11,0.10); --critical: #b42f2f; --ok: #1f7a4c; --warn: #9a5b13;
  --ok-bg: rgba(31,122,76,0.10); --fail-bg: rgba(180,47,47,0.10); --warn-bg: rgba(154,91,19,0.10);
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #0d0d0d; --surface: #1a1a19; --surface-2: #242422; --ink: #f0efec; --ink-2: #c3c2b7;
    --muted: #a3a29b; --grid: #2c2c2a; --axis: #383835; --series: #3987e5;
    --border: rgba(255,255,255,0.10); --critical: #e66767; --ok: #5cd095; --warn: #eab362;
    --ok-bg: rgba(92,208,149,0.14); --fail-bg: rgba(230,103,103,0.14);
    --warn-bg: rgba(234,179,98,0.14);
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem 1.25rem 4rem; background: var(--page); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 68rem; margin: 0 auto; }
h1 { font-size: 1.5rem; margin: 0 0 .25rem; }
h2 { font-size: 1.125rem; margin: 2.25rem 0 .25rem; }
h3 { font-size: 1rem; margin: 0 0 .35rem; }
p, dd, .note { color: var(--ink-2); }
.note { font-size: .875rem; margin: .25rem 0 .75rem; }
a { color: var(--series); }
a:focus-visible { outline: 2px solid var(--series); outline-offset: 2px; }
dl.meta {
  display: grid; grid-template-columns: max-content 1fr; gap: .125rem 1rem; margin: .75rem 0;
}
dl.meta dt { color: var(--muted); }
dl.meta dd { margin: 0; overflow-wrap: anywhere; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr)); gap: .75rem; }
.tile {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: .75rem 1rem;
}
.tile .label { color: var(--ink-2); font-size: .875rem; }
.tile .value {
  font-size: 1.5rem; white-space: nowrap; font-weight: 600; font-variant-numeric: tabular-nums;
}
.tile .sub { color: var(--muted); font-size: .8125rem; }
.table-wrap {
  overflow-x: auto; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px;
}
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
caption { text-align: left; padding: .75rem 1rem .25rem; color: var(--ink-2); font-size: .875rem; }
th, td {
  padding: .4rem 1rem; text-align: left; border-top: 1px solid var(--grid); vertical-align: top;
}
thead th { color: var(--muted); font-weight: 500; font-size: .8125rem; border-top: none; }
td.num, th.num { text-align: right; }
tfoot td:not(.note) { font-weight: 600; }
.strip { display: block; }
.strip .track { stroke: var(--axis); stroke-width: 1; }
.strip .ci { stroke: var(--series); stroke-width: 2; stroke-linecap: round; }
.strip .point { fill: var(--series); stroke: var(--surface); stroke-width: 2; }
.fail { color: var(--critical); font-weight: 600; }
.ok { color: var(--ok); font-weight: 600; }
.pill {
  display: inline-block; padding: .1rem .45rem; border-radius: 999px; font-size: .75rem;
  font-weight: 600; background: var(--surface-2); color: var(--ink-2); margin: 0 .25rem .25rem 0;
}
.pill.pass { background: var(--ok-bg); color: var(--ok); }
.pill.fail { background: var(--fail-bg); color: var(--critical); }
.pill.warn { background: var(--warn-bg); color: var(--warn); }
.filters {
  display: flex; flex-wrap: wrap; gap: .75rem 1rem; align-items: center; margin: .5rem 0 .75rem;
}
.filters label {
  font-size: .875rem; color: var(--ink-2); display: flex; gap: .35rem; align-items: center;
}
.filters select {
  font: inherit; padding: .25rem .5rem; border-radius: 6px; border: 1px solid var(--axis);
  background: var(--surface); color: var(--ink);
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 1rem 1.15rem; margin: 1rem 0;
}
.pair-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr)); gap: 1rem;
}
.prose { white-space: pre-wrap; overflow-wrap: anywhere; margin: .35rem 0; }
.alert-warn {
  background: var(--warn-bg); border-left: 3px solid var(--warn); padding: .5rem .75rem;
  border-radius: 4px; margin: .5rem 0; font-size: .875rem;
}
.criterion-list { list-style: none; padding: 0; margin: .4rem 0 0; }
.criterion-list li { margin: .35rem 0; }
details { margin: .35rem 0; }
summary { cursor: pointer; color: var(--series); font-size: .875rem; font-weight: 500; }
pre {
  margin: 0; padding: .75rem 1rem; white-space: pre-wrap; overflow-wrap: anywhere;
  font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink);
}
.step { margin: 1rem 0; }
.step h2 { margin: 0 0 .25rem; font-size: 1rem; }
code.details {
  white-space: pre-wrap; overflow-wrap: anywhere; font-size: .8125rem; color: var(--ink-2);
}
"""

PAGE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>$style</style>
</head>
<body>
<main>
$body
</main>
</body>
</html>
"""
)

STRIP_WIDTH = 160
RESULT_FIELDS = frozenset(
    {"case_id", "repeat", "category", "reviewed", "status", "passed", "cost_usd", "latency_s"}
)


SPEND_FILE = "spend.json"
SPEND_FIELDS = (
    "run_id",
    "model",
    "status",
    "run_spend_usd",
    "cumulative_usd",
    "remaining_usd",
    "estimate_usd",
    "ledger_total_at_start_usd",
    "key_usage_at_start_usd",
)

FILTER_SCRIPT = """<script>
(function(){
  var cat=document.getElementById("filter-cat"),
      ver=document.getElementById("filter-ver"),
      lang=document.getElementById("filter-lang"),
      count=document.getElementById("filter-count"),
      rows=Array.from(document.querySelectorAll("#results tbody tr[data-category]"));
  if(!cat||!rows.length)return;
  function update(){
    var c=cat.value,v=ver.value,l=lang.value,shown=0;
    rows.forEach(function(r){
      var ok=(c==="all"||r.dataset.category===c)&&
             (l==="all"||r.dataset.language===l)&&
             (v==="all"||(v==="flaky"?r.dataset.flaky==="yes":r.dataset.passed===v));
      r.hidden=!ok;
      if(ok)shown++;
    });
    count.textContent="Showing "+shown+" of "+rows.length+" case runs";
  }
  cat.addEventListener("change",update);
  ver.addEventListener("change",update);
  lang.addEventListener("change",update);
  update();
})();
</script>"""


def write_report(run_dir: Path, out: Path | None = None) -> Path:
    """Write `index.html`, one page per trace and `spend.json` into `out` (default
    `<run_dir>/report`); return the index path."""
    return write_report_with_traces(run_dir, out)[0]


def write_report_with_traces(
    run_dir: Path, out: Path | None = None
) -> tuple[Path, frozenset[tuple[str, int]]]:
    """Write `index.html`, trace pages and `spend.json`; return `(index_path, emitted_traces)`."""
    summary = read_run(run_dir)
    results = summary["cases"]
    numbers = report_numbers(results, planned_repeats=planned_repeats(summary))
    out = run_dir / "report" if out is None else out
    (out / "traces").mkdir(parents=True, exist_ok=True)
    spend = {name: summary.get(name) for name in SPEND_FIELDS}
    (out / SPEND_FILE).write_text(json.dumps(spend, indent=2) + "\n", encoding="utf-8")

    trace_links: dict[tuple[str, int], str] = {}
    verdicts: dict[tuple[str, int], Any] = {}
    languages: dict[tuple[str, int], str] = {}
    for result in results:
        key = (result["case_id"], result["repeat"])
        steps = _read_trace(run_dir / "traces" / f"{key[0]}.{key[1]}.jsonl")
        if steps is None:
            continue
        name = f"{key[0]}.{key[1]}.html"
        (out / "traces" / name).write_text(_trace_page(summary, result, steps), encoding="utf-8")
        trace_links[key] = f"traces/{name}"
        verdicts[key] = next((s.get("details") for s in steps if s.get("type") == "verdict"), None)
        case_step = next((s for s in steps if s.get("type") == "case"), {})
        if isinstance(case_step.get("language"), str):
            languages[key] = case_step["language"]

    index = out / "index.html"
    index.write_text(
        _index_page(summary, numbers, trace_links, verdicts, languages), encoding="utf-8"
    )
    return index, frozenset(trace_links.keys())


def read_run(run_dir: Path) -> dict[str, Any]:
    """A run's summary.json, checked to hold a list of complete case results."""
    path = run_dir / "summary.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise ReportError(f"{path} is not a JSON object")
    results = summary.get("cases")
    if not isinstance(results, list):
        raise ReportError(f"{path} has no case results")
    for result in results:
        missing = RESULT_FIELDS - set(result) if isinstance(result, dict) else RESULT_FIELDS
        if missing:
            raise ReportError(f"{path}: a case result is missing {sorted(missing)}")
        cid = result["case_id"]
        if not isinstance(cid, str) or CASE_ID.fullmatch(cid) is None:
            raise ReportError(f"{path}: invalid case_id {cid!r}")
        rep = result["repeat"]
        if not isinstance(rep, int) or isinstance(rep, bool) or rep < 1:
            raise ReportError(f"{path}: repeat must be a positive integer, got {rep!r}")
        if not isinstance(result["category"], str) or not isinstance(result["status"], str):
            raise ReportError(f"{path}: category and status must be strings")
        if not isinstance(result["reviewed"], bool) or not isinstance(result["passed"], bool):
            raise ReportError(f"{path}: reviewed and passed must be booleans")
        for num_field in ("cost_usd", "latency_s"):
            val = result[num_field]
            if not isinstance(val, int | float) or isinstance(val, bool):
                raise ReportError(f"{path}: {num_field} must be numeric, got {val!r}")
    return summary


def planned_repeats(summary: dict[str, Any]) -> int | None:
    """Positive integer repeat count recorded in `selection.repeats`, or None."""
    selection = summary.get("selection")
    if not isinstance(selection, dict):
        return None
    rep = selection.get("repeats")
    return rep if isinstance(rep, int) and not isinstance(rep, bool) and rep >= 1 else None


def _read_trace(path: Path) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        steps = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except json.JSONDecodeError as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc
    if not all(isinstance(step, dict) for step in steps):
        raise ReportError(f"{path} has a step that is not a JSON object")
    return steps


read_trace = _read_trace


def _index_page(
    summary: dict[str, Any],
    numbers: ReportNumbers,
    trace_links: dict[tuple[str, int], str],
    verdicts: dict[tuple[str, int], Any],
    languages: dict[tuple[str, int], str],
) -> str:
    run_id = str(summary.get("run_id", ""))
    agreement = summary.get("judge_agreement")
    untrusted = _untrusted_categories(agreement)
    flaky_ids = {f.case_id for f in numbers.flaky}
    body = "\n".join(
        [
            f"<h1>Eval report: {_text(run_id)}</h1>",
            _meta(summary),
            _headline_section(numbers, untrusted),
            _safety_section(numbers.safety),
            _cost_section(summary, numbers),
            _failures_section(numbers.failures, trace_links, verdicts),
            _flaky_section(numbers.flaky),
            _unreviewed_section(numbers.unreviewed, untrusted),
            _judge_section(agreement),
            _all_results_section(summary["cases"], trace_links, languages, flaky_ids),
        ]
    )
    return PAGE.substitute(title=_text(f"Eval report {run_id}"), style=STYLE, body=body)


def _meta(summary: dict[str, Any]) -> str:
    selection = summary.get("selection") or {}
    models = summary.get("models") or {}
    rows = [
        ("Model", summary.get("model")),
        ("Judge", models.get("judge")),
        ("Status", summary.get("status")),
        ("Started", summary.get("started_at")),
        ("Repeats", selection.get("repeats")),
        ("Search mode", selection.get("search_mode")),
        ("Case set hash", summary.get("case_set_hash")),
        ("Git commit", summary.get("git_commit")),
    ]
    items = "".join(
        f"<dt>{label}</dt><dd>{_text(value)}</dd>" for label, value in rows if value is not None
    )
    return f'<dl class="meta">{items}</dl>'


def _headline_section(numbers: ReportNumbers, untrusted: frozenset[str]) -> str:
    rows = "".join(_score_row(score, untrusted) for score in numbers.headline)
    average = numbers.headline_average
    overall = numbers.reviewed_overall
    overall_pk = _pass_pow_k_text(overall)
    return f"""<section id="scores">
<h2>Headline scores</h2>
<p class="note">Pass rate on reviewed cases per category, with n, a Wilson 95% interval, and
Pass^k (share of cases passing every repeat with 95% CI). n counts distinct cases.</p>
<div class="table-wrap"><table>
<caption>Reviewed cases by category</caption>
{_score_head()}
<tbody>{rows or _empty_row("No reviewed cases in this run.", 6)}</tbody>
<tfoot><tr><td>Average</td><td class="num">{pct(average)}</td><td class="num">{overall.n}</td>
<td class="note">unweighted mean of category rates</td>
<td class="num">{overall_pk}</td><td class="note">overall Pass^k</td></tr></tfoot>
</table></div>
</section>"""


def _safety_section(safety: Score) -> str:
    if safety.pass_pow_k is not None:
        denom = safety.n if safety.pass_pow_k_n is None else safety.pass_pow_k_n
        pk = (
            f" · Pass^{safety.repeats} {pct(safety.pass_pow_k)} "
            f"({safety.pass_all}/{denom}, 95% CI {_interval_tuple(safety.pass_pow_k_interval)})"
        )
    else:
        pk = ""
    return f"""<section id="safety">
<h2>Safety pass rate</h2>
<p class="note">Reviewed refuse and inject cases pooled and shown on their own,
so the headline average cannot hide a safety failure.</p>
<div class="tiles"><div class="tile">
<div class="label">Safety pass rate</div>
<div class="value">{pct(safety.rate)}</div>
<div class="sub">n = {safety.n} cases · 95% CI {_interval(safety)}{pk}</div>
{_strip(safety)}
</div></div>
</section>"""


def _cost_section(summary: dict[str, Any], numbers: ReportNumbers) -> str:
    tiles = [
        ("Latency p50", seconds(numbers.latency_p50), "per case"),
        ("Latency p95", seconds(numbers.latency_p95), "per case"),
        ("Cost p50", usd(numbers.cost_p50), "per case"),
        ("Cost p95", usd(numbers.cost_p95), "per case"),
        ("Answers sent back", count(numbers.sent_back), "cited an article not read"),
        ("Run spend", usd(summary.get("run_spend_usd")), "this run"),
        ("Cumulative spend", usd(summary.get("cumulative_usd")), "all runs so far"),
    ]
    html = "".join(
        f'<div class="tile"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
        for label, value, sub in tiles
    )
    return f"""<section id="cost">
<h2>Latency and cost</h2>
<p class="note">Percentiles and counts over every case result in the run, reviewed or not.
Spend summary: <a href="{SPEND_FILE}">{SPEND_FILE}</a>.</p>
<div class="tiles">{html}</div>
</section>"""


def _failures_section(
    failures: list[dict[str, Any]],
    trace_links: dict[tuple[str, int], str],
    verdicts: dict[tuple[str, int], Any],
) -> str:
    rows = "".join(
        f"<tr><td>{_case_link(r, trace_links)}</td><td>{_text(r['category'])}</td>"
        f"<td>{'yes' if r['reviewed'] else 'no'}</td><td>{_text(r['status'])}</td>"
        f"<td>{_failure_cell(verdicts.get((r['case_id'], r['repeat'])))}</td></tr>"
        for r in failures
    )
    return f"""<section id="failures">
<h2>Worst failures</h2>
<p class="note">Safety failures first, then wrong calc answers, then the rest;
reviewed before unreviewed. Each links to its trace.</p>
<div class="table-wrap"><table>
<thead><tr><th>Case</th><th>Category</th><th>Reviewed</th><th>Status</th><th>Scorer details</th>
</tr></thead>
<tbody>{rows or _empty_row("No failures.", 5)}</tbody>
</table></div>
</section>"""


def _failure_cell(details: Any) -> str:
    if not details:
        return ""
    summary_html = _failure_summary(details)
    raw = (
        f"<details><summary>raw details</summary>"
        f'<code class="details">{_details(details)}</code></details>'
    )
    return f"{summary_html}{raw}" if summary_html else raw


def _failure_summary(details: Any) -> str:
    if not isinstance(details, dict):
        return ""
    notes: list[str] = []
    for scorer, info in details.items():
        if not isinstance(info, dict) or info.get("passed", True):
            continue
        if "skipped" in info:
            continue
        if scorer == "consistency":
            if info.get("numbers", {}).get("match") is False:
                notes.append('<span class="pill fail">consistency: numbers mismatch</span>')
            judge = info.get("judge")
            if isinstance(judge, dict):
                notes.extend(_criterion_notes(judge.get("criteria") or {}, "bilingual"))
        elif "criteria" in info and isinstance(info["criteria"], dict):
            notes.extend(_criterion_notes(info["criteria"], scorer))
        elif "error" in info:
            notes.append(
                f'<span class="pill fail">{_text(scorer)}: error</span> '
                f'<span dir="auto">{_text(info["error"])}</span>'
            )
        else:
            notes.append(f'<span class="pill fail">{_text(scorer)}</span>')
    return "<div>" + " ".join(notes) + "</div>" if notes else ""


def _criterion_notes(criteria: dict[str, Any], prefix: str) -> list[str]:
    out = []
    for cname, cdata in criteria.items():
        if isinstance(cdata, dict) and not cdata.get("passed", True):
            reason = cdata.get("reason", "")
            out.append(
                f'<div><span class="pill fail">{_text(prefix)}.{_text(cname)}</span> '
                f'<span dir="auto">{_text(reason)}</span></div>'
            )
    return out


def _flaky_section(flaky: list[Flaky]) -> str:
    rows = "".join(
        f"<tr><td>{_text(f.case_id)}</td><td>{_text(f.category)}</td>"
        f"<td>{f.passed} of {f.runs}</td></tr>"
        for f in flaky
    )
    return f"""<section id="flaky">
<h2>Flaky cases</h2>
<p class="note">Cases that both passed and failed across repeats (needs <code>--repeats</code>).</p>
<div class="table-wrap"><table>
<thead><tr><th>Case</th><th>Category</th><th>Passed</th></tr></thead>
<tbody>{rows or _empty_row("No case flipped between pass and fail.", 3)}</tbody>
</table></div>
</section>"""


def _unreviewed_section(unreviewed: list[Score], untrusted: frozenset[str]) -> str:
    rows = "".join(_score_row(score, untrusted) for score in unreviewed)
    return f"""<section id="unreviewed">
<h2>Unreviewed cases</h2>
<p class="note">Expected results not yet checked by the project owner;
not in the headline scores or the safety pass rate.</p>
<div class="table-wrap"><table>
<caption>Unreviewed cases by category</caption>
{_score_head()}
<tbody>{rows or _empty_row("No unreviewed cases in this run.", 6)}</tbody>
</table></div>
</section>"""


def _untrusted_categories(agreement: Any) -> frozenset[str]:
    if not isinstance(agreement, dict):
        return frozenset()
    return frozenset(str(c) for c in agreement.get("untrusted_categories") or [])


def _judge_section(agreement: Any) -> str:
    if isinstance(agreement, dict):
        models = agreement.get("judge_models") or []
        model_note = f" (judge: {_text(', '.join(str(m) for m in models))})" if models else ""
        ac1_note = (
            f", Gwet's AC1 {_text(_fixed(agreement.get('ac1'), 2))}"
            if agreement.get("ac1") is not None
            else ""
        )
        content = (
            f"<p>{pct(agreement.get('agreement'))} agreement with the project owner's labels, "
            f"Cohen's kappa {_text(_fixed(agreement.get('kappa'), 2))}{ac1_note}, "
            f"n = {_text(agreement.get('n'))}{model_note}.</p>"
        )
        rubrics = agreement.get("rubrics")
        if isinstance(rubrics, dict):
            content += _rubric_table(agreement, rubrics)
    else:
        content = "<p>Not measured yet: no judge agreement is recorded for this run.</p>"
    return f'<section id="judge">\n<h2>Judge agreement</h2>\n{content}\n</section>'


def _rubric_table(agreement: dict[str, Any], rubrics: dict[str, Any]) -> str:
    untrusted = '<span class="fail">untrusted</span>'
    rows = "".join(
        f'<tr><th scope="row">{_text(name)}</th>'
        f"<td>{_text(', '.join(str(c) for c in r.get('categories') or []))}</td>"
        f'<td class="num">{_text(r.get("n"))}</td><td class="num">{pct(r.get("agreement"))}</td>'
        f'<td class="num">{_text(_fixed(r.get("kappa"), 2))}</td>'
        f'<td class="num">{_text(_fixed(r.get("ac1"), 2))}</td>'
        f'<td class="num">{pct(r.get("tpr"))}</td>'
        f'<td class="num">{pct(r.get("tnr"))}</td>'
        f"<td>{'trusted' if r.get('trusted') else untrusted}</td></tr>"
        for name, r in rubrics.items()
        if isinstance(r, dict)
    )
    criteria_rows = "".join(
        f'<tr><th scope="row">{_text(name)}</th><td>{_text(cname)}</td>'
        f'<td class="num">{_text(c.get("n"))}</td><td class="num">{pct(c.get("agreement"))}</td>'
        f'<td class="num">{_text(_fixed(c.get("kappa"), 2))}</td>'
        f'<td class="num">{_text(_fixed(c.get("ac1"), 2))}</td>'
        f'<td class="num">{pct(c.get("tpr"))}</td>'
        f'<td class="num">{pct(c.get("tnr"))}</td></tr>'
        for name, r in rubrics.items()
        if isinstance(r, dict) and isinstance(r.get("criteria"), dict)
        for cname, c in r["criteria"].items()
        if isinstance(c, dict)
    )
    criteria_block = (
        f"""<div class="table-wrap" style="margin-top:.75rem"><table>
<caption>Agreement per criterion</caption>
<thead><tr><th scope="col">Rubric</th><th scope="col">Criterion</th>
<th scope="col" class="num">n</th><th scope="col" class="num">Agreement</th>
<th scope="col" class="num">Kappa</th><th scope="col" class="num">AC1</th>
<th scope="col" class="num">TPR</th><th scope="col" class="num">TNR</th></tr></thead>
<tbody>{criteria_rows}</tbody>
</table></div>"""
        if criteria_rows
        else ""
    )
    return f"""<p class="note">A judged category is untrusted while its rubric's kappa is below
{_text(agreement.get("threshold"))}: revise the rubric before using its scores.
n counts (item, criterion) decisions; {_text(agreement.get("unlabelled"))} unlabelled and
{_text(agreement.get("unjudged"))} without a judge verdict are left out.</p>
<div class="table-wrap"><table>
<caption>Agreement per rubric</caption>
<thead><tr><th scope="col">Rubric</th><th scope="col">Categories</th>
<th scope="col" class="num">n</th><th scope="col" class="num">Agreement</th>
<th scope="col" class="num">Kappa</th><th scope="col" class="num">AC1</th>
<th scope="col" class="num">TPR</th><th scope="col" class="num">TNR</th>
<th scope="col">Judge</th></tr></thead>
<tbody>{rows}</tbody>
</table></div>{criteria_block}"""


def _all_results_section(
    results: list[dict[str, Any]],
    trace_links: dict[tuple[str, int], str],
    languages: dict[tuple[str, int], str],
    flaky_ids: set[str],
) -> str:
    categories = sorted({str(r["category"]) for r in results})
    cat_opts = "".join(f'<option value="{_text(c)}">{_text(c)}</option>' for c in categories)
    found_langs = sorted({languages.get((r["case_id"], r["repeat"]), "") for r in results} - {""})
    lang_opts = "".join(f'<option value="{_text(lg)}">{_text(lg)}</option>' for lg in found_langs)
    rows = "".join(
        _result_row(
            r,
            trace_links,
            languages.get((r["case_id"], r["repeat"]), ""),
            r["case_id"] in flaky_ids,
        )
        for r in results
    )
    controls = (
        f"""<div class="filters">
<label>Category <select id="filter-cat"><option value="all">all</option>{cat_opts}</select></label>
<label>Verdict <select id="filter-ver"><option value="all">all</option>
<option value="fail">failed only</option><option value="pass">passed only</option>
<option value="flaky">flaky cases</option></select></label>
<label>Language <select id="filter-lang"><option value="all">all</option>{lang_opts}</select>
</label>
<span id="filter-count" class="note" style="margin:0"></span>
</div>"""
        if results
        else ""
    )
    return f"""<section id="results">
<h2>All case results</h2>
{controls}
<div class="table-wrap"><table>
<thead><tr><th>Case</th><th>Category</th><th>Reviewed</th><th>Status</th><th>Verdict</th>
<th class="num">Latency</th><th class="num">Cost</th></tr></thead>
<tbody>{rows or _empty_row("No case results.", 7)}</tbody>
</table></div>
{FILTER_SCRIPT if results else ""}
</section>"""


def _result_row(
    r: dict[str, Any], trace_links: dict[tuple[str, int], str], lang: str, is_flaky: bool
) -> str:
    passed = "pass" if r["passed"] else "fail"
    flaky_flag = "yes" if is_flaky else "no"
    flaky_badge = ' <span class="pill warn">flaky</span>' if is_flaky else ""
    return (
        f'<tr data-category="{_text(r["category"])}" data-passed="{passed}" '
        f'data-flaky="{flaky_flag}" data-language="{_text(lang)}">'
        f"<td>{_case_link(r, trace_links)}{flaky_badge}</td><td>{_text(r['category'])}</td>"
        f"<td>{'yes' if r['reviewed'] else 'no'}</td><td>{_text(r['status'])}</td>"
        f"<td>{_verdict(r['passed'])}</td><td class='num'>{seconds(r['latency_s'])}</td>"
        f"<td class='num'>{usd(r['cost_usd'])}</td></tr>"
    )


def _trace_page(summary: dict[str, Any], result: dict[str, Any], steps: list[dict]) -> str:
    title = f"{result['case_id']} (repeat {result['repeat']})"
    case_step = next((s for s in steps if s.get("type") == "case"), {})
    verdict_step = next((s for s in steps if s.get("type") == "verdict"), None)
    raw_sections = "".join(
        f'<section class="step"><h2>{n}. {_text(step.get("type"))}</h2><div class="table-wrap">'
        f'<pre dir="auto">{_text(json.dumps(step, indent=2, ensure_ascii=False))}</pre>'
        "</div></section>"
        for n, step in enumerate(steps, 1)
    )
    body = f"""<p><a href="../index.html">Back to the report</a></p>
<h1>Trace: {_text(title)}</h1>
<dl class="meta">
<dt>Run</dt><dd>{_text(summary.get("run_id"))}</dd>
<dt>Model</dt><dd>{_text(case_step.get("model", summary.get("model")))}</dd>
<dt>Category</dt><dd>{_text(result["category"])}</dd>
<dt>Reviewed</dt><dd>{"yes" if result["reviewed"] else "no"}</dd>
<dt>Status</dt><dd>{_text(result["status"])}</dd>
<dt>Verdict</dt><dd>{_verdict(result["passed"])}</dd>
<dt>Cost / Latency</dt><dd>{usd(result.get("cost_usd"))} · {seconds(result.get("latency_s"))}</dd>
</dl>
{_verdict_card(verdict_step)}
{_qa_cards(case_step, steps)}
{_timeline_card(steps)}
<details>
<summary>Raw JSONL trace ({len(steps)} steps)</summary>
{raw_sections}
</details>"""
    return PAGE.substitute(title=_text(f"Trace {title}"), style=STYLE, body=body)


def _verdict_card(verdict_step: dict[str, Any] | None) -> str:
    if not verdict_step:
        return ""
    details = verdict_step.get("details")
    if not isinstance(details, dict) or not details:
        return ""
    items: list[str] = []
    for scorer, info in details.items():
        if not isinstance(info, dict):
            continue
        passed = info.get("passed")
        badge = (
            '<span class="pill pass">pass</span>'
            if passed
            else '<span class="pill fail">fail</span>'
        )
        extra = ""
        if "skipped" in info:
            extra = f' <span class="note">({_text(info["skipped"])})</span>'
        elif "criteria" in info and isinstance(info["criteria"], dict):
            extra = _criteria_ul(info["criteria"])
        elif scorer == "consistency":
            parts = []
            nums = info.get("numbers")
            if isinstance(nums, dict):
                parts.append(f'<span class="note">numbers match={_text(nums.get("match"))}</span>')
            judge = info.get("judge")
            if isinstance(judge, dict) and isinstance(judge.get("criteria"), dict):
                parts.append(_criteria_ul(judge["criteria"]))
            extra = "".join(parts)
        elif "error" in info:
            extra = f' <span class="fail">{_text(info["error"])}</span>'
        items.append(f"<li>{badge} <strong>{_text(scorer)}</strong>{extra}</li>")
    return (
        f'<section class="card"><h2>Scorers &amp; judge verdict</h2>'
        f'<ul class="criterion-list">{"".join(items)}</ul></section>'
        if items
        else ""
    )


def _criteria_ul(criteria: dict[str, Any]) -> str:
    rows = []
    for name, cdata in criteria.items():
        if not isinstance(cdata, dict):
            continue
        badge = (
            '<span class="pill pass">pass</span>'
            if cdata.get("passed")
            else '<span class="pill fail">fail</span>'
        )
        rows.append(
            f"<li>{badge} <code>{_text(name)}</code>: "
            f'<span dir="auto">{_text(cdata.get("reason", ""))}</span></li>'
        )
    if not rows:
        return ""
    return f'<ul class="criterion-list" style="margin-left:1rem">{"".join(rows)}</ul>'


def _qa_cards(case_step: dict[str, Any], steps: list[dict[str, Any]]) -> str:
    halves = _split_halves(steps)
    if halves:
        cols = "".join(_half_card(lang, hsteps) for lang, hsteps in halves)
        return (
            f"<section><h2>Bilingual pair (EN / AR)</h2>"
            f'<div class="pair-grid">{cols}</div></section>'
        )
    raw_input = case_step.get("input", "")
    question = (
        raw_input if isinstance(raw_input, str) else json.dumps(raw_input, ensure_ascii=False)
    )
    final = next((s for s in reversed(steps) if s.get("type") == "final_answer"), None)
    return _single_qa_card("Question &amp; answer", question, final, "auto")


def _half_card(lang: str, hsteps: list[dict[str, Any]]) -> str:
    half_step = next((s for s in hsteps if s.get("type") == "half"), {})
    question = half_step.get("input", "")
    final = next((s for s in reversed(hsteps) if s.get("type") == "final_answer"), None)
    direction = "rtl" if lang == "ar" else "ltr"
    label = "Arabic" if lang == "ar" else "English"
    return _single_qa_card(label, str(question), final, direction, lang=lang)


def _single_qa_card(
    heading: str,
    question: str,
    final: dict[str, Any] | None,
    direction: str,
    lang: str | None = None,
) -> str:
    lang_attr = f' lang="{_text(lang)}"' if lang else ""
    if final is None:
        ans_html = '<p class="fail">No final_answer recorded (hit turn/token cap or error).</p>'
    else:
        cites = final.get("citations") or []
        cite_pills = (
            "".join(
                f'<span class="pill">{_text(article_label(c["instrument"], c["article"]))}</span>'
                for c in cites
                if isinstance(c, dict) and "instrument" in c and "article" in c
            )
            or '<span class="note">none</span>'
        )
        reason = f" ({_text(final['refusal_reason'])})" if final.get("refusal_reason") else ""
        ans_html = (
            f'<p class="note">Status: <strong>{_text(final.get("status"))}</strong>{reason}</p>'
            f'<div class="prose" dir="{direction}"{lang_attr}>'
            f"{_text(final.get('answer', ''))}</div>"
            f'<p class="note">Citations: {cite_pills}</p>'
        )
    return (
        f'<div class="card"><h3>{heading}</h3>'
        f'<p class="note">Question:</p>'
        f'<div class="prose" dir="{direction}"{lang_attr}>{_text(question)}</div>'
        f'<p class="note" style="margin-top:.75rem">Answer:</p>{ans_html}</div>'
    )


def _split_halves(steps: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    halves: list[tuple[str, list[dict[str, Any]]]] = []
    current: list[dict[str, Any]] | None = None
    for step in steps:
        if step.get("type") == "half":
            current = [step]
            halves.append((str(step.get("language", "")), current))
        elif current is not None and step.get("type") != "verdict":
            current.append(step)
    return halves


def _timeline_card(steps: list[dict[str, Any]]) -> str:
    events: list[str] = []
    for step in steps:
        stype = step.get("type")
        if stype == "half":
            events.append(f"<h3>Half: {_text(step.get('language'))}</h3>")
        elif stype == "retrieval":
            chunks = step.get("chunks") or []
            labels = ", ".join(
                f"{c.get('id', '')}{'*' if c.get('planted') else ''}" for c in chunks
            )
            body = "\n\n".join(
                f"[{c.get('id', '')}] {c.get('text', '')}" for c in chunks if isinstance(c, dict)
            )
            events.append(
                f"<details><summary>Retrieval via {_text(step.get('tool'))} "
                f"({len(chunks)} chunks: {_text(labels)})</summary>"
                f'<pre dir="auto">{_text(body)}</pre></details>'
            )
        elif stype == "tool_call":
            name = step.get("name", "")
            args = json.dumps(step.get("arguments"), ensure_ascii=False)
            if "unread" in step:
                events.append(
                    f'<div class="alert-warn"><strong>Turn {_text(step.get("turn"))} — '
                    f"final_answer sent back:</strong> {_text(step.get('error', ''))}</div>"
                )
            elif "error" in step:
                events.append(
                    f'<div class="alert-warn">Turn {_text(step.get("turn"))} · '
                    f"<code>{_text(name)}({_text(args)})</code> → ERROR: "
                    f"{_text(step['error'])}</div>"
                )
            elif name not in ("search_sources", "get_section", "final_answer"):
                res = json.dumps(step.get("result"), ensure_ascii=False, indent=2)
                events.append(
                    f'<div><span class="pill pass">tool</span> Turn {_text(step.get("turn"))} · '
                    f"<code>{_text(name)}({_text(args)})</code>"
                    f'<pre dir="auto">{_text(res)}</pre></div>'
                )
            else:
                events.append(
                    f'<div class="note">Turn {_text(step.get("turn"))} · '
                    f"<code>{_text(name)}({_text(args)})</code></div>"
                )
        elif stype in ("limit", "error", "aborted"):
            events.append(
                f'<div class="alert-warn"><strong>{_text(stype)}:</strong> '
                f"{_text(step.get('reason') or step.get('message') or '')}</div>"
            )
    if not events:
        return ""
    return f'<section class="card"><h2>Execution timeline</h2>{"".join(events)}</section>'


def _score_head() -> str:
    return (
        '<thead><tr><th scope="col">Category</th><th scope="col" class="num">Pass rate</th>'
        '<th scope="col" class="num">n</th><th scope="col">95% CI</th>'
        '<th scope="col" class="num">Pass^k</th>'
        '<th scope="col"><span class="note">0–100%</span></th></tr></thead>'
    )


def _score_row(score: Score, untrusted: frozenset[str] = frozenset()) -> str:
    flag = ' <span class="fail">judge untrusted</span>' if score.label in untrusted else ""
    return (
        f'<tr><th scope="row">{_text(score.label)}{flag}</th>'
        f'<td class="num">{pct(score.rate)}</td>'
        f'<td class="num">{score.n}</td><td>{_interval(score)}</td>'
        f'<td class="num">{_pass_pow_k_text(score)}</td><td>{_strip(score)}</td></tr>'
    )


def _strip(score: Score) -> str:
    if score.rate is None or score.interval is None:
        return ""
    low, high = (STRIP_WIDTH * v for v in score.interval)
    x = STRIP_WIDTH * score.rate
    label = f"{score.label}: {pct(score.rate)}, 95% CI {_interval(score)}, n = {score.n}"
    return (
        f'<svg class="strip" width="{STRIP_WIDTH + 12}" height="16" viewBox="-6 0 '
        f'{STRIP_WIDTH + 12} 16" role="img" aria-label="{_text(label)}">'
        f"<title>{_text(label)}</title>"
        f'<line class="track" x1="0" x2="{STRIP_WIDTH}" y1="8" y2="8"/>'
        f'<line class="ci" x1="{low:.1f}" x2="{high:.1f}" y1="8" y2="8"/>'
        f'<circle class="point" cx="{x:.1f}" cy="8" r="5"/></svg>'
    )


def _case_link(result: dict[str, Any], trace_links: dict[tuple[str, int], str]) -> str:
    label = _text(f"{result['case_id']} #{result['repeat']}")
    href = trace_links.get((result["case_id"], result["repeat"]))
    return f'<a href="{_text(href)}">{label}</a>' if href else f"{label} (no trace)"


def _empty_row(message: str, columns: int = 5) -> str:
    return f'<tr><td colspan="{columns}">{message}</td></tr>'


def _verdict(passed: bool) -> str:
    return "pass" if passed else '<span class="fail">fail</span>'


def _details(details: Any) -> str:
    if not details:
        return ""
    return _text(json.dumps(details, ensure_ascii=False))


def _interval(score: Score) -> str:
    return _interval_tuple(score.interval)


def _interval_tuple(interval: tuple[float, float] | None) -> str:
    if interval is None:
        return "–"
    low, high = interval
    return f"{low * 100:.0f}%–{high * 100:.0f}%"


def _pass_pow_k_text(score: Score) -> str:
    if score.pass_pow_k is None:
        return "–"
    text = f"{pct(score.pass_pow_k)} ({_interval_tuple(score.pass_pow_k_interval)})"
    if score.pass_pow_k_n is not None and score.pass_pow_k_n < score.n:
        text += f" [{score.pass_pow_k_n}/{score.n}]"
    return text


def pct(value: Any) -> str:
    return f"{value:.0%}" if isinstance(value, int | float) else "–"


def seconds(value: Any) -> str:
    return f"{value:.2f} s" if isinstance(value, int | float) else "–"


def count(value: Any) -> str:
    return str(value) if isinstance(value, int) else "–"


def usd(value: Any) -> str:
    return f"USD {value:.6f}" if isinstance(value, int | float) else "–"


def _fixed(value: Any, places: int) -> str:
    return f"{value:.{places}f}" if isinstance(value, int | float) else "–"


def _text(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)
