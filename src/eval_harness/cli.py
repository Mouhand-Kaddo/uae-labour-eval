"""`eval` command line. The OpenRouter key is read only from OPENROUTER_API_KEY."""

import argparse
import os
import sys
from pathlib import Path

lazy import httpx

from eval_harness.config import Config, ConfigError, load_config
lazy from eval_harness.ask import AskAborted, ask_question, format_ask_outcome
lazy from eval_harness.benchmark_site import generate_site
lazy from eval_harness.budget import remaining_budget
lazy from eval_harness.compare import compare_runs
lazy from eval_harness.embeddings import EmbedAborted, EmbedRefused, embed_corpus
lazy from eval_harness.fetch import FetchError, fetch_sources
lazy from eval_harness.gate import ThresholdsError, gate, gate_table, load_thresholds
lazy from eval_harness.ingest import IngestError, ingest
lazy from eval_harness.judge_check import (
    JudgeCheckAborted,
    JudgeCheckError,
    judge_agreement,
    judge_pending,
    sample_check_set,
)
lazy from eval_harness.ledger import Ledger
lazy from eval_harness.manifest import ManifestError, load_manifest
lazy from eval_harness.openrouter import OpenRouterClient, OpenRouterError
lazy from eval_harness.report import ReportError, read_run, write_report
lazy from eval_harness.report_stats import report_numbers
lazy from eval_harness.runner import RunRefused, run_eval
lazy from eval_harness.search import VALID_SEARCH_MODES

EXIT_GATE_FAILED = 1
EXIT_REFUSED = 2
EXIT_ABORTED = 3


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(Path(args.config))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if args.command == "fetch":
        return _fetch(config, transport)
    if args.command == "ingest":
        return _ingest(config)

    if args.command == "report":
        return _report(config, args.run, args.out)
    if args.command == "site":
        return _site(config, args)
    if args.command == "gate":
        return _gate(config, args.run)
    if args.command == "compare":
        return _compare(config, args.run_a, args.run_b)
    if args.command == "judge-agreement":
        verdicts = None if args.verdicts is None else Path(args.verdicts)
        return _judge_agreement(config, verdicts)
    if args.command == "judge-check" and args.action == "sample":
        return _judge_check_sample(config, args.runs, args.size, args.seed, args.include_calc)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("error: OPENROUTER_API_KEY is not set", file=sys.stderr)
        return EXIT_REFUSED
    client = OpenRouterClient(api_key, transport=transport)

    if args.command == "budget":
        return _budget(config, client)
    if args.command == "embed":
        return _embed(config, client)
    if args.command == "ask":
        return _ask(config, client, args)
    if args.command == "judge-check":
        verdicts = None if args.verdicts is None else Path(args.verdicts)
        return _judge_check_judge(
            config, client, args.limit, args.model, verdicts, args.force, args.workers
        )

    try:
        run = run_eval(
            config,
            client,
            model_id=args.model or config.agent_model,
            category=args.category,
            case_ids=args.case,
            limit=args.limit,
            repeats=args.repeats,
            search_mode=args.search_mode,
            pack_tools=not args.no_pack_tools,
            citation_guard=not args.no_citation_guard,
            workers=args.workers,
        )
    except (RunRefused, OpenRouterError) as exc:
        print(f"run refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if run.status == "aborted":
        print("run aborted: its spend crossed the remaining budget", file=sys.stderr)
        return EXIT_ABORTED
    return 0


def _fetch(config: Config, transport: httpx.BaseTransport | None) -> int:
    try:
        fetch_sources(load_manifest(config.pack), config.sources_dir, transport=transport)
    except (ManifestError, FetchError) as exc:
        print(f"fetch failed:\n{exc}", file=sys.stderr)
        return EXIT_REFUSED
    return 0


def _ingest(config: Config) -> int:
    try:
        chunks = ingest(load_manifest(config.pack), config.sources_dir, config.index_dir)
    except (ManifestError, IngestError) as exc:
        print(f"ingest failed: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    for source in sorted({c.source for c in chunks}):
        articles = {c.article for c in chunks if c.source == source}
        count = sum(c.source == source for c in chunks)
        print(f"ok {source}: {len(articles)} articles, {count} chunks")
    print(f"wrote {len(chunks)} chunks to {config.index_dir}")
    return 0


def _embed(config: Config, client: OpenRouterClient) -> int:
    try:
        count = embed_corpus(config, client)
    except EmbedAborted as exc:
        print(f"embed aborted: {exc}", file=sys.stderr)
        return EXIT_ABORTED
    except (EmbedRefused, IngestError, OpenRouterError) as exc:
        print(f"embed failed: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"embedded {count} chunk(s) with {config.embedding_model}")
    return 0


def _ask(config: Config, client: OpenRouterClient, args: argparse.Namespace) -> int:
    try:
        outcome = ask_question(config, client, question=args.question, model_id=args.model)
    except AskAborted as exc:
        print(f"ask aborted: {exc}", file=sys.stderr)
        return EXIT_ABORTED
    except (RunRefused, OpenRouterError) as exc:
        print(f"ask refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(format_ask_outcome(outcome, show_trace=args.show_trace))
    return 0


def _budget(config: Config, client: OpenRouterClient) -> int:
    ledger_total = Ledger(config.ledger_path).total()
    print(f"ledger total USD {ledger_total:.6f}")
    try:
        key_usage = client.key_usage()
    except OpenRouterError as exc:
        print(f"error: key usage is unreachable: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"key usage USD {key_usage:.6f}")
    remaining = remaining_budget(config.budget.ceiling_usd, ledger_total, key_usage)
    print(f"remaining USD {remaining:.6f} of {config.budget.ceiling_usd:.2f}")
    return 0


def _run_dir(config: Config, run: str) -> Path:
    run_dir = Path(run) if Path(run).is_dir() else config.runs_dir / run
    if not run_dir.is_dir():
        raise ReportError(f"no run directory {run!r} (looked in {config.runs_dir})")
    return run_dir


def _report(config: Config, run: str, out: str | None) -> int:
    try:
        index = write_report(_run_dir(config, run), None if out is None else Path(out))
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"report written to {index}")
    return 0


def _site(config: Config, args: argparse.Namespace) -> int:
    try:
        run_dirs = [_run_dir(config, run) for run in args.runs]
        ablation_dirs = [_run_dir(config, run) for run in (args.ablations or [])]
        judge_comparison = None if args.judge_comparison is None else Path(args.judge_comparison)
        assets_dir = None if args.assets_out is None else Path(args.assets_out)
        index = generate_site(
            run_dirs,
            Path(args.out),
            pack=config.pack,
            ablation_dirs=ablation_dirs,
            judge_comparison_path=judge_comparison,
            assets_dir=assets_dir,
        )
    except (ReportError, ThresholdsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"site written to {index}")
    return 0


def _gate(config: Config, run: str) -> int:
    try:
        thresholds = load_thresholds(config.pack)
        summary = read_run(_run_dir(config, run))
    except (ThresholdsError, ReportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    rows = gate(report_numbers(summary["cases"]), thresholds)
    print(gate_table(rows))
    failed = [row.score.label for row in rows if row.problem is not None]
    if failed:
        print(f"gate failed: {', '.join(failed)}")
        return EXIT_GATE_FAILED
    print("gate passed")
    return 0


def _compare(config: Config, run_a: str, run_b: str) -> int:
    try:
        summaries = [read_run(_run_dir(config, run)) for run in (run_a, run_b)]
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(compare_runs(*summaries))
    return 0


def _judge_check_sample(
    config: Config, runs: list[str], size: int, seed: int, include_calc: bool = False
) -> int:
    try:
        items = sample_check_set(
            config,
            [_run_dir(config, run) for run in runs],
            size=size,
            seed=seed,
            include_calc=include_calc,
        )
    except (ReportError, JudgeCheckError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    counts: dict[tuple[str, str], int] = {}
    for item in items:
        key = (item.case.category, "broken" if item.breakage else "real")
        counts[key] = counts.get(key, 0) + 1
    for (category, kind), count in sorted(counts.items()):
        print(f"{category} {kind}: {count}")
    pending = sum(item.verdict is None for item in items)
    print(f"wrote {len(items)} items; {pending} still need a judge verdict (judge-check judge)")
    return 0


def _judge_check_judge(
    config: Config,
    client: OpenRouterClient,
    limit: int | None,
    model_id: str | None,
    verdicts_path: Path | None,
    force: bool,
    workers: int,
) -> int:
    try:
        judged, spend = judge_pending(
            config,
            client,
            limit=limit,
            model_id=model_id,
            verdicts_path=verdicts_path,
            force=force,
            workers=workers,
        )
    except JudgeCheckAborted as exc:
        print(f"{exc}", file=sys.stderr)
        return EXIT_ABORTED
    except (JudgeCheckError, OpenRouterError) as exc:
        print(f"judge-check refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"judged {judged} item(s); spend USD {spend:.6f}")
    return 0


def _judge_agreement(config: Config, verdicts_path: Path | None) -> int:
    try:
        result = judge_agreement(
            config.pack,
            verdicts_path=verdicts_path,
            write_agreement=verdicts_path is None,
        )
    except JudgeCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(
        f"{result['n']} labelled decisions with a judge verdict across {result['items']} items; "
        f"{result['unlabelled']} unlabelled, {result['unjudged']} without a judge verdict"
    )
    print("| Rubric | Criterion | n | Agreement | Kappa | AC1 | TPR | TNR | Trust |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, rubric in result["rubrics"].items():
        for criterion, measured in rubric["criteria"].items():
            print(f"| {name} | {criterion} | {_measured(measured)} | |")
        trust = "trusted" if rubric["trusted"] else "UNTRUSTED"
        print(f"| **{name}** | all | {_measured(rubric)} | {trust} |")
    print(f"| **overall** | | {_measured(result)} | |")
    untrusted = ", ".join(result["untrusted_categories"]) or "none"
    print(f"judged categories untrusted (kappa below {result['threshold']}): {untrusted}")
    return 0


def _measured(measured: dict) -> str:
    return " | ".join(
        [
            str(measured["n"]),
            _pct_or_na(measured.get("agreement")),
            _float_or_na(measured.get("kappa")),
            _float_or_na(measured.get("ac1")),
            _pct_or_na(measured.get("tpr")),
            _pct_or_na(measured.get("tnr")),
        ]
    )


def _pct_or_na(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _float_or_na(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval", description="Eval harness for a legal agent.")
    parser.add_argument("--config", default="config.toml", help="path to config.toml")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run cases against a model")
    run.add_argument("--model", help="OpenRouter model ID (default: agent model from config)")
    run.add_argument("--category", help="only run cases in this category")
    run.add_argument(
        "--case", action="append", help="only run the case with this ID (repeat for several)"
    )
    run.add_argument("--limit", type=_positive_int, help="run at most N cases")
    run.add_argument("--repeats", type=_positive_int, default=1, help="run each case K times")
    run.add_argument(
        "--search-mode",
        choices=list(VALID_SEARCH_MODES),
        default="hybrid",
        help="retrieval ranking mode (default: hybrid)",
    )
    run.add_argument(
        "--no-pack-tools",
        action="store_true",
        help="disable domain calculation tools (ablation)",
    )
    run.add_argument(
        "--no-citation-guard",
        action="store_true",
        help="disable unread-citation final_answer bounce-back (ablation)",
    )
    run.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="number of concurrent case worker threads (default: 1)",
    )

    ask = commands.add_parser("ask", help="ask the agent one interactive question (paid)")
    ask.add_argument("question", help="question in English or Arabic")
    ask.add_argument("--model", help="OpenRouter model ID (default: agent model from config)")
    ask.add_argument(
        "--show-trace", action="store_true", help="print retrieved chunks and tool calls"
    )

    commands.add_parser("fetch", help="download the manifest's sources and verify their SHA-256")
    commands.add_parser("ingest", help="chunk the fetched sources into the search index")
    commands.add_parser("embed", help="embed chunks that have no cached vector (paid)")
    commands.add_parser("budget", help="show ledger total, key usage and remaining budget")

    report = commands.add_parser("report", help="write the HTML report for a run")
    report.add_argument("run", help="run ID under runs_dir, or a path to a run directory")
    report.add_argument(
        "--out",
        help="folder to write the report into (default: <run>/report), e.g. reports/<run-id>",
    )

    site = commands.add_parser("site", help="write a static multi-model benchmark portal")
    site.add_argument("runs", nargs="+", help="run IDs under runs_dir, or paths to run directories")
    site.add_argument("--out", required=True, help="output folder for the static site")
    site.add_argument("--ablations", nargs="*", help="optional ablation run IDs or paths")
    site.add_argument("--judge-comparison", help="optional JSON file of candidate judge metrics")
    site.add_argument("--assets-out", help="optional folder for standalone SVG charts")

    gate_command = commands.add_parser(
        "gate", help="check a run against the pack's thresholds; exit 1 if any is missed"
    )
    gate_command.add_argument("run", help="run ID under runs_dir, or a path to a run directory")

    compare = commands.add_parser("compare", help="show two runs side by side")
    compare.add_argument("run_a", help="run ID under runs_dir, or a path to a run directory")
    compare.add_argument("run_b", help="run ID under runs_dir, or a path to a run directory")

    judge_check = commands.add_parser("judge-check", help="build and judge the judge-check set")
    actions = judge_check.add_subparsers(dest="action", required=True)
    sample = actions.add_parser(
        "sample", help="sample judged answers from runs into the pack's blind labelling file"
    )
    sample.add_argument("runs", nargs="+", help="run IDs under runs_dir, or run directories")
    sample.add_argument("--size", type=_positive_int, default=40, help="real answers to draw")
    sample.add_argument("--seed", type=int, default=18, help="random seed for the draw")
    sample.add_argument(
        "--include-calc",
        action="store_true",
        help="also sample calc traces (with tool outputs) into the grounding stratum",
    )
    judge = actions.add_parser("judge", help="ask the judge about items with no verdict (paid)")
    judge.add_argument("--limit", type=_positive_int, help="judge at most N items")
    judge.add_argument("--model", help="override judge model ID")
    judge.add_argument("--verdicts", help="write candidate verdicts to a separate JSON path")
    judge.add_argument("--force", action="store_true", help="re-judge items even if already judged")
    judge.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="number of concurrent judge worker threads (default: 1)",
    )

    agr = commands.add_parser(
        "judge-agreement", help="compare the owner's labels with the judge (raw, kappa, AC1)"
    )
    agr.add_argument(
        "--verdicts", help="optional alternate verdicts JSON to score non-destructively"
    )
    return parser
