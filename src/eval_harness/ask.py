"""`eval ask`: run one interactive question through the pack's retrieval, tools, and agent loop."""

import json
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from eval_harness.agent import run_agent
from eval_harness.budget import estimate_run_cost, should_abort
from eval_harness.cases import CaseError, load_open_questions
from eval_harness.config import Config
from eval_harness.final_answer import FinalAnswer
from eval_harness.ingest import Chunk
from eval_harness.ledger import Ledger
from eval_harness.openrouter import ChatResponse, EmbeddingResponse, OpenRouterClient
from eval_harness.pack import PackError, load_pack_tools, mark_open_questions
from eval_harness.refs import article_label
from eval_harness.runner import (
    ASSUMED_TOKENS_PER_SEARCH_QUERY,
    RunRefused,
    ask_guard,
    load_corpus,
    routed_model,
)
from eval_harness.search import search_tools
from eval_harness.trace import Trace


class AskAborted(Exception):
    """Ask spend crossed the remaining budget."""


@dataclass(frozen=True)
class AskOutcome:
    model: str
    final: FinalAnswer
    steps: list[dict[str, Any]]
    cost_usd: float
    latency_s: float
    sent_back: int


def ask_question(
    config: Config,
    client: OpenRouterClient,
    *,
    question: str,
    model_id: str | None = None,
) -> AskOutcome:
    """Run one question against the pack without writing a run directory. Raises RunRefused."""
    if not question.strip():
        raise RunRefused("question must be non-empty")
    chosen = model_id or config.agent_model
    models = client.models()
    if chosen not in models:
        raise RunRefused(f"model {chosen!r} is not in the OpenRouter models list")
    embedding_models = client.embedding_models()
    if config.embedding_model not in embedding_models:
        raise RunRefused(
            f"embedding model {config.embedding_model!r} is not in the OpenRouter embeddings list"
        )
    routed = routed_model(client, models[chosen], config.provider_for(chosen))
    embedding_info = embedding_models[config.embedding_model]
    manifest, index = load_corpus(config)
    instruments = {
        s.instrument: manifest.instruments[s.instrument] for s in manifest.indexed_sources
    }
    try:
        tools = load_pack_tools(config.pack)
    except PackError as exc:
        raise RunRefused(str(exc)) from exc
    if config.open_questions is not None:
        try:
            tools = mark_open_questions(tools, load_open_questions(config.open_questions))
        except CaseError as exc:
            raise RunRefused(str(exc)) from exc
    system_prompt = (config.pack / "system_prompt.md").read_text(encoding="utf-8")

    ledger = Ledger(config.ledger_path)
    prompt_tokens = config.budget.assumed_prompt_tokens_per_case
    agent_pp, agent_cp = routed.peak_prices(prompt_tokens)
    estimate = estimate_run_cost(
        case_count=1,
        history_per_case_usd=None,
        prompt_price_usd=agent_pp,
        completion_price_usd=agent_cp,
        assumed_prompt_tokens=prompt_tokens,
        assumed_completion_tokens=config.budget.assumed_completion_tokens_per_case,
        margin=config.budget.safety_margin,
    ) + estimate_run_cost(
        case_count=config.agent.max_turns,
        history_per_case_usd=None,
        prompt_price_usd=embedding_info.peak_prices(ASSUMED_TOKENS_PER_SEARCH_QUERY)[0],
        completion_price_usd=0.0,
        assumed_prompt_tokens=ASSUMED_TOKENS_PER_SEARCH_QUERY,
        assumed_completion_tokens=0,
        margin=config.budget.safety_margin,
    )
    _, remaining_usd, _ = ask_guard(config, client, estimate, ledger.total())

    run_id = f"ask-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    spend = 0.0
    aborted = False

    def check_not_aborted() -> None:
        if aborted:
            raise AskAborted("ask spend crossed the remaining budget")

    def record(response: ChatResponse | EmbeddingResponse, purpose: str, model: str) -> None:
        nonlocal spend, aborted
        ledger.append(
            run_id=run_id,
            purpose=purpose,
            model=model,
            usage=response.usage,
            case_id="ask",
            category="ask",
            provider=response.provider if isinstance(response, ChatResponse) else None,
        )
        spend += response.cost
        if aborted or should_abort(run_spend_usd=spend, remaining_usd=remaining_usd):
            aborted = True
            raise AskAborted("ask spend crossed the remaining budget")

    def embed_query(query: str) -> list[float]:
        check_not_aborted()
        response = client.embed(config.embedding_model, [query])
        record(response, "embedding", config.embedding_model)
        return response.vectors[0]

    trace = Trace(None)

    def record_retrieval(tool: str, chunks: list[Chunk]) -> None:
        trace.add(
            "retrieval",
            tool=tool,
            chunks=[
                {"id": c.id, "instrument": c.instrument, "article": c.article, "text": c.text}
                for c in chunks
            ],
        )

    started = time.monotonic()
    final = run_agent(
        client,
        model=routed,
        system_prompt=system_prompt,
        user_input=question,
        tools=[
            *search_tools(index, instruments, record_retrieval, embed_query),
            *tools,
        ],
        settings=config.agent,
        provider=config.provider_for(chosen),
        trace=trace,
        on_response=lambda resp: record(resp, "agent", routed.id),
        before_call=check_not_aborted,
    )
    latency_s = round(time.monotonic() - started, 3)
    sent_back = sum(1 for step in trace.steps if step["type"] == "tool_call" and "unread" in step)
    return AskOutcome(routed.id, final, trace.steps, spend, latency_s, sent_back)


def format_ask_outcome(outcome: AskOutcome, *, show_trace: bool = False) -> str:
    """Format an `AskOutcome` cleanly for terminal output."""
    final = outcome.final
    status = final.status + (f" ({final.refusal_reason})" if final.refusal_reason else "")
    citations = ", ".join(article_label(c.instrument, c.article) for c in final.citations) or "none"
    lines = [
        f"Model: {outcome.model}",
        f"Status: {status}",
        f"Citations: {citations}",
        "",
        final.answer or "(no answer; hit limit)",
    ]
    if show_trace:
        lines += ["", "--- Trace ---"]
        for step in outcome.steps:
            if step["type"] == "retrieval":
                ids = [c["id"] for c in step["chunks"]]
                lines.append(f"[retrieval:{step['tool']}] {', '.join(ids)}")
            elif step["type"] == "tool_call":
                args = json.dumps(step.get("arguments"), ensure_ascii=False)
                if "unread" in step:
                    lines.append(
                        f"[turn {step['turn']}] final_answer BOUNCED (unread: {step['unread']})"
                    )
                elif "error" in step:
                    lines.append(
                        f"[turn {step['turn']}] {step['name']}({args}) -> ERROR: {step['error']}"
                    )
                else:
                    res = json.dumps(step.get("result"), ensure_ascii=False)
                    if step["name"] in ("search_sources", "get_section"):
                        lines.append(f"[turn {step['turn']}] {step['name']}({args})")
                    else:
                        lines.append(f"[turn {step['turn']}] {step['name']}({args}) -> {res}")
            elif step["type"] == "limit":
                lines.append(f"[limit] {step.get('reason')} at turn {step.get('turn')}")
    lines += [
        "",
        f"Cost: USD {outcome.cost_usd:.6f} | Latency: {outcome.latency_s:.2f} s"
        + (f" | Sent back: {outcome.sent_back}" if outcome.sent_back else ""),
    ]
    return "\n".join(lines)
