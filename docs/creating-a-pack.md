# Creating a Domain Pack

`src/eval_harness/` contains zero domain-specific logic ([ADR-0006](adr/0006-generic-core-and-domain-packs.md)): fetching, PDF ingestion, BM25 + embedding hybrid search, the tool-calling loop, deterministic scorers, judge calibration, budget guard, HTML reports, and paired statistics all operate on any pack pointed to by `config.toml`.

A minimal working reference pack with a bundled synthetic source PDF (`sources/policy-en.pdf`) lives in [`packs/example/`](../packs/example/), and [`tests/test_pack.py`](../tests/test_pack.py) verifies both that `packs/example/` ingests and runs end to end offline and that `src/eval_harness/` holds no domain-specific references.

## Required and optional pack files

```text
packs/<your_pack>/
├── config.toml                   # optional: standalone config pointing to this pack
├── manifest.toml                 # required: instruments, Wayback/official URLs, SHA-256, heading regex
├── sources/                      # optional: bundled source PDFs (matching manifest SHA-256)
├── system_prompt.md              # required: agent instructions
├── __init__.py                   # optional: exports TOOLS: list[Tool]
└── evals/
    ├── thresholds.toml           # required for `eval gate`: safety + [headline] rates
    ├── cases/*.yaml              # required: frozen test cases
    ├── rubrics/*.md              # optional: `## snake_case` criteria for `judge:<stem>`
    └── judge_check/              # optional: blind hand labels + agreement.json (ADR-0009)
```

## Contract summary

1. **`manifest.toml`**: Declare `[instruments.<id>]` with a `title`, and `[[sources]]` entries with `id`, `instrument`, `language`, `official_url`, `wayback_url`, `retrieved`, `sha256`, `indexed`, and (when `indexed = true`) `heading_pattern` (with one capture group for article/section number).
2. **`__init__.py`**: If present, expose `TOOLS = [Tool(...), ...]` using `eval_harness.agent.Tool`. Returned dicts may include `"open_questions": ["OQ-001", ...]` if `open_questions` is set in `config.toml`; the harness annotates each ID with `status: "open" | "decided"`.
3. **`evals/cases/*.yaml`**: Each entry specifies `id`, `category`, `language` (`en`, `ar`, or `both`), `input`, `expected`, `scoring`, `reviewed`, `refs`, `depends_on`, and `rationale`.
4. **`evals/rubrics/*.md`**: Each file `<name>.md` registers the `judge:<name>` scorer; every `## <criterion_id>` heading becomes a required boolean field + reason in the judge's strict JSON schema.
5. **Ingest, test offline, or run live (with BM25 or embeddings)**:
   ```bash
   # 1. Offline ingestion (bundled synthetic PDF, no API key or network required)
   uv run eval --config packs/example/config.toml ingest

   # 2. Offline end-to-end verification (fake OpenRouter transport, no API key required)
   uv run pytest tests/test_pack.py -k example

   # 3. Live BM25 evaluation (skips embedding index/model calls; requires OPENROUTER_API_KEY and network)
   uv run --env-file .env eval --config packs/example/config.toml run --search-mode bm25
   ```
