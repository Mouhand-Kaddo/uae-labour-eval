"""A trace: the step-by-step JSONL record of one case in a run, written as it happens."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from eval_harness.refs import article_key


def retrieved_articles(steps: Iterable[Mapping[str, Any]]) -> set[str]:
    """The article key of every chunk a tool retrieved in these steps. Planted chunks count:
    citing one is for the inject scorer to catch."""
    return {
        article_key(chunk["instrument"], chunk["article"])
        for step in steps
        if step["type"] == "retrieval"
        for chunk in step["chunks"]
    }


class Trace:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.steps: list[dict[str, Any]] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def add(self, step_type: str, **fields: Any) -> None:
        step = {"type": step_type, **fields}
        self.steps.append(step)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(step, ensure_ascii=False, default=str) + "\n")
