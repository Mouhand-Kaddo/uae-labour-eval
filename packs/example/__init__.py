"""Minimal example pack demonstrating the Tool contract (ADR-0006)."""

from typing import Any

from eval_harness.agent import Tool


def calculate_stipend(arguments: dict[str, Any]) -> dict[str, Any]:
    """Compute annual home-office stipend at USD 50/month for eligible remote months."""
    months = arguments.get("remote_months")
    if isinstance(months, bool) or not isinstance(months, int | float) or months < 0:
        raise ValueError("remote_months must be a non-negative number")
    capped = min(float(months), 12.0)
    return {
        "stipend_usd": round(capped * 50.0, 2),
        "eligible_months": capped,
        "refs": [{"instrument": "Acme Remote Work Policy", "article": "2", "clause": "1"}],
    }


STIPEND_TOOL = Tool(
    name="calculate_stipend",
    description=(
        "Calculate annual remote-work equipment stipend in USD from eligible remote months."
    ),
    parameters={
        "type": "object",
        "properties": {"remote_months": {"type": "number", "minimum": 0}},
        "required": ["remote_months"],
        "additionalProperties": False,
    },
    run=calculate_stipend,
)

TOOLS = [STIPEND_TOOL]
