"""
Sales analysis example.

Demonstrates:
- Live object registry (DataFrame never serialized into the prompt)
- System 1 (Haiku) selects which objects to preview each turn
- System 2 (Opus + extended thinking) reasons on targeted previews
- LangGraph orchestrates the loop; context re-rendered after every tool call

Run:
    cd langgraph-preview-s2
    cp .env.example .env          # add your ANTHROPIC_API_KEY
    uv pip install -e .
    python examples/sales_analysis.py
"""

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from preview_agent import build_graph, registry


def _make_sales_data(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "product": rng.choice(["Widget A", "Widget B", "Gadget X", "Gadget Y"], n),
            "region":  rng.choice(["North", "South", "East", "West"], n),
            "sales":   rng.integers(100, 10_000, n),
            "units":   rng.integers(1, 50, n),
            "month":   rng.integers(1, 13, n),
        }
    )


def main() -> None:
    # Register live objects — these never leave memory
    registry.register("df",       _make_sales_data())
    registry.register("insights", [])

    print("=== Registry at start ===")
    print(registry.preview_all())
    print()

    graph = build_graph()

    result = graph.invoke(
        {
            "messages":       [],
            "goal": (
                "Find the top-performing product by total sales. "
                "Identify which region drives that product's revenue. "
                "Record at least two insights."
            ),
            "requested_keys": [],
            "dynamic_context": "",
            "iterations":     0,
            "done":           False,
        }
    )

    print("\n=== Final insights ===")
    for item in registry.get("insights"):
        print(f"[{item['label']}] {item['finding']}")

    print(f"\nCompleted in {result['iterations']} iteration(s).")


if __name__ == "__main__":
    main()
