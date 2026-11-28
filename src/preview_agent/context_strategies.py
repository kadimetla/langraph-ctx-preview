"""
Three strategies for dynamic context selection — which registry objects to preview
before each System 2 reasoning call.

Configure via CONTEXT_STRATEGY env var:
  "llm"       — single LLM call, returns all needed keys as text  (default)
  "jev_type"  — one Noul call per key, run in parallel, calibrated probability
  "phase_llm" — deterministic phase pre-filter, then LLM on small candidate set
"""

import json
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


def _make_llm(model_string: str, **kwargs) -> BaseChatModel:
    """
    Provider-agnostic factory. Accepts 'provider:model' or bare 'model'.
    Examples:
      openai:gpt-4o-mini
      anthropic:claude-haiku-4-5-20251001
      google_genai:gemini-2.0-flash
      groq:llama-3.3-70b-versatile
    """
    if ":" in model_string:
        provider, model = model_string.split(":", 1)
        return init_chat_model(model, model_provider=provider, **kwargs)
    return init_chat_model(model_string, **kwargs)

from .registry import registry
from .state import AgentState


# ── Base ──────────────────────────────────────────────────────────────────────

class ContextStrategy(ABC):
    @abstractmethod
    def select_keys(self, state: AgentState) -> list[str]:
        """Return registry keys whose previews should be shown to System 2."""
        ...


# ── Strategy 1: LLM ───────────────────────────────────────────────────────────

class LLMStrategy(ContextStrategy):
    """
    One LLM call returns all needed keys as comma-separated text.

    When to use:
      - Large registries (> 15 objects) where N parallel calls would be slow
      - Quick prototyping — no extra setup required
      - Any registry size when parallel API calls are costly

    Tradeoff:
      + One call regardless of registry size
      - Generative output needs parsing
      - Can hallucinate key names (mitigated by filtering against available keys)
      - No calibrated confidence — binary include/exclude

    Example output: "df, results"  →  parsed to ["df", "results"]
    """

    def __init__(self) -> None:
        self._llm = _make_llm(os.environ["SYSTEM1_MODEL"], temperature=0, max_tokens=256)

    def select_keys(self, state: AgentState) -> list[str]:
        available = registry.available_keys()
        recent = [str(m.content)[:200] for m in state["messages"][-4:]]

        response = self._llm.invoke([
            SystemMessage(
                f"Available objects: {available}\n"
                "Reply with ONLY a comma-separated list of object names needed "
                "for the next analysis step. No explanations."
            ),
            HumanMessage(
                f"Goal: {state['goal']}\n"
                f"Iteration: {state['iterations']}\n"
                f"Recent history: {recent}"
            ),
        ])

        raw = str(response.content)
        selected = [k.strip() for k in raw.split(",") if k.strip() in available]
        return selected or available


# ── Strategy 2: Jev-type (Noul simulation) ────────────────────────────────────

class JevTypeStrategy(ContextStrategy):
    """
    Simulates Jev's Noul primitive: one yes/no relevance call per registry key,
    all run in parallel. Keys above the probability threshold are included.

    When to use:
      - Small registries (< 15 objects) where parallel calls are fast
      - When you need calibrated confidence per object (not just include/exclude)
      - When you want to swap in a real Jev/decision model endpoint later

    Tradeoff:
      + Calibrated probability per key — tunable threshold
      + Parallel execution — latency = slowest single call, not sum
      + Pattern is identical to real Jev API (swap _noul for a real endpoint)
      - N LLM calls vs 1 (expensive simulation; real Jev: ~25ms single forward pass)
      - Requires JSON parsing per call

    Real Jev equivalent:
      POST /v1/systemone
      {"state": "...", "question": {"type": "noul", "text": "is `df` needed?"}}
      → {"yes": 0.87}
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._llm = _make_llm(os.environ["SYSTEM1_MODEL"], temperature=0, max_tokens=128)

    def _noul(self, key: str, context: str) -> tuple[str, float]:
        """
        Single Noul call: is this key needed for the next step?
        Returns (key, probability_of_yes).
        """
        response = self._llm.invoke([
            SystemMessage(
                "You are a binary relevance scorer. "
                "Reply with ONLY valid JSON — no markdown, no explanation:\n"
                '{"relevant": true or false, "confidence": float 0.0-1.0}'
            ),
            HumanMessage(
                f"Is the object '{key}' needed for the next analysis step?\n\n"
                f"{context}"
            ),
        ])

        try:
            parsed = json.loads(str(response.content).strip())
            relevant   = bool(parsed.get("relevant", True))
            confidence = float(parsed.get("confidence", 0.5))
            # Convert to P(yes): if relevant=false, invert confidence
            return key, confidence if relevant else 1.0 - confidence
        except (json.JSONDecodeError, KeyError, ValueError):
            return key, 0.5  # uncertain — include by default at 0.5 threshold

    def select_keys(self, state: AgentState) -> list[str]:
        available = registry.available_keys()
        recent    = [str(m.content)[:200] for m in state["messages"][-4:]]
        context   = (
            f"Goal: {state['goal']}\n"
            f"Iteration: {state['iterations']}\n"
            f"Recent history: {recent}"
        )

        scores: dict[str, float] = {}

        # All Noul calls run in parallel — latency = slowest single call
        with ThreadPoolExecutor(max_workers=len(available)) as pool:
            futures = {pool.submit(self._noul, k, context): k for k in available}
            for future in as_completed(futures):
                key, prob = future.result()
                scores[key] = prob

        selected = [k for k, p in scores.items() if p >= self.threshold]
        return selected or available  # fallback if nothing clears threshold


# ── Strategy 3: Phase + LLM ───────────────────────────────────────────────────

class PhaseLLMStrategy(ContextStrategy):
    """
    Deterministic phase detection narrows the candidate set, then LLM picks
    from that small set (2-4 objects instead of the full registry).

    When to use:
      - Well-defined workflows with predictable stage progression
      - Large registries where you want to avoid showing irrelevant objects
      - When you want to avoid extra LLM calls entirely for simple phases

    Tradeoff:
      + LLM decides from 2-4 candidates, not 10-20 — less noise, cheaper
      + Phase detection is free (reads tool call history, no LLM)
      + Skips LLM entirely when only 1-2 candidates exist
      - Requires upfront definition of phase → candidate keys mapping
      - Phase inference is heuristic — may misclassify novel tool sequences

    Phase is inferred from tool call history:
      no tools called yet → "ingest"
      filter/sort/group called → "analyze"
      record_insight called → "report"
    """

    _TOOL_TO_PHASE: dict[str, str] = {
        "filter_rows":     "analyze",
        "sort_rows":       "analyze",
        "group_aggregate": "analyze",
        "compute_stats":   "analyze",
        "record_insight":  "report",
    }

    _PHASE_CANDIDATES: dict[str, list[str]] = {
        "ingest":  ["df", "schema", "raw_df"],
        "analyze": ["df", "filtered_df", "sorted_df", "grouped", "stats"],
        "report":  ["grouped", "results", "insights"],
    }

    def __init__(self) -> None:
        self._llm = _make_llm(os.environ["SYSTEM1_MODEL"], temperature=0, max_tokens=128)

    def _detect_phase(self, state: AgentState) -> str:
        """Infer phase from tool call history — no LLM call, no tokens."""
        phase = "ingest"
        for msg in state["messages"]:
            for tc in (getattr(msg, "tool_calls", None) or []):
                name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                if name in self._TOOL_TO_PHASE:
                    phase = self._TOOL_TO_PHASE[name]
        return phase

    def select_keys(self, state: AgentState) -> list[str]:
        available  = registry.available_keys()
        phase      = self._detect_phase(state)
        candidates = [k for k in self._PHASE_CANDIDATES.get(phase, available) if k in available]

        if not candidates:
            candidates = available

        # Only 1-2 candidates — no LLM needed, return directly
        if len(candidates) <= 2:
            return candidates

        # LLM picks from the small pre-filtered set
        recent = [str(m.content)[:200] for m in state["messages"][-4:]]
        response = self._llm.invoke([
            SystemMessage(
                f"Phase: {phase}. Candidates: {candidates}\n"
                "Reply with ONLY a comma-separated list of needed objects."
            ),
            HumanMessage(
                f"Goal: {state['goal']}\n"
                f"Recent history: {recent}"
            ),
        ])

        raw      = str(response.content)
        selected = [k.strip() for k in raw.split(",") if k.strip() in candidates]
        return selected or candidates


# ── Factory ───────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, type[ContextStrategy]] = {
    "llm":       LLMStrategy,
    "jev_type":  JevTypeStrategy,
    "phase_llm": PhaseLLMStrategy,
}


def get_strategy(name: str | None = None) -> ContextStrategy:
    key = name or os.getenv("CONTEXT_STRATEGY", "llm")
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown CONTEXT_STRATEGY '{key}'. "
            f"Choose from: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()
