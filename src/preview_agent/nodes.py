import os

from langchain_community.chat_models import ChatLiteLLM
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode

from .registry import registry
from .state import AgentState
from .tools import TOOLS

# ── Models (configured via env vars) ──────────────────────────────────────────
# LiteLLM model string — examples:
#   OpenAI:    "gpt-4o-mini" / "gpt-4o" / "o3-mini"
#   Anthropic: "claude-haiku-4-5-20251001" / "claude-opus-4-8"
#   Google:    "gemini/gemini-2.0-flash" / "gemini/gemini-2.5-pro"
#   Groq:      "groq/llama-3.3-70b-versatile"
#   Ollama:    "ollama/llama3"

_SYSTEM1_MODEL = os.getenv("SYSTEM1_MODEL", "gpt-4o-mini")
_SYSTEM2_MODEL = os.getenv("SYSTEM2_MODEL", "gpt-4o")

# System 1 — fast, cheap: routing/classification only
_context_selector = ChatLiteLLM(
    model=_SYSTEM1_MODEL,
    temperature=0,
    max_tokens=256,
)

# System 2 — deliberate reasoning on targeted context
_reasoner = ChatLiteLLM(
    model=_SYSTEM2_MODEL,
    temperature=0,
    max_tokens=8000,
).bind_tools(TOOLS)


# ── Nodes ─────────────────────────────────────────────────────────────────────

def request_context_node(state: AgentState) -> dict:
    """
    System 1: classify which registry objects are relevant for the next step.
    Fast and cheap — routing decision, not a reasoning task.
    """
    available = registry.available_keys()
    recent = [str(m.content)[:200] for m in state["messages"][-4:]]

    response = _context_selector.invoke([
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
    requested = [k.strip() for k in raw.split(",") if k.strip() in available]

    if not requested:
        requested = available  # fallback: show everything

    return {"requested_keys": requested}


def assemble_context_node(state: AgentState) -> dict:
    """
    Pure Python — no LLM call, no tokens consumed here.
    Re-renders live object previews from the registry on every turn.
    Objects may have been mutated by the previous tool call.
    """
    context = registry.preview_selected(state["requested_keys"])
    return {"dynamic_context": context}


def reasoning_node(state: AgentState) -> dict:
    """
    System 2: reasons step-by-step on the targeted preview,
    decides which tool to call next, or declares DONE.
    """
    response = _reasoner.invoke([
        SystemMessage(
            f"You are a data analysis agent.\n\n"
            f"Goal: {state['goal']}\n\n"
            f"=== Current live state (targeted preview) ===\n"
            f"{state['dynamic_context']}\n\n"
            "Think step by step: what does the current state tell you? "
            "What has changed since the last action? What is the best next step?\n\n"
            "Use tools to make progress. "
            "When the goal is fully achieved and insights are recorded, "
            "end your response with the word DONE."
        ),
        *state["messages"],
    ])

    text = str(response.content)
    return {
        "messages": [response],
        "iterations": state["iterations"] + 1,
        "done": "DONE" in text.upper(),
    }


# Executes whichever tool the LLM called
tool_executor = ToolNode(TOOLS)


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_reasoning(state: AgentState) -> str:
    if state["done"] or state["iterations"] >= 10:
        return "done"

    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"

    return "request_context"
