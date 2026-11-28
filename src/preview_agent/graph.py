from langgraph.graph import END, START, StateGraph

from .nodes import (
    assemble_context_node,
    reasoning_node,
    request_context_node,
    route_after_reasoning,
    tool_executor,
)
from .state import AgentState


def build_graph():
    """
    Graph loop:

        START
          │
          ▼
      request_context   ← System 1 (Haiku) picks which objects to preview
          │
          ▼
      assemble_context  ← pure Python: renders live previews from registry
          │
          ▼
        reason          ← System 2 (Opus + extended thinking) reasons + calls tool
          │
      ┌───┴──────────┐
      ▼              ▼
    tools           END
      │
      └──→ request_context   (loop — context re-rendered after each tool mutation)
    """
    g = StateGraph(AgentState)

    g.add_node("request_context", request_context_node)
    g.add_node("assemble_context", assemble_context_node)
    g.add_node("reason", reasoning_node)
    g.add_node("tools", tool_executor)

    g.add_edge(START, "request_context")
    g.add_edge("request_context", "assemble_context")
    g.add_edge("assemble_context", "reason")
    g.add_conditional_edges(
        "reason",
        route_after_reasoning,
        {"tools": "tools", "request_context": "request_context", "done": END},
    )
    # After tools mutate live objects, go back to re-render previews
    g.add_edge("tools", "request_context")

    return g.compile()
