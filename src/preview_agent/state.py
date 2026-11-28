from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    goal: str

    # Context selection — what System 1 (Haiku) decided to show
    requested_keys: list[str]

    # Assembled preview strings — what System 2 actually sees
    dynamic_context: str

    iterations: int
    done: bool
