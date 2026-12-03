"""Wire it together: start the MCP tool server, load its tools, pick models, add tracing and memory.

    async with open_agent() as agent:
        out = await agent.chat("thread-1", "Сколько стоит пальто Milano?")
"""

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import build_graph
from .llm import chain_models


def mcp_servers() -> dict[str, dict]:
    # Spawn our own server over stdio. Point SHOP_MCP_URL at a remote one to use HTTP instead.
    if url := os.getenv("SHOP_MCP_URL"):
        return {"shop": {"transport": "streamable_http", "url": url}}
    return {"shop": {"transport": "stdio", "command": sys.executable, "args": ["-m", "shop_agent.mcp_server"]}}


def tracing_callbacks() -> list:
    """Langfuse traces every node, model call and tool call, if LANGFUSE_PUBLIC_KEY/SECRET_KEY are set."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return []
    from langfuse.langchain import CallbackHandler
    return [CallbackHandler()]


@dataclass
class Agent:
    graph: Any
    callbacks: list = field(default_factory=list)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "callbacks": self.callbacks,
                "recursion_limit": 40, "metadata": {"langfuse_session_id": thread_id}}

    async def chat(self, thread_id: str, text: str) -> dict:
        return self._result(await self.graph.ainvoke({"messages": [HumanMessage(text)]}, self._config(thread_id)))

    async def decide(self, thread_id: str, approved: bool) -> dict:
        """A shop employee approves or rejects the pending order draft; the graph resumes."""
        return self._result(await self.graph.ainvoke(Command(resume={"approved": approved}), self._config(thread_id)))

    @staticmethod
    def _result(state: dict) -> dict:
        pending = state.get("__interrupt__")
        return {
            "reply": None if pending else state["messages"][-1].content,
            "pending_approval": pending[0].value if pending else None,
            "intent": state.get("intent"),
            "language": state.get("language"),
            "handoff_reason": state.get("handoff_reason") or None,
            "order": state.get("order"),
        }


@asynccontextmanager
async def open_agent(models=None, checkpointer=None) -> AsyncIterator[Agent]:
    client = MultiServerMCPClient(mcp_servers())
    # One long-lived session: the order drafts live in the server process between tool calls.
    async with client.session("shop") as session:
        tools = await load_mcp_tools(session)
        graph = build_graph(models or chain_models(), tools, checkpointer or InMemorySaver())
        yield Agent(graph, tracing_callbacks())
