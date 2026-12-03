"""Shared test fixtures: a scripted fake chat model and fake MCP-shaped tools, no network involved."""

import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Pops queued responses (AIMessage for chat calls, any object for structured output) in order."""

    responses: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        message = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda _: self.responses.pop(0))


@pytest.fixture
def tool_calls_log() -> list[tuple[str, dict]]:
    return []


@pytest.fixture
def fake_tools(tool_calls_log: list[tuple[str, dict]]):
    @tool
    def search_knowledge(question: str) -> str:
        """Search the shop's knowledge base."""
        tool_calls_log.append(("search_knowledge", {"question": question}))
        return json.dumps([{"key": "fact:4", "text": "Доставка в Худжанд 25 сомони, срок 2-3 дня."}])

    @tool
    def find_product(query: str) -> str:
        """Find one product by name or description."""
        tool_calls_log.append(("find_product", {"query": query}))
        return json.dumps({"found": True, "id": "milano", "name": "Milano", "price": 890,
                           "sizes": ["S", "M", "L"]})

    @tool
    def check_stock(product_id: str, size: str) -> str:
        """How many units of a product are in stock in a given size."""
        tool_calls_log.append(("check_stock", {"product_id": product_id, "size": size}))
        return json.dumps({"product_id": product_id, "size": size, "in_stock": 2})

    @tool
    def create_order_draft(product_id: str, size: str, qty: int, city: str) -> str:
        """Create an order draft."""
        tool_calls_log.append(("create_order_draft",
                               {"product_id": product_id, "size": size, "qty": qty, "city": city}))
        return json.dumps({"order_id": 1, "product": "Milano", "size": size, "qty": qty,
                           "total_somoni": 890 * qty, "city": city, "status": "draft"})

    @tool
    def set_order_status(order_id: int, status: str) -> str:
        """Staff only: confirm or reject a draft."""
        tool_calls_log.append(("set_order_status", {"order_id": order_id, "status": status}))
        return json.dumps({"order_id": order_id, "status": status})

    return [search_knowledge, find_product, check_stock, create_order_draft, set_order_status]
