"""The agent: a LangGraph state machine with a router (supervisor) and two specialist agents.

    guard_in ─► router ─┬─► support ⇄ support_tools ─┐
       │                ├─► sales   ⇄ sales_tools ───┼─► guard_out ─► END
       │                │      └─► approve (human) ──┘        │
       └─(blocked)──────┴─► handoff ◄─────────────────────────┘ (ungrounded answer)

- router:   picks support, sales or human for each customer message (structured output).
- support:  answers shop questions with search_knowledge (RAG).
- sales:    finds products, checks stock, drafts orders.
- approve:  pauses the graph (interrupt) until a shop employee approves or rejects the draft.
- handoff:  hands the chat to a person: blocked input, too many steps, made-up prices, or asked for.
Tools come from the MCP server; models come from llm.with_failover.
"""

import re
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from . import guardrails
from .llm import with_failover

MAX_STEPS = 6  # model calls per customer message; past this the agent is looping, so a human takes over

SUPPORT_TOOLS = {"search_knowledge"}
SALES_TOOLS = {"search_knowledge", "find_product", "check_stock", "create_order_draft"}

HANDOFF = {
    "ru": "Передаю ваш вопрос менеджеру, он скоро ответит.",
    "tg": "Саволи шуморо ба менеҷер медиҳам, ӯ ба зудӣ ҷавоб медиҳад.",
    "en": "I'm passing your question to a manager, they'll reply soon.",
}
BLOCKED = {
    "ru": "Я могу помочь только с вопросами о магазине и заказах.",
    "tg": "Ман танҳо дар бораи мағоза ва фармоишҳо кӯмак карда метавонам.",
    "en": "I can only help with questions about the shop and orders.",
}


class State(MessagesState):
    language: str
    intent: str
    steps: int
    handoff_reason: str
    order: dict | None  # the draft waiting for, or past, human approval


class Route(BaseModel):
    """Which specialist handles the customer's latest message."""
    intent: Literal["support", "sales", "human"] = Field(description=(
        "support: shop info (delivery, payment, returns, hours, address, sizes chart, gift wrap) or small talk; "
        "sales: a product, its price, sizes, stock, or wanting to buy; "
        "human: asks for a person, complains, is angry, wholesale (10+ items), anything about an existing order"))


def detect_language(text: str) -> str:
    if re.search(r"[ӣҳҷқӯғ]", text, re.IGNORECASE):
        return "tg"
    if re.search(r"[а-яё]", text, re.IGNORECASE):
        return "ru"
    return "en"


STYLE = (
    "You work for Nilufar Store, a women's clothing shop in Dushanbe. Reply in the customer's language "
    "({lang}: ru Russian, tg Tajik, en English). One to three short sentences, friendly, plain. "
    "Use only facts from your tools. Never guess a price, size, stock or delivery cost: call a tool. "
    "If the tools don't have the answer, say a manager will reply. Never use long dashes."
)
SUPPORT_PROMPT = STYLE + " You answer questions about the shop. Always call search_knowledge first."
SALES_PROMPT = STYLE + (
    " You help customers choose and order. find_product gives the product_id; check_stock before promising "
    "a size. Only call create_order_draft when the customer gave product, size, quantity and city. "
    "A draft is not an order until the shop confirms it."
)


ORDER_NEWS = {
    "confirmed": " IMPORTANT: the shop just CONFIRMED order #{id}. Reply only with that news in one or two "
                 "sentences: thank the customer and say a manager will contact them about delivery.",
    "rejected": " IMPORTANT: the shop just REJECTED order #{id}. Reply only with that news in one or two "
                "sentences: apologise and say a manager will contact them. Do not call it done or ready.",
}


def _last_human(messages: list[BaseMessage]) -> int:
    return max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))


def _turn_evidence(messages: list[BaseMessage]) -> str:
    """Everything the tools returned since the customer's last message."""
    start = _last_human(messages)
    return "\n".join(str(m.content) for m in messages[start:] if isinstance(m, ToolMessage))


def build_graph(models: list[BaseChatModel], tools: list[BaseTool],
                checkpointer: BaseCheckpointSaver | None = None):
    by_name = {t.name: t for t in tools}
    support_tools = [by_name[n] for n in sorted(SUPPORT_TOOLS)]
    sales_tools = [by_name[n] for n in sorted(SALES_TOOLS)]
    set_status = by_name["set_order_status"]  # staff tool, never bound to a model

    router_llm = with_failover(models, schema=Route)
    support_llm = with_failover(models, support_tools)
    sales_llm = with_failover(models, sales_tools)

    async def guard_in(state: State) -> Command:
        msgs = state["messages"]
        human = msgs[-1]
        lang = detect_language(str(human.content))
        verdict = guardrails.check_input(str(human.content))
        update: dict[str, Any] = {"language": lang, "steps": 0, "handoff_reason": ""}
        if not verdict.ok:
            if verdict.reason == "prompt_injection":
                return Command(goto=END, update={**update, "messages": [AIMessage(BLOCKED[lang])]})
            return Command(goto="handoff", update={**update, "handoff_reason": verdict.reason})
        if verdict.text != human.content:  # card number redacted: replace the message in place, same id
            update["messages"] = [HumanMessage(verdict.text, id=human.id)]
        return Command(goto="router", update=update)

    async def router(state: State) -> Command:
        route: Route = await router_llm.ainvoke(
            [SystemMessage("Route the customer's latest message. Earlier messages are context.")]
            + state["messages"][-6:])
        if route.intent == "human":
            return Command(goto="handoff", update={"intent": "human", "handoff_reason": "asked_or_complaint"})
        return Command(goto=route.intent, update={"intent": route.intent})

    def specialist(name: str, prompt: str, llm):
        async def node(state: State) -> Command:
            if state.get("steps", 0) >= MAX_STEPS:
                return Command(goto="handoff", update={"handoff_reason": "max_steps"})
            system = prompt.format(lang=state["language"])
            update: dict[str, Any] = {"steps": state.get("steps", 0) + 1}
            order = state.get("order")
            if order and order.get("status") in ORDER_NEWS and not order.get("told"):
                # Say the outcome once, and only the outcome: the draft details are already in the chat.
                system += ORDER_NEWS[order["status"]].format(id=order["order_id"])
                update["order"] = {**order, "told": True}
            reply = await llm.ainvoke([SystemMessage(system)] + state["messages"])
            goto = f"{name}_tools" if reply.tool_calls else "guard_out"
            return Command(goto=goto, update={**update, "messages": [reply]})
        return node

    async def after_sales_tools(state: State) -> Command:
        last = state["messages"][-1]
        if isinstance(last, ToolMessage) and last.name == "create_order_draft":
            draft = _json(last.content)
            if draft and draft.get("status") == "draft":
                return Command(goto="approve", update={"order": draft})
        return Command(goto="sales")

    async def approve(state: State) -> Command:
        # The graph stops here and is saved by the checkpointer. A person resumes it with
        # Command(resume={"approved": True|False}); interrupt() then returns that value.
        decision = interrupt({"type": "order_approval", "order": state["order"]})
        status = "confirmed" if decision.get("approved") else "rejected"
        result = _json(await set_status.ainvoke({"order_id": state["order"]["order_id"], "status": status}))
        return Command(goto="sales", update={"order": result or {**state["order"], "status": status}})

    async def guard_out(state: State) -> Command:
        last = state["messages"][-1]
        verdict = guardrails.check_output(str(last.content), _turn_evidence(state["messages"]))
        if not verdict.ok:
            return Command(goto="handoff", update={"handoff_reason": verdict.reason})
        return Command(goto=END, update={"messages": [AIMessage(verdict.text, id=last.id)]})

    async def handoff(state: State) -> dict:
        return {"messages": [AIMessage(HANDOFF[state.get("language", "ru")])]}

    g = StateGraph(State)
    g.add_node("guard_in", guard_in, destinations=("router", "handoff", END))
    g.add_node("router", router, destinations=("support", "sales", "handoff"))
    g.add_node("support", specialist("support", SUPPORT_PROMPT, support_llm),
               destinations=("support_tools", "guard_out", "handoff"))
    g.add_node("sales", specialist("sales", SALES_PROMPT, sales_llm),
               destinations=("sales_tools", "guard_out", "handoff"))
    g.add_node("support_tools", ToolNode(support_tools, handle_tool_errors=True))
    g.add_node("sales_tools", ToolNode(sales_tools, handle_tool_errors=True))
    g.add_node("after_sales_tools", after_sales_tools, destinations=("approve", "sales"))
    g.add_node("approve", approve, destinations=("sales",))
    g.add_node("guard_out", guard_out, destinations=("handoff", END))
    g.add_node("handoff", handoff)
    g.add_edge(START, "guard_in")
    g.add_edge("support_tools", "support")
    g.add_edge("sales_tools", "after_sales_tools")
    g.add_edge("handoff", END)
    return g.compile(checkpointer=checkpointer)


def _json(content: Any) -> dict | None:
    """MCP tool results arrive as a JSON string or a list of content blocks; return the dict."""
    import json
    if isinstance(content, list):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
