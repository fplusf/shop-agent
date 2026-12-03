"""HTTP API. Run:  uv run uvicorn shop_agent.api:app --port 8080   then open http://127.0.0.1:8080/docs

POST /chat                  customer message in, reply out (or a pending order approval)
POST /orders/{thread}/decide  a shop employee approves or rejects the pending draft
Conversation memory is per thread_id and survives restarts (SQLite checkpointer).
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from .agent import open_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string(os.getenv("CHECKPOINT_DB", "checkpoints.db")) as saver:
        async with open_agent(checkpointer=saver) as agent:
            app.state.agent = agent
            yield


app = FastAPI(title="shop-agent", version="0.1.0", lifespan=lifespan)


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100, examples=["ig-17841400000000000"])
    text: str = Field(min_length=1, max_length=4000, examples=["Сколько стоит пальто Milano?"])


class Decision(BaseModel):
    approved: bool


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(body: ChatIn) -> dict:
    return await app.state.agent.chat(body.thread_id, body.text)


@app.post("/orders/{thread_id}/decide")
async def decide(thread_id: str, body: Decision) -> dict:
    agent = app.state.agent
    snapshot = await agent.graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.interrupts:
        raise HTTPException(404, "no order is waiting for approval in this thread")
    return await agent.decide(thread_id, body.approved)
