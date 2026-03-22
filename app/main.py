"""FastAPI: /health, /ingest, /chat."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from agent.builder import build_graph
from rag.ingest import ingest_kb


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    thread_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = None
    yield


app = FastAPI(title="Enterprise KB Agent", lifespan=lifespan)


async def get_graph():
    if app.state.graph is None:
        app.state.graph = await build_graph()
    return app.state.graph


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest() -> dict[str, Any]:
    try:
        return ingest_kb()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:
    try:
        graph = await get_graph()
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=body.message)]},
            config={"configurable": {"thread_id": body.thread_id}},
        )
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    messages = result.get("messages", [])
    last: Optional[AIMessage] = None
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            last = m
            break
    if last is None:
        raise HTTPException(status_code=500, detail="no assistant message")
    content = last.content
    if isinstance(content, list):
        answer = "".join(
            str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
        )
    else:
        answer = str(content)
    return ChatResponse(answer=answer, thread_id=body.thread_id)
