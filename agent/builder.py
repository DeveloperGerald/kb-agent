"""Build LangGraph ReAct agent: MCP tools + RAG tool + Skill system prompt."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from app.config import project_root, settings
from rag.store import get_vectorstore


def load_skill_text() -> str:
    path = project_root() / "skills" / "enterprise_kb.md"
    return path.read_text(encoding="utf-8")


@tool
def search_knowledge_base(query: str) -> str:
    """从企业知识库中检索与问题相关的文本片段（向量检索）。用于制度背景、说明、案例。"""
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=4)
    if not docs:
        return "（知识库中未找到相关片段；请先执行 POST /ingest 入库。）"
    parts: list[str] = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "?")
        parts.append(f"[{i}] 来源: {src}\n{d.page_content}")
    return "\n\n".join(parts)


async def build_graph():
    if not settings.openai_api_key.strip():
        raise ValueError(
            "缺少 OPENAI_API_KEY（或 .env 中的 openai_api_key）。"
            "DeepSeek 等兼容服务请填对应 key，并可用 openai_base_url / chat_model 覆盖。"
        )
    llm = ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.2,
    )
    root = project_root()
    mcp_client = MultiServerMCPClient(
        {
            "kb": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "mcp_server"],
                "cwd": str(root),
            }
        }
    )
    mcp_tools = await mcp_client.get_tools()
    tools = [*mcp_tools, search_knowledge_base]
    prompt = load_skill_text()
    return create_react_agent(llm, tools, prompt=prompt)
