"""MCP server: three non-RAG tools over stdio."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import FastMCP

from mcp_server.tools_data import read_kb_index, read_policies

mcp = FastMCP("enterprise-kb-tools")


@mcp.tool()
def list_indexed_documents() -> str:
    """列出当前知识库中已索引的文档元数据（文件名、分段数量等），不做向量检索。"""
    return json.dumps(read_kb_index(), ensure_ascii=False, indent=2)


@mcp.tool()
def get_policy_rules(policy_key: str) -> str:
    """读取结构化制度规则。policy_key 示例: leave, expense。"""
    policies = read_policies()
    key = policy_key.strip().lower()
    if key not in policies:
        return json.dumps(
            {"error": "unknown_policy_key", "available": list(policies.keys())},
            ensure_ascii=False,
            indent=2,
        )
    return json.dumps({key: policies[key]}, ensure_ascii=False, indent=2)


@mcp.tool()
def get_current_datetime(timezone: str = "Asia/Shanghai") -> str:
    """返回当前日期时间（ISO）与所选时区。"""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz)
    return json.dumps(
        {
            "timezone": timezone,
            "iso": now.isoformat(),
            "date": now.date().isoformat(),
        },
        ensure_ascii=False,
        indent=2,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
