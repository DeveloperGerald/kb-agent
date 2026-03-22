"""JSON file paths shared by MCP tools."""

from __future__ import annotations

import json
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def read_kb_index() -> dict:
    p = project_root() / "data" / "kb_index.json"
    if not p.exists():
        return {"documents": [], "updated_at": None}
    return json.loads(p.read_text(encoding="utf-8"))


def read_policies() -> dict:
    p = project_root() / "data" / "policies.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))
