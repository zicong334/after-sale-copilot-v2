"""Read-only MCP stdio server exposing Copilot v2 order, policy, and rule tools."""
from __future__ import annotations

from app.mcp.server import build_mcp_server

__all__ = ["build_mcp_server"]
