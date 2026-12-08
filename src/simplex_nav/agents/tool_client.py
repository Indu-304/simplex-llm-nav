"""Tool clients: direct in-process calls, or real MCP over an in-memory transport."""

from __future__ import annotations

import json
from typing import Protocol

from simplex_nav.tools import ALL_TOOLS, RobotTools, error


class ToolClient(Protocol):
    def call(self, name: str, args: dict | None = None) -> dict: ...


class DirectToolClient:
    """Calls the same tool functions the MCP server exposes, without the protocol layer."""

    def __init__(self, tools: RobotTools) -> None:
        self.tools = tools

    def call(self, name: str, args: dict | None = None) -> dict:
        return self.tools.call(name, args)


class InMemoryMcpClient:
    """Synchronous wrapper around an MCP client connected in-process to an MCPServer.

    Use as a context manager. Exercises the full MCP protocol (schemas, validation,
    serialisation) without spawning a subprocess.
    """

    def __init__(self, server) -> None:
        self._server = server

    def __enter__(self) -> InMemoryMcpClient:
        from anyio.from_thread import start_blocking_portal
        from mcp import Client

        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._client_cm = self._portal.wrap_async_context_manager(Client(self._server))
        self.client = self._client_cm.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        # Always shut down cleanly; forwarding the exception into the portal hangs on exit.
        try:
            self._client_cm.__exit__(None, None, None)
        finally:
            self._portal_cm.__exit__(None, None, None)

    def list_tools(self) -> list:
        return self._portal.call(self.client.list_tools).tools

    def read_resource(self, uri: str) -> str:
        res = self._portal.call(self.client.read_resource, uri)
        return res.contents[0].text

    def call(self, name: str, args: dict | None = None) -> dict:
        if name not in ALL_TOOLS:
            return error("UNKNOWN_TOOL", f"unknown tool {name!r}", valid=list(ALL_TOOLS))
        res = self._portal.call(self.client.call_tool, name, args or {})
        text = "".join(getattr(c, "text", "") for c in res.content)
        if res.is_error:
            return error("INVALID_ARGUMENTS", text[:500])
        structured = res.structured_content
        if isinstance(structured, dict) and "ok" in structured:
            return structured
        if isinstance(structured, dict) and isinstance(structured.get("result"), dict):
            return structured["result"]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return error("TOOL_ERROR", f"non-JSON tool output: {text[:200]}")
