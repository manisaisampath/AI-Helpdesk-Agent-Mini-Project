"""MCP stdio client with persistent session support and connection timeouts."""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DEFAULT_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "mcp_server.py",
)
DEFAULT_CONNECT_TIMEOUT = 30.0


def _parse_call_tool_result(result: Any) -> dict[str, Any]:
    """Convert an MCP CallToolResult into a Python dictionary."""
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if structured and isinstance(structured, dict):
        if "result" in structured and isinstance(structured["result"], dict):
            return structured["result"]
        if "success" in structured:
            return structured

    texts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            texts.append(text)

    combined = "\n".join(texts).strip()
    is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
    if is_error:
        return {
            "success": False,
            "message": combined or "MCP tool returned an error",
        }

    if combined:
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict):
                return parsed
            return {"success": True, "result": parsed}
        except json.JSONDecodeError:
            return {"success": True, "message": combined}

    return {"success": False, "message": "Empty response from MCP tool"}


class MCPHelpdeskClient:
    """Persistent MCP stdio client session for discovering and calling tools."""

    def __init__(
        self,
        server_path: str = DEFAULT_SERVER_PATH,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ):
        self.server_path = server_path
        self.connect_timeout = connect_timeout
        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.discovered_tools: list[Any] = []

    async def __aenter__(self) -> "MCPHelpdeskClient":
        self._exit_stack = AsyncExitStack()
        try:
            server_params = StdioServerParameters(
                command=sys.executable,
                args=[self.server_path],
                env=dict(os.environ),
            )
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            self.session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await asyncio.wait_for(
                self.session.initialize(),
                timeout=self.connect_timeout,
            )
            await asyncio.wait_for(
                self.refresh_tools(),
                timeout=self.connect_timeout,
            )
            return self
        except Exception:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self._exit_stack = None
        self.session = None

    async def refresh_tools(self) -> list[Any]:
        if self.session is None:
            raise RuntimeError("MCP session is not connected")
        response = await self.session.list_tools()
        self.discovered_tools = list(response.tools)
        return self.discovered_tools

    def get_tool_names(self) -> list[str]:
        return [tool.name for tool in self.discovered_tools]

    def get_langchain_tools(
        self, allowed_tools: set[str] | None = None
    ) -> list[dict[str, Any]]:
        """Convert discovered MCP tools into OpenAI/LangChain tool schemas."""
        schemas: list[dict[str, Any]] = []
        for tool in self.discovered_tools:
            if allowed_tools is not None and tool.name not in allowed_tools:
                continue
            raw_schema = (
                getattr(tool, "input_schema", None)
                or getattr(tool, "inputSchema", None)
                or {"type": "object", "properties": {}}
            )
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or f"MCP tool {tool.name}",
                        "parameters": dict(raw_schema),
                    },
                }
            )
        return schemas

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Invoke an MCP tool over the active persistent session."""
        if self.session is None:
            raise RuntimeError("MCP session is not connected")
        result = await self.session.call_tool(tool_name, arguments=arguments)
        return _parse_call_tool_result(result)


async def call_tool_ephemeral(
    tool_name: str,
    arguments: dict[str, Any],
    server_path: str = DEFAULT_SERVER_PATH,
) -> dict[str, Any]:
    """Open a fresh MCP session for a single tool call (used for baseline benchmarking)."""
    async with MCPHelpdeskClient(server_path=server_path) as client:
        return await client.call_tool(tool_name, arguments)
