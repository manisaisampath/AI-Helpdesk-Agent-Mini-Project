"""Official MCP 2.x stdio server exposing the helpdesk tools."""

import os
import sys
from typing import Literal

from mcp.server.mcpserver import MCPServer

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

mcp = MCPServer("helpdesk-mcp-server", debug=False)


@mcp.tool()
def check_ticket(ticket_id: str) -> dict:
    """Check the status and details of an existing IT support ticket."""
    from tools import check_ticket as tool

    return tool.func(ticket_id=ticket_id)


@mcp.tool()
def reset_password(employee_id: str) -> dict:
    """Submit a mock password reset request for an employee."""
    from tools import reset_password as tool

    return tool.func(employee_id=employee_id)


@mcp.tool()
def create_ticket(
    employee_id: str,
    issue: str,
    priority: Literal["low", "medium", "high"],
) -> dict:
    """Create a new mock IT support ticket."""
    from tools import create_ticket as tool

    return tool.func(
        employee_id=employee_id,
        issue=issue,
        priority=priority,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
