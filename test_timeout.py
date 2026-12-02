import asyncio
import time
from langchain_core.tools import tool
from guardrails import execute_tool, TOOL_REGISTRY, reset_agent_steps
from tools import TOOL_PERMISSIONS


@tool
def slow_test_tool() -> str:
    """Simulate a slow IT API for timeout testing."""
    time.sleep(12)
    return "Tool finished"


TOOL_REGISTRY["slow_test_tool"] = slow_test_tool
TOOL_PERMISSIONS["slow_test_tool"] = "read"


async def main():
    reset_agent_steps()

    result = await execute_tool("slow_test_tool", {})
    print("\nTimeout test result:", result)


if __name__ == "__main__":
    asyncio.run(main())