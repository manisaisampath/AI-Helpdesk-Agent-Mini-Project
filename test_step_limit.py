import asyncio
from guardrails import execute_tool, reset_agent_steps, MAX_STEPS


async def main():
    reset_agent_steps()

    for attempt in range(1, MAX_STEPS + 2):
        print(f"\nAttempt {attempt}")

        result = await execute_tool(
            "check_ticket",
            {"ticket_id": "IT-1001"}
        )

        print(result)


if __name__ == "__main__":
    asyncio.run(main())