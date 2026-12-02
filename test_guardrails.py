
import asyncio
import os

from guardrails import execute_tool, LOG_FILE


async def main():

    print("\nTEST 1: Read operation")

    result = await execute_tool(
        "check_ticket",
        {"ticket_id": "IT-1001"}
    )

    print("Result:", result)

    print("\nTEST 2: Write operation")

    result = await execute_tool(
        "create_ticket",
        {
            "employee_id": "EMP003",
            "issue": "Unable to connect to Wi-Fi",
            "priority": "high"
        }
    )

    print("Result:", result)

    print("\nTEST 3: Trajectory log")

    print("Log file exists:", os.path.exists(LOG_FILE))

    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, encoding="utf-8") as file:
            print(file.read())


if __name__ == "__main__":
    asyncio.run(main())
