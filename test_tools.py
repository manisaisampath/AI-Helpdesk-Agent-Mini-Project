
from tools import check_ticket, IT_TOOLS, TOOL_PERMISSIONS

print("Available IT tools:")

for tool in IT_TOOLS:
    print("-", tool.name)

print("\nTool permissions:")

for name, permission in TOOL_PERMISSIONS.items():
    print(name, ":", permission)

print("\nTesting ticket lookup:")

result = check_ticket.invoke({
    "ticket_id": "IT-1001"
})

print(result)
