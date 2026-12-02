from unittest import result

from pydantic import ValidationError
import asyncio
import json
import os
from datetime import datetime, timezone
from pydantic import BaseModel, ValidationError
from tools import IT_TOOLS, TOOL_PERMISSIONS



TOOL_REGISTRY = {
    tool.name: tool for tool in IT_TOOLS
}
# Pydantic output validation schemas

class CheckTicketOutput(BaseModel):
    success: bool
    ticket_id: str | None = None
    details: dict | None = None
    message: str | None = None


class ResetPasswordOutput(BaseModel):
    success: bool
    employee_id: str | None = None
    message: str | None = None


class CreateTicketOutput(BaseModel):
    success: bool
    ticket_id: str | None = None
    message: str | None = None


OUTPUT_SCHEMAS = {
    "check_ticket": CheckTicketOutput,
    "reset_password": ResetPasswordOutput,
    "create_ticket": CreateTicketOutput
}
ALLOWED_TOOLS = {
    "check_ticket",
    "reset_password",
    "create_ticket"
}



MAX_STEPS = 5
TOOL_TIMEOUT_SECONDS = 10


step_count = 0


os.makedirs("trajectory_logs", exist_ok=True)

LOG_FILE = "trajectory_logs/agent_trajectory.jsonl"



def log_event(event_type: str, details: dict):

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        "details": details
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")



async def execute_tool(tool_name: str, arguments: dict):

    global step_count

    
    if step_count >= MAX_STEPS:
        result = {
            "success": False,
            "message": "Maximum agent step limit reached"
        }

        log_event("step_limit_rejected", {
            "tool": tool_name
        })

        return result

    step_count += 1

    log_event("tool_requested", {
        "step": step_count,
        "tool": tool_name,
        "arguments": arguments
    })

   
    if tool_name not in TOOL_REGISTRY or tool_name not in ALLOWED_TOOLS:
        result = {
            "success": False,
            "message": "Tool not found or not allowed"
        }

        log_event("tool_rejected", {
            "tool": tool_name
        })

        return result
    # Validate tool arguments using the tool's Pydantic schema
    try:
        validated_arguments = (
            TOOL_REGISTRY[tool_name]
            .args_schema(**arguments)
        )

        arguments = validated_arguments.model_dump()

    except (ValidationError, TypeError) as error:

        result = {
            "success": False,
            "message": "Invalid tool arguments"
        }

        log_event("invalid_tool_arguments", {
            "tool": tool_name,
            "error": str(error)
        })

        return result

    permission = TOOL_PERMISSIONS[tool_name]


    if permission == "write":

        print("\n========== APPROVAL REQUIRED ==========")
        print("Tool:", tool_name)
        print("Arguments:", arguments)

        approval = input(
            "Approve this write action? (yes/no): "
        ).strip().lower()

        if approval != "yes":

            result = {
                "success": False,
                "message": "Write action rejected by human"
            }

            log_event("approval_denied", {
                "tool": tool_name
            })

            return result

        log_event("approval_granted", {
            "tool": tool_name
        })

    
    try:

        result = await asyncio.wait_for(
    asyncio.to_thread(
        TOOL_REGISTRY[tool_name].invoke,
        arguments
    ),
    timeout=TOOL_TIMEOUT_SECONDS
    )

# Validate tool output
        try:
            output_schema = OUTPUT_SCHEMAS[tool_name]
            validated_output = output_schema.model_validate(result)
            result = validated_output.model_dump()

        except (ValidationError, ValueError, TypeError) as error:

            result = {
        "success": False,
        "message": "Tool output validation failed"
        }

            log_event("output_validation_failed", {
        "tool": tool_name,
        "error": str(error)
        })

        log_event("tool_completed", {
    "tool": tool_name,
    "result": result
})

        return result

        log_event("tool_completed", {
            "tool": tool_name,
            "result": result
        })

        return result

    except asyncio.TimeoutError:

        result = {
            "success": False,
            "message": "Tool execution timed out"
        }

        log_event("tool_timeout", {
            "tool": tool_name
        })

        return result

    except Exception as error:

        result = {
            "success": False,
            "message": "Tool execution failed"
        }

        log_event("tool_error", {
            "tool": tool_name,
            "error": str(error)
        })

        return result
def reset_agent_steps():
    global step_count
    step_count = 0