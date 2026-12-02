import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Awaitable, Callable

from pydantic import BaseModel, ValidationError

from observability import redact_sensitive_data, trace_span
from tools import IT_TOOLS, TOOL_PERMISSIONS

TOOL_REGISTRY = {tool.name: tool for tool in IT_TOOLS}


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
    "create_ticket": CreateTicketOutput,
}

ALLOWED_TOOLS = {
    "check_ticket",
    "reset_password",
    "create_ticket",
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
        "details": redact_sensitive_data(details),
    }
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


async def _default_tool_executor(tool_name: str, arguments: dict):
    return await asyncio.to_thread(TOOL_REGISTRY[tool_name].invoke, arguments)


async def execute_tool(
    tool_name: str,
    arguments: dict,
    tool_executor: Callable[[str, dict], Awaitable[dict]] | None = None,
    approval_callback: Callable[[str, dict], str] | None = None,
    timeout_seconds: float | None = None,
):
    global step_count

    effective_timeout = (
        TOOL_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    )

    with trace_span(
        "guardrails.execute_tool",
        {
            "tool.name": tool_name,
            "tool.arguments": arguments,
        },
    ) as span:
        if step_count >= MAX_STEPS:
            result = {
                "success": False,
                "message": "Maximum agent step limit reached",
            }
            span.set_attribute("tool.blocked_reason", "max_steps_reached")
            span.set_attribute("tool.success", False)
            log_event("step_limit_rejected", {"tool": tool_name})
            return result

        step_count += 1
        span.set_attribute("tool.step", step_count)

        log_event(
            "tool_requested",
            {
                "step": step_count,
                "tool": tool_name,
                "arguments": arguments,
            },
        )

        if tool_name not in TOOL_REGISTRY or tool_name not in ALLOWED_TOOLS:
            result = {
                "success": False,
                "message": "Tool not found or not allowed",
            }
            span.set_attribute("tool.blocked_reason", "not_allowed")
            span.set_attribute("tool.success", False)
            log_event("tool_rejected", {"tool": tool_name})
            return result

        # Validate tool arguments using the tool's Pydantic schema
        try:
            validated_arguments = TOOL_REGISTRY[tool_name].args_schema(**arguments)
            arguments = validated_arguments.model_dump()
        except (ValidationError, TypeError) as error:
            result = {
                "success": False,
                "message": "Invalid tool arguments",
            }
            span.set_attribute("tool.blocked_reason", "invalid_arguments")
            span.set_attribute("tool.error", str(error))
            span.set_attribute("tool.success", False)
            log_event(
                "invalid_tool_arguments",
                {"tool": tool_name, "error": str(error)},
            )
            return result

        permission = TOOL_PERMISSIONS[tool_name]
        span.set_attribute("tool.permission", permission)

        if permission == "write":
            span.set_attribute("tool.approval_required", True)
            if approval_callback is not None:
                approval = approval_callback(tool_name, arguments).strip().lower()
            else:
                print("\n========== APPROVAL REQUIRED ==========")
                print("Tool:", tool_name)
                print("Arguments:", arguments)
                approval = input("Approve this write action? (yes/no): ").strip().lower()

            if approval != "yes":
                result = {
                    "success": False,
                    "message": "Write action rejected by human",
                }
                span.set_attribute("tool.approval_granted", False)
                span.set_attribute("tool.success", False)
                log_event("approval_denied", {"tool": tool_name})
                return result

            span.set_attribute("tool.approval_granted", True)
            log_event("approval_granted", {"tool": tool_name})
        else:
            span.set_attribute("tool.approval_required", False)

        executor = tool_executor or _default_tool_executor

        try:
            raw_result = await asyncio.wait_for(
                executor(tool_name, arguments),
                timeout=effective_timeout,
            )

            # Validate tool output when an output schema is registered
            output_schema = OUTPUT_SCHEMAS.get(tool_name)
            if output_schema is not None:
                try:
                    validated_output = output_schema.model_validate(raw_result)
                    result = validated_output.model_dump()
                except (ValidationError, ValueError, TypeError) as error:
                    result = {
                        "success": False,
                        "message": "Tool output validation failed",
                    }
                    span.set_attribute("tool.error", str(error))
                    log_event(
                        "output_validation_failed",
                        {"tool": tool_name, "error": str(error)},
                    )
            else:
                result = raw_result

            span.set_attribute("tool.success", bool(result.get("success", True)))
            span.set_attribute(
                "tool.result",
                json.dumps(redact_sensitive_data(result), ensure_ascii=False),
            )
            log_event(
                "tool_completed",
                {"tool": tool_name, "result": result},
            )
            return result

        except asyncio.TimeoutError:
            result = {
                "success": False,
                "message": "Tool execution timed out",
            }
            span.set_attribute("tool.timeout", True)
            span.set_attribute("tool.success", False)
            log_event("tool_timeout", {"tool": tool_name})
            return result

        except Exception as error:
            result = {
                "success": False,
                "message": "Tool execution failed",
            }
            span.set_attribute("tool.error", str(error))
            span.set_attribute("tool.success", False)
            log_event(
                "tool_error",
                {"tool": tool_name, "error": str(error)},
            )
            return result


def reset_agent_steps():
    global step_count
    step_count = 0
