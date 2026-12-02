
# Tool-Using Agent with Guardrails

## Project Overview

This project implements an AI-powered IT support agent using Python, LangChain, and Groq. The agent uses mock IT tools to perform basic IT support operations with safety guardrails.

## Features

- Check IT ticket status and details.
- Reset employee passwords with user approval.
- Create IT support tickets with user approval.
- Validate tool inputs using Pydantic schemas.
- Enforce tool permissions (read and write).
- Apply a maximum execution limit of 5 tool attempts.
- Handle tool execution timeouts of 10 seconds.
- Record agent execution history in JSONL format.
- Handle ambiguous requests and missing information.
- Treat tool outputs as untrusted data to reduce prompt-injection risks.

## Technologies Used

- Python
- LangChain
- LangChain-Groq
- Groq API
- Pydantic
- asyncio
- python-dotenv

## Project Structure

```text
Day-14_Tool_Agent_Guardrails/
│
├── agent.py
├── tools.py
├── guardrails.py
├── test_tools.py
├── test_guardrails.py
├── test_step_limit.py
├── test_timeout.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── test_results/
│   └── test_results.txt
│
└── trajectory_logs/
    └── agent_trajectory.jsonl
```

## Mock IT Tools

Three mock IT tools are implemented:

1. **check_ticket** – Retrieves IT ticket information.
2. **reset_password** – Simulates an employee password reset.
3. **create_ticket** – Creates a mock IT support ticket.

All operations use sample in-memory data. No real company IT systems are accessed.

## Guardrails Implemented

### Permission Control
- `check_ticket` has read permission.
- `reset_password` has write permission.
- `create_ticket` has write permission.

### Human Approval
Write operations require explicit user approval before execution. If approval is denied, the operation is rejected.

### Step Limit
The maximum number of tool execution attempts is configured as 5. Additional attempts are rejected.

### Timeout
Tool execution has a configured timeout of 10 seconds.

### Trajectory Logging
Agent and tool execution events are recorded in:

`trajectory_logs/agent_trajectory.jsonl`

The logs include timestamps, tool requests, execution results, and approval decisions.

## Installation and Setup

Create and activate a Python virtual environment.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project folder and add your Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Do not upload or share the `.env` file.

## Run the Agent

Execute:

```bash
python agent.py
```

Enter an IT support request when prompted.

For write operations, respond to the approval prompt with `yes` or `no`.

## Testing

Run the test files using:

```bash
python test_tools.py
python test_guardrails.py
python test_step_limit.py
python test_timeout.py
```

Ten scenario tests were performed, covering:

1. Existing ticket lookup.
2. Nonexistent ticket lookup.
3. Password reset with approval.
4. Password reset with approval denied.
5. Ticket creation with approval.
6. Ticket creation with approval denied.
7. Ambiguous user request.
8. Prompt injection in tool output.
9. Missing employee ID.
10. Unsupported delete request.

Additional tests verified the step limit and timeout guardrails.

Test outcomes are recorded in `test_results/test_results.txt`.

## Submission Contents

Include:
- Python source files.
- `requirements.txt`.
- `README.md`.
- `test_results/`.
- `trajectory_logs/`.

Exclude:
- `.env`
- `venv/`
- `__pycache__/`
- `*.pyc`
