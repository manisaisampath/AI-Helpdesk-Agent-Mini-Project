# Helpdesk AI Agent with MCP, Evaluation, and Observability

IT support helpdesk AI agent using LangChain, Groq (`openai/gpt-oss-120b`), FastMCP (`stdio`), OpenTelemetry local tracing (plus optional Langfuse), deterministic `pytest` CI evaluation, measured cost/latency optimizations, and a Streamlit metrics dashboard.

## Project Structure

```text
Day-14_Tool_Agent_Guardrails/
├── agent.py                     # Helpdesk agent with persistent MCP client & OTel tracing
├── mcp_server.py                # FastMCP server wrapping check_ticket, reset_password, create_ticket
├── mcp_client.py                # Persistent MCP stdio client session
├── tools.py                     # Existing Day 14 mock IT tools & permissions
├── guardrails.py                # Allow-list, Pydantic validation, write approvals, step limit, timeout
├── observability.py             # OpenTelemetry local JSONL tracer + secret redaction + optional Langfuse
├── evaluate_trajectories.py     # Day 16 trajectory evaluation & LLM judge script
├── benchmark.py                 # Live before-and-after cost & latency benchmark
├── dashboard.py                 # Streamlit dashboard (Success Rate, Cost/Task, P95 Latency)
├── tests/
│   └── test_evaluation.py       # Deterministic pytest CI evaluation suite with threshold gate
├── .github/workflows/ci.yml     # GitHub Actions CI workflow
├── OPTIMIZATION_REPORT.md       # Measured optimization report
├── .env.example                 # Environment variable template
└── requirements.txt
```

## Setup & Environment Variables

1. Activate the virtual environment and install dependencies:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your credentials (never commit `.env`):
   ```text
   GROQ_API_KEY=your_groq_api_key
   OTEL_TRACE_FILE=traces/otel_traces.jsonl
   # Optional Langfuse integration:
   LANGFUSE_PUBLIC_KEY=
   LANGFUSE_SECRET_KEY=
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```

## Usage

- **Run the Helpdesk Agent (MCP + Tracing):**
  ```powershell
  python agent.py
  ```
- **Run Deterministic Evaluation Suite (CI):**
  ```powershell
  pytest -v tests/test_evaluation.py
  ```
- **Run Live Before/After Cost & Latency Benchmark:**
  ```powershell
  python benchmark.py
  ```
- **Launch the Streamlit Dashboard:**
  ```powershell
  streamlit run dashboard.py
  ```
