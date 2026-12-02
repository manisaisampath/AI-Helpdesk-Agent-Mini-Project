"""Streamlit dashboard displaying measured Helpdesk Agent KPIs and optimizations."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
BENCHMARK_PATH = PROJECT_DIR / "eval_results" / "benchmark_results.json"
CI_EVAL_PATH = PROJECT_DIR / "eval_results" / "ci_eval_results.json"

st.set_page_config(
    page_title="Helpdesk AI Agent – Metrics Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("Helpdesk AI Agent – Performance & Observability Dashboard")
st.caption("Measured MCP agent evaluation, cost optimization, and latency optimization results")

benchmark_data = (
    json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    if BENCHMARK_PATH.exists()
    else None
)
ci_eval_data = (
    json.loads(CI_EVAL_PATH.read_text(encoding="utf-8"))
    if CI_EVAL_PATH.exists()
    else None
)

if benchmark_data is None and ci_eval_data is None:
    st.error(
        "No measured results found. Run `pytest tests/test_evaluation.py` and "
        "`python benchmark.py` first to generate actual metrics."
    )
    st.stop()

# Mandatory Top-Level KPIs
col1, col2, col3 = st.columns(3)

if ci_eval_data is not None:
    ci_rate = ci_eval_data["success_rate"] * 100.0
    ci_caption = f"CI Gate: {ci_eval_data['passed_scenarios']}/{ci_eval_data['total_scenarios']} passed (threshold {ci_eval_data['threshold']*100:.0f}%)"
else:
    ci_rate = (benchmark_data["optimized"]["success_rate"] * 100.0) if benchmark_data else 0.0
    ci_caption = "From live benchmark"

with col1:
    live_suffix = (
        f" | Live: {benchmark_data['optimized']['success_rate']*100:.1f}%"
        if benchmark_data
        else ""
    )
    st.metric(
        label="Success Rate",
        value=f"{ci_rate:.1f}%",
        delta=f"{ci_caption}{live_suffix}",
        delta_color="normal",
    )

with col2:
    if benchmark_data:
        opt_cost = benchmark_data["optimized"]["estimated_cost_per_task_usd"]
        cost_pct = benchmark_data["comparison"]["cost_reduction_pct"]
        st.metric(
            label="Estimated Cost per Task",
            value=f"${opt_cost:.6f}",
            delta=f"-{cost_pct:.1f}% vs baseline",
            delta_color="normal",
        )
    else:
        st.metric(label="Estimated Cost per Task", value="Run benchmark.py")

with col3:
    if benchmark_data:
        opt_p95 = benchmark_data["optimized"]["p95_latency_ms"]
        p95_pct = benchmark_data["comparison"]["p95_latency_improvement_pct"]
        st.metric(
            label="P95 Latency (Optimized)",
            value=f"{opt_p95:.1f} ms",
            delta=f"-{p95_pct:.1f}% vs baseline",
            delta_color="normal",
        )
    else:
        st.metric(label="P95 Latency", value="Run benchmark.py")

st.divider()

if benchmark_data:
    base = benchmark_data["baseline"]
    opt = benchmark_data["optimized"]
    comp = benchmark_data["comparison"]

    left, right = st.columns(2)

    with left:
        st.subheader("Cost Optimization (Before vs. After)")
        cost_df = pd.DataFrame(
            [
                {
                    "Metric": "Total Input Tokens",
                    "Baseline": base["total_input_tokens"],
                    "Optimized": opt["total_input_tokens"],
                    "Improvement": f"{comp['input_tokens_reduction_pct']:.2f}%",
                },
                {
                    "Metric": "Total Output Tokens",
                    "Baseline": base["total_output_tokens"],
                    "Optimized": opt["total_output_tokens"],
                    "Improvement": f"{comp['output_tokens_reduction_pct']:.2f}%",
                },
                {
                    "Metric": "Est. Cost / Task (USD)",
                    "Baseline": f"${base['estimated_cost_per_task_usd']:.6f}",
                    "Optimized": f"${opt['estimated_cost_per_task_usd']:.6f}",
                    "Improvement": f"{comp['cost_reduction_pct']:.2f}%",
                },
            ]
        )
        st.dataframe(cost_df, use_container_width=True, hide_index=True)
        token_chart = pd.DataFrame(
            {
                "Input Tokens": [base["total_input_tokens"], opt["total_input_tokens"]],
                "Output Tokens": [base["total_output_tokens"], opt["total_output_tokens"]],
            },
            index=["Baseline", "Optimized"],
        )
        st.bar_chart(token_chart)

    with right:
        st.subheader("Latency Optimization (Before vs. After)")
        lat_df = pd.DataFrame(
            [
                {
                    "Metric": "Average Latency (ms)",
                    "Baseline": base["avg_latency_ms"],
                    "Optimized": opt["avg_latency_ms"],
                    "Improvement": f"{comp['avg_latency_improvement_pct']:.2f}%",
                },
                {
                    "Metric": "P95 Latency (ms)",
                    "Baseline": base["p95_latency_ms"],
                    "Optimized": opt["p95_latency_ms"],
                    "Improvement": f"{comp['p95_latency_improvement_pct']:.2f}%",
                },
            ]
        )
        st.dataframe(lat_df, use_container_width=True, hide_index=True)
        lat_chart = pd.DataFrame(
            {
                "Average Latency (ms)": [base["avg_latency_ms"], opt["avg_latency_ms"]],
                "P95 Latency (ms)": [base["p95_latency_ms"], opt["p95_latency_ms"]],
            },
            index=["Baseline", "Optimized"],
        )
        st.bar_chart(lat_chart)

    st.caption(f"Model: `{benchmark_data['model']}` | {benchmark_data['pricing_note']}")

if ci_eval_data:
    st.subheader("Automated CI Evaluation Suite")
    eval_df = pd.DataFrame(ci_eval_data["scenarios"])
    eval_df["status"] = eval_df["passed"].map(lambda ok: "PASS" if ok else "FAIL")
    st.dataframe(eval_df[["name", "status"]], use_container_width=True, hide_index=True)
