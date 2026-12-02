# Helpdesk Agent Optimization Report

## Project Overview

This project combines a secure helpdesk agent, MCP tool access, OpenTelemetry tracing, pytest evaluation, and measured optimization benchmarks.

## Cost Optimization

**Optimization:** Replaced the verbose baseline system prompt with a concise prompt that preserves the required security rules and response constraints.

**Baseline (8 identical scenarios):**
- Input tokens: 9,448
- Output tokens: 1,865
- Estimated cost per task: $0.00031702 USD

**Optimized:**
- Input tokens: 6,456
- Output tokens: 1,227
- Estimated cost per task: $0.00021307 USD

**Measured savings:**
- Input token reduction: 31.67%
- Output token reduction: 34.21%
- Cost reduction: 32.79%

Costs are estimated using published Groq pricing for `openai/gpt-oss-120b`: $0.15 per 1M input tokens and $0.60 per 1M output tokens.

## Latency Optimization

**Optimization:** Reused one persistent MCP session across the scenario suite instead of creating an ephemeral MCP session for every scenario. The optimized mode also executes independent read-only tool calls in parallel.

**Baseline (ephemeral MCP sessions):**
- Average latency: 8,209.47 ms
- P95 latency: 12,161.80 ms
- Success rate: 62.5%

**Optimized (persistent MCP and parallel reads):**
- Average latency: 2,156.13 ms
- P95 latency: 2,971.14 ms
- Success rate: 100.0%

**Measured improvement:**
- Average latency improvement: 73.74%
- P95 latency improvement: 75.57%

## Measurement Methodology

The benchmark ran the same eight scenarios against both modes using live Groq responses and actual MCP tool calls. Token counts came from the model response usage metadata. Latency was measured with `time.perf_counter()` for each complete agent task. P95 was calculated as the nearest-rank 95th percentile.

The benchmark output is stored in `eval_results/benchmark_results.json`. The deterministic pytest gate stored 8/8 passing scenarios in `eval_results/ci_eval_results.json`.

## Limitations

- Estimated cost is based on Groq published prices, not a provider invoice.
- Live latency varies by network and provider load.
- The benchmark contains one measured run of eight scenarios per mode.
