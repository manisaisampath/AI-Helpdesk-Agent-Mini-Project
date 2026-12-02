"""OpenTelemetry local tracing with optional Langfuse integration."""

import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode

DEFAULT_TRACE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "traces",
    "otel_traces.jsonl",
)

SENSITIVE_KEY_PATTERNS = (
    "password",
    "secret",
    "api_key",
    "apikey",
    "token",
    "authorization",
    "credential",
    "private_key",
)

SECRET_VALUE_REGEXES = [
    re.compile(r"\bgsk_[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\b(?:pk|sk)_lf_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}\b", re.IGNORECASE),
]


def redact_sensitive_data(value: Any, key_hint: str = "") -> Any:
    """Recursively redact credentials, tokens, and sensitive fields from trace payloads."""
    lowered_key = key_hint.lower()
    if any(pattern in lowered_key for pattern in SENSITIVE_KEY_PATTERNS):
        return "[REDACTED]"

    if isinstance(value, dict):
        return {
            str(k): redact_sensitive_data(v, key_hint=str(k))
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [redact_sensitive_data(item, key_hint=key_hint) for item in value]

    if isinstance(value, str):
        sanitized = value
        for regex in SECRET_VALUE_REGEXES:
            sanitized = regex.sub("[REDACTED]", sanitized)
        return sanitized

    return value


def safe_json_dumps(value: Any) -> str:
    """Serialize redacted values cleanly for span attributes."""
    try:
        return json.dumps(redact_sensitive_data(value), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(redact_sensitive_data(str(value)))


class JsonlSpanExporter(SpanExporter):
    """Exports OpenTelemetry spans as JSON lines for local inspection and verification."""

    def __init__(self, file_path: str = DEFAULT_TRACE_FILE):
        self.file_path = file_path
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        with open(self.file_path, "a", encoding="utf-8") as handle:
            for span in spans:
                ctx = span.get_span_context()
                parent = span.parent
                start_ns = span.start_time or 0
                end_ns = span.end_time or start_ns
                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "trace_id": format(ctx.trace_id, "032x"),
                    "span_id": format(ctx.span_id, "016x"),
                    "parent_span_id": format(parent.span_id, "016x") if parent else None,
                    "name": span.name,
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                    "duration_ms": round((end_ns - start_ns) / 1_000_000, 3),
                    "status": span.status.status_code.name,
                    "status_description": span.status.description,
                    "attributes": dict(span.attributes or {}),
                    "events": [
                        {
                            "name": ev.name,
                            "timestamp_ns": ev.timestamp,
                            "attributes": dict(ev.attributes or {}),
                        }
                        for ev in (span.events or [])
                    ],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


_TRACER_INITIALIZED = False
_TRACE_FILE_PATH = DEFAULT_TRACE_FILE
_LANGFUSE_CLIENT: Any = None


def configure_tracing(trace_file: str | None = None) -> trace.Tracer:
    """Initialize OpenTelemetry local JSONL tracing and optional Langfuse client."""
    global _TRACER_INITIALIZED, _TRACE_FILE_PATH, _LANGFUSE_CLIENT

    resolved_path = trace_file or os.getenv("OTEL_TRACE_FILE") or DEFAULT_TRACE_FILE
    if not _TRACER_INITIALIZED:
        _TRACE_FILE_PATH = resolved_path
        resource = Resource.create({"service.name": "helpdesk-mcp-agent"})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(_TRACE_FILE_PATH)))
        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True

        # Optional Langfuse integration via environment variables.
        pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        if pk and sk:
            try:
                from langfuse import Langfuse

                kwargs: dict[str, Any] = {"public_key": pk, "secret_key": sk}
                host = os.getenv("LANGFUSE_HOST", "").strip()
                if host:
                    kwargs["host"] = host
                _LANGFUSE_CLIENT = Langfuse(**kwargs)
            except Exception:
                _LANGFUSE_CLIENT = None

    return trace.get_tracer("helpdesk.agent")


def get_trace_file_path() -> str:
    return _TRACE_FILE_PATH


def get_langfuse_client() -> Any:
    return _LANGFUSE_CLIENT


def flush_traces() -> None:
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()
    if _LANGFUSE_CLIENT is not None and hasattr(_LANGFUSE_CLIENT, "flush"):
        try:
            _LANGFUSE_CLIENT.flush()
        except Exception:
            pass


@contextmanager
def trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[trace.Span]:
    """Start an OpenTelemetry span, apply redacted attributes, and capture errors."""
    tracer = configure_tracing()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if isinstance(value, (bool, int, float)):
                    span.set_attribute(key, value)
                elif isinstance(value, str):
                    span.set_attribute(key, redact_sensitive_data(value, key_hint=key))
                else:
                    span.set_attribute(key, safe_json_dumps(value))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


def record_langfuse_trace(
    name: str,
    user_input: str,
    output: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Best-effort Langfuse trace emission when Langfuse env vars are configured."""
    if _LANGFUSE_CLIENT is None:
        return
    try:
        safe_meta = redact_sensitive_data(metadata or {})
        if hasattr(_LANGFUSE_CLIENT, "trace"):
            _LANGFUSE_CLIENT.trace(
                name=name,
                input=redact_sensitive_data(user_input),
                output=redact_sensitive_data(output),
                metadata=safe_meta,
            )
            _LANGFUSE_CLIENT.flush()
    except Exception:
        pass
