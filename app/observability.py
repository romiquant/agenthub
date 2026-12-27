"""Observability: OpenTelemetry GenAI spans exported to Langfuse.

Instrumentation follows the OpenTelemetry GenAI semantic conventions
(``gen_ai.*`` attribute names, ``invoke_agent`` / ``chat`` /
``execute_tool`` operations) so the backend stays replaceable: spans go
out over OTLP/HTTP to Langfuse today, any OTLP backend tomorrow, with
no code change. Business correlation attributes live under
``agenthub.*`` (task_id, tenant_id, skill, plan_version, turn).

Degradation mirrors the atlas agent: missing keys, a missing optional
dependency, or a construction failure disables tracing with a warning
and never affects the main flow. Prompt/response content is not
captured unless OBSERVABILITY_CAPTURE_CONTENT is explicitly on.

The tool ledger and task checkpoints remain the audit source of truth;
traces are for looking and debugging, they may be sampled or dropped.
"""

import base64
import logging
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger("agenthub.observability")

_provider: Any = None
_tracer: Any = None
_capture_content = False
_enabled = False


class _NoopSpan:
    """Span stand-in when tracing is disabled; accepts every call."""

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_status_error(self, description: str = "") -> None:
        pass

    def record_exception(self, exc: BaseException) -> None:
        pass


class _Span:
    def __init__(self, span: Any):
        self._span = span

    def set_attribute(self, key: str, value: Any) -> None:
        if value is None:
            return
        try:
            self._span.set_attribute(key, value)
        except Exception:
            pass

    def set_status_error(self, description: str = "") -> None:
        try:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_status(Status(StatusCode.ERROR, description or None))
        except Exception:
            pass

    def record_exception(self, exc: BaseException) -> None:
        try:
            self._span.record_exception(exc)
        except Exception:
            pass


def capture_content() -> bool:
    return _capture_content


def tracing_enabled() -> bool:
    return _enabled


def _langfuse_endpoint(host: str) -> str:
    host = host.rstrip("/")
    if host.endswith("/api/public/otel"):
        return host + "/v1/traces"
    if host.endswith("/v1/traces"):
        return host
    return host + "/api/public/otel/v1/traces"


def init_observability(settings: Any = None, *, exporter: Any = None) -> bool:
    """Initialize tracing from settings. Returns True when enabled.

    ``exporter`` is injectable for tests (in-memory exporter). Any
    failure disables tracing with a warning; callers never need to
    handle observability errors.
    """
    global _provider, _tracer, _capture_content, _enabled
    shutdown_observability()
    _capture_content = bool(
        getattr(settings, "observability_capture_content", False)
    )
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            SimpleSpanProcessor,
        )
    except ImportError:
        logger.warning(
            "opentelemetry not installed; tracing disabled "
            "(install the observability extra to enable)"
        )
        return False

    environment = (
        getattr(settings, "langfuse_environment", "")
        or getattr(settings, "environment", "")
        or "development"
    )
    resource = Resource.create(
        {
            "service.name": "agenthub",
            "deployment.environment.name": environment,
        }
    )
    provider = TracerProvider(resource=resource)
    try:
        if exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        else:
            host = getattr(settings, "langfuse_host", "") or ""
            public_key = getattr(settings, "langfuse_public_key", "") or ""
            secret_key = getattr(settings, "langfuse_secret_key", "") or ""
            if not (host and public_key and secret_key):
                logger.warning(
                    "Langfuse not configured (LANGFUSE_HOST / "
                    "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY); "
                    "tracing disabled"
                )
                return False
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            auth = base64.b64encode(
                f"{public_key}:{secret_key}".encode()
            ).decode()
            otlp = OTLPSpanExporter(
                endpoint=_langfuse_endpoint(host),
                headers={"Authorization": f"Basic {auth}"},
            )
            provider.add_span_processor(BatchSpanProcessor(otlp))
    except Exception:
        logger.warning(
            "observability initialization failed; tracing disabled",
            exc_info=True,
        )
        return False
    _provider = provider
    _tracer = provider.get_tracer("agenthub")
    _enabled = True
    logger.info("observability tracing enabled (environment=%s)", environment)
    return True


def shutdown_observability() -> None:
    """Flush pending spans and disable tracing. Safe to call repeatedly."""
    global _provider, _tracer, _enabled
    provider, _provider, _tracer, _enabled = _provider, None, None, False
    if provider is not None:
        try:
            provider.force_flush()
            provider.shutdown()
        except Exception:
            logger.warning("observability flush failed", exc_info=True)


@contextmanager
def span(
    name: str, attributes: dict[str, Any] | None = None
) -> Iterator[Any]:
    """Start a span; a no-op when tracing is disabled.

    Exceptions propagate to the caller unchanged after being recorded.
    """
    if _tracer is None:
        yield _NoopSpan()
        return
    attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    with _tracer.start_as_current_span(name, attributes=attrs) as raw:
        wrapped = _Span(raw)
        try:
            yield wrapped
        except BaseException as exc:
            wrapped.record_exception(exc)
            wrapped.set_status_error(type(exc).__name__)
            raise
