"""Tests for WebFetchTool (host allowlist, redirect blocking, HTML text extraction)."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import httpx

from aegis.executor import Executor
from aegis.memory import EventLog
from aegis.models import ToolCall, ToolOutcome
from aegis.tools import ToolRegistry
from aegis.tools.base import ToolContext
from aegis.tools.web import WebFetchTool


def _run_fetch(
    tmp_path: Path,
    url: str,
    *,
    allowed_hosts: list[str],
    handler: httpx.MockTransport | None = None,
) -> tuple[ToolOutcome, dict[str, object] | None, str | None]:
    events = EventLog(tmp_path / "aegis.db")
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    registry = ToolRegistry()
    registry.register(WebFetchTool(transport=handler))
    executor = Executor(registry, events)
    call = ToolCall(
        id="c1",
        task_id="t1",
        step_id="s1",
        tool_name="web_fetch",
        arguments={"url": url},
        requested_at=datetime.now(UTC),
    )
    try:
        ctx = ToolContext(task_id="t1", workspace=workspace, allowed_hosts=tuple(allowed_hosts))
        res = asyncio.run(executor.execute(call, ctx))
        return res.record.outcome, res.record.result, res.record.error
    finally:
        events.close()


def test_web_fetch_extracts_html_text(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><style>body{}</style></head>"
                "<body><h1>Docs</h1><p>Hello world</p></body></html>"
            ),
        )

    outcome, result, err = _run_fetch(
        tmp_path,
        "https://docs.example.com/guide",
        allowed_hosts=["docs.example.com"],
        handler=httpx.MockTransport(handler),
    )
    assert outcome is ToolOutcome.OK, err
    assert result is not None
    assert "Docs" in str(result["text"])
    assert "Hello world" in str(result["text"])
    assert "<style>" not in str(result["text"])


def test_web_fetch_blocks_disallowed_host(tmp_path: Path) -> None:
    outcome, _, _ = _run_fetch(
        tmp_path,
        "https://evil.example.com/secret",
        allowed_hosts=["docs.example.com"],
    )
    assert outcome is ToolOutcome.POLICY_VIOLATION


def test_web_fetch_blocks_redirect_to_disallowed_host(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})

    outcome, _, err = _run_fetch(
        tmp_path,
        "https://docs.example.com/redir",
        allowed_hosts=["docs.example.com"],
        handler=httpx.MockTransport(handler),
    )
    assert outcome is ToolOutcome.POLICY_VIOLATION
    assert "redirect blocked" in (err or "")
