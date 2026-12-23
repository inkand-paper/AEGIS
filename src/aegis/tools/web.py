"""Host-allowlisted HTTP fetch tool for reading docs, APIs, and web pages without a browser."""

import html
import logging
import re
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from aegis.netpolicy import HostNotAllowed
from aegis.netpolicy import check_url as _check_url
from aegis.tools.base import PolicyError, Tool, ToolContext, ToolError

logger = logging.getLogger(__name__)

MAX_FETCH_BYTES = 262_144
MAX_TEXT_CHARS = 8000
MAX_REDIRECTS = 5
FETCH_TIMEOUT_S = 20.0

_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAGS = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES = re.compile(r"\n{3,}")


def _html_to_text(raw: str) -> str:
    cleaned = _SCRIPT_STYLE.sub(" ", raw)
    cleaned = re.sub(
        r"</?(p|div|li|br|tr|h[1-6]|pre|blockquote)\b[^>]*>", "\n", cleaned, flags=re.I
    )
    cleaned = _TAGS.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [_WHITESPACE.sub(" ", line).strip() for line in cleaned.splitlines()]
    return _NEWLINES.sub("\n\n", "\n".join(line for line in lines if line)).strip()


class WebFetchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=1, max_length=2000, description="HTTP or HTTPS URL on an allowed host."
    )


class WebFetchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    status_code: int
    content_type: str
    text: str
    truncated: bool


class WebFetchTool(Tool[WebFetchArgs, WebFetchResult]):
    name = "web_fetch"
    description = (
        "Fetch a web page, documentation page, or JSON endpoint over HTTP(S) from an allowed host "
        "and return its readable text. Requires --allow-host."
    )
    arg_model = WebFetchArgs
    result_model = WebFetchResult
    side_effects = "none"
    requires_network = True
    idempotent = True
    timeout_s = FETCH_TIMEOUT_S + 5.0

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport

    async def execute(self, args: WebFetchArgs, ctx: ToolContext) -> WebFetchResult:
        current = args.url.strip()
        try:
            _check_url(current, ctx.allowed_hosts)
        except HostNotAllowed as exc:
            raise PolicyError(str(exc)) from None

        client_kwargs: dict[str, Any] = {
            "follow_redirects": False,
            "timeout": FETCH_TIMEOUT_S,
            "headers": {"User-Agent": "AEGIS/0.2 (+https://github.com/inkand-paper/AEGIS)"},
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            response: httpx.Response | None = None
            for _ in range(MAX_REDIRECTS + 1):
                try:
                    response = await client.get(current)
                except httpx.HTTPError as exc:
                    raise ToolError(f"request failed: {type(exc).__name__}: {exc}") from None
                if response.is_redirect and (location := response.headers.get("location")):
                    next_url = str(response.url.join(location))
                    try:
                        _check_url(next_url, ctx.allowed_hosts)
                    except HostNotAllowed as exc:
                        raise PolicyError(f"redirect blocked: {exc}") from None
                    current = next_url
                    continue
                break
            else:
                raise ToolError(f"too many redirects (>{MAX_REDIRECTS})")

        assert response is not None
        raw_bytes = response.content[:MAX_FETCH_BYTES]
        charset = response.encoding or "utf-8"
        body = raw_bytes.decode(charset, errors="replace")
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        text = _html_to_text(body) if "html" in content_type else body.strip()
        truncated = len(response.content) > MAX_FETCH_BYTES or len(text) > MAX_TEXT_CHARS
        return WebFetchResult(
            url=str(response.url),
            status_code=response.status_code,
            content_type=content_type,
            text=text[:MAX_TEXT_CHARS],
            truncated=truncated,
        )
