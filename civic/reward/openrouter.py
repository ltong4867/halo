"""An async OpenRouter chat client pinned to one provider: bounded concurrency, a per-attempt deadline and jittered
retries, where a reply served by any other provider counts as a failed call."""

import asyncio
import json
import logging
import os
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Statuses worth a resend: rate limits and server-side faults. Any other error status is a request this client got
# wrong (key, model id, provider pin, parameters), and resending it would fail the same way.
_RETRYABLE_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
_ERROR_EXCERPT_CHARS = 300
_RATE_LIMITED = 429
_MAX_BACKOFF_SECONDS = 120.0


class ScorerCallError(RuntimeError):
    """A call that returned no usable reply: its retries ran out, or the request itself was refused."""


class ReplyFormatError(ValueError):
    """A reply the caller's parser cannot read; the call is retried like any failed attempt."""


class _RetryableCallError(RuntimeError):
    def __init__(self, message: str, *, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


@dataclass(frozen=True)
class ChatReply[T]:
    """The parsed reply and the provider that served it."""

    value: T
    provider: str


def provider_key(name: str) -> str:
    """The form a pinned slug and a reported provider name compare in: ``google-vertex`` and ``Google Vertex`` agree,
    and a slug's variant suffix (``deepinfra/fp8``) names its provider."""
    return re.sub(r"[^a-z0-9]", "", name.split("/", 1)[0].casefold())


def first_json_object(text: str) -> dict:
    """The first JSON object in ``text`` (a fenced block included); raises :class:`ReplyFormatError` on none."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ReplyFormatError(f"no JSON object in the reply: {text[:_ERROR_EXCERPT_CHARS]!r}")


class OpenRouterClient:
    """Chat completions from one exact ``model`` on one ``provider``. The key is read from ``api_key_env`` at
    construction and never logged. The HTTP client and the concurrency bound belong to the event loop that first uses
    them, and are rebuilt on another loop."""

    def __init__(
        self,
        model: str,
        provider: str,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        api_key_env: str = "OPENROUTER_API_KEY",
        max_concurrency: int = 32,
        request_timeout: float = 60.0,
        max_retries: int = 6,
        backoff_seconds: float = 1.0,
        rate_limit_backoff_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """``transport`` replaces the network (tests pass an ``httpx.MockTransport``)."""
        if not model or ":" in model or model.rsplit("/", 1)[-1].endswith("latest"):
            raise ValueError(
                f"model {model!r} is not an exact OpenRouter model id: a ':free' or other ':' variant and a 'latest' "
                "alias can route to another model or provider between calls. Name the exact id."
            )
        if not provider_key(provider):
            raise ValueError(f"provider {provider!r} names no OpenRouter provider slug")
        if (
            max_concurrency < 1
            or max_retries < 0
            or request_timeout <= 0
            or backoff_seconds < 0
            or rate_limit_backoff_seconds < 0
        ):
            raise ValueError(
                f"max_concurrency must be >= 1, max_retries >= 0, request_timeout > 0 and backoff_seconds >= 0; got "
                f"{max_concurrency}, {max_retries}, {request_timeout}, {backoff_seconds}"
            )
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"{api_key_env} is unset or empty: the scorer's OpenRouter calls need the key there")
        self.model = model
        self.provider = provider
        self.base_url = base_url
        # Any other base_url is the provider's own OpenAI-compatible endpoint: nothing to route or pin.
        self._routed = base_url == OPENROUTER_BASE_URL
        self.max_concurrency = max_concurrency
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._transport = transport
        self._loop: asyncio.AbstractEventLoop | None = None
        self._http: httpx.AsyncClient | None = None
        self._slots: asyncio.Semaphore | None = None

    async def chat[T](
        self, messages: Sequence[Mapping[str, str]], *, max_tokens: int, parse: Callable[[str], T]
    ) -> ChatReply[T]:
        """One temperature-0 completion parsed by ``parse``, which raises :class:`ReplyFormatError` on a reply it cannot
        read. Raises :class:`ScorerCallError` when the retries run out or the request is refused."""
        body = {"model": self.model, "messages": list(messages), "temperature": 0}
        if self._routed:
            body |= {
                "max_tokens": max_tokens,
                "provider": {"order": [self.provider], "allow_fallbacks": False, "require_parameters": True},
            }
        else:
            body["max_completion_tokens"] = max_tokens
        http, slots = self._session()
        failures: list[str] = []
        rate_limited = False
        for attempt in range(self.max_retries + 1):
            if attempt:
                base = self.rate_limit_backoff_seconds if rate_limited else self.backoff_seconds
                await asyncio.sleep(min(base * 2 ** (attempt - 1), _MAX_BACKOFF_SECONDS) * random.uniform(0.5, 1.5))
            try:
                # The deadline starts once a slot is held: queueing behind other calls is not this call's fault.
                async with slots:
                    response = await asyncio.wait_for(http.post("/chat/completions", json=body), self.request_timeout)
                text, provider = self._read_reply(response)
                return ChatReply(parse(text), provider)
            except (_RetryableCallError, ReplyFormatError, httpx.TransportError, TimeoutError) as error:
                rate_limited = isinstance(error, _RetryableCallError) and error.rate_limited
                failures.append(f"{type(error).__name__}: {error}")
                logger.warning(
                    "%s via %s: attempt %d/%d failed: %s",
                    self.model,
                    self.provider,
                    attempt + 1,
                    self.max_retries + 1,
                    failures[-1],
                )
        raise ScorerCallError(
            f"{self.model} via {self.provider}: no usable reply after {self.max_retries + 1} attempts; last: "
            f"{failures[-1]}"
        )

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
        self._loop = self._http = self._slots = None

    def _session(self) -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._http is None or self._slots is None:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                headers=self._headers,
                timeout=self.request_timeout,
                transport=self._transport,
            )
            self._slots = asyncio.Semaphore(self.max_concurrency)
            self._loop = loop
        return self._http, self._slots

    def _read_reply(self, response: httpx.Response) -> tuple[str, str]:
        """The reply text and its provider; raises :class:`_RetryableCallError` on a transient fault, and
        :class:`ScorerCallError` on a refused request."""
        excerpt = response.text[:_ERROR_EXCERPT_CHARS]
        if response.status_code != 200:
            if response.status_code in _RETRYABLE_STATUSES:
                raise _RetryableCallError(
                    f"HTTP {response.status_code}: {excerpt}", rate_limited=response.status_code == _RATE_LIMITED
                )
            raise ScorerCallError(
                f"{self.model} via {self.provider}: HTTP {response.status_code} refused the request: {excerpt}. "
                "Check the key, the model id and that the provider serves the model with these parameters."
            )
        try:
            payload = response.json()
        except json.JSONDecodeError as error:
            raise _RetryableCallError(f"a non-JSON body: {excerpt}") from error
        error = payload.get("error")
        if error is not None:
            # OpenRouter reports an upstream rate limit or outage inside a 200.
            code = error.get("code") if isinstance(error, dict) else None
            if code in _RETRYABLE_STATUSES:
                raise _RetryableCallError(f"provider error {code}: {excerpt}", rate_limited=code == _RATE_LIMITED)
            raise ScorerCallError(f"{self.model} via {self.provider}: error in the reply: {excerpt}")
        provider = payload.get("provider") if self._routed else self.provider
        if not isinstance(provider, str) or provider_key(provider) != provider_key(self.provider):
            raise _RetryableCallError(f"served by provider {provider!r}, not the pinned {self.provider!r}")
        try:
            choice = payload["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as missing:
            raise _RetryableCallError(f"a reply with no message content: {excerpt}") from missing
        if choice.get("error") is not None or choice.get("finish_reason") not in ("stop", None):
            raise _RetryableCallError(f"a choice that ended with {choice.get('finish_reason')!r}: {excerpt}")
        if not isinstance(text, str) or not text.strip():
            raise _RetryableCallError(f"an empty reply: {excerpt}")
        return text, provider
