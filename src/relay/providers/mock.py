"""Deterministic in-process provider for tests and offline development."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal, assert_never

from relay.providers.base import (
    FinishReason,
    ProviderAuthenticationError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequest,
    ProviderResponse,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
)

Fault = Literal["timeout", "rate_limited", "unavailable", "invalid_request", "authentication"]
Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class Succeed:
    """Answer successfully. ``content=None`` derives the reply from the request."""

    content: str | None = None
    latency: float = 0.0


@dataclass(frozen=True, slots=True)
class Fail:
    """Raise the error for ``fault`` after ``latency`` seconds."""

    fault: Fault
    latency: float = 0.0
    retry_after: float | None = None


Step = Succeed | Fail


class MockProvider:
    """Plays ``script`` one step per call, in call order, then repeats ``default`` forever.

    Tokens are simulated as whitespace-separated words, so usage is exact and predictable.
    Every request is kept in ``calls`` for assertions; pass ``record_calls=False`` in a
    long-running process, where that list would grow without bound and retain prompts.
    """

    def __init__(
        self,
        name: str,
        script: Sequence[Step] = (),
        *,
        default: Step | None = None,
        sleep: Sleep = asyncio.sleep,
        record_calls: bool = True,
    ) -> None:
        self._name = name
        self._script = tuple(script)
        self._default: Step = default if default is not None else Succeed()
        self._sleep = sleep
        self._record_calls = record_calls
        self._call_count = 0
        self.calls: list[ProviderRequest] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def call_count(self) -> int:
        return self._call_count

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        # Claim the step before the first await so concurrent calls map to steps in call order.
        position = self._call_count
        self._call_count += 1
        if self._record_calls:
            self.calls.append(request)
        step = self._script[position] if position < len(self._script) else self._default

        if step.latency > 0:
            await self._sleep(step.latency)
        if isinstance(step, Fail):
            raise self._error(step)
        return self._respond(request, step)

    def _respond(self, request: ProviderRequest, step: Succeed) -> ProviderResponse:
        content = step.content if step.content is not None else self._default_reply(request)
        words = content.split()
        finish_reason: FinishReason = "stop"
        if request.max_tokens is not None and len(words) > request.max_tokens:
            words = words[: request.max_tokens]
            content = " ".join(words)
            finish_reason = "length"

        prompt_tokens = sum(len(message.content.split()) for message in request.messages)
        return ProviderResponse(
            content=content,
            finish_reason=finish_reason,
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=len(words)),
            model=request.model,
        )

    def _default_reply(self, request: ProviderRequest) -> str:
        conversation = "\n".join(
            f"{message.role}:{message.content}" for message in request.messages
        )
        digest = hashlib.sha256(conversation.encode()).hexdigest()[:12]
        return f"Mock reply from {self._name} for conversation {digest}"

    def _error(self, step: Fail) -> ProviderError:
        match step.fault:
            case "timeout":
                return ProviderTimeoutError(self._name)
            case "rate_limited":
                return ProviderRateLimitError(self._name, retry_after=step.retry_after)
            case "unavailable":
                return ProviderUnavailableError(self._name, status_code=503)
            case "invalid_request":
                return ProviderInvalidRequestError(self._name)
            case "authentication":
                return ProviderAuthenticationError(self._name)
            case _:
                assert_never(step.fault)
