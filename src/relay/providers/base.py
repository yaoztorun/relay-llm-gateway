"""Provider contract: the interface, data types and errors shared by every adapter."""

from dataclasses import dataclass
from typing import Literal, Protocol

Role = Literal["system", "developer", "user", "assistant"]
FinishReason = Literal["stop", "length", "content_filter"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    """A completion request in provider-neutral form. ``model`` is the upstream model name."""

    model: str
    messages: tuple[Message, ...]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    user: str | None = None


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    content: str
    finish_reason: FinishReason
    usage: TokenUsage
    model: str


class Provider(Protocol):
    """An LLM backend. Implementations raise only ``ProviderError`` subclasses on failure."""

    @property
    def name(self) -> str: ...

    async def complete(self, request: ProviderRequest) -> ProviderResponse: ...


class ProviderError(Exception):
    """Base class for every failure a provider can report."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider


class ProviderTimeoutError(ProviderError):
    """The provider did not answer in time. The request may still have been processed."""

    def __init__(self, provider: str, message: str = "request timed out") -> None:
        super().__init__(provider, message)


class ProviderRateLimitError(ProviderError):
    """The provider rejected the request because of its own rate or quota limits."""

    def __init__(
        self,
        provider: str,
        message: str = "rate limited by provider",
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(provider, message)
        self.retry_after = retry_after


class ProviderUnavailableError(ProviderError):
    """The provider failed on its side: a connection error or a 5xx response."""

    def __init__(
        self,
        provider: str,
        message: str = "provider unavailable",
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(provider, message)
        self.status_code = status_code


class ProviderInvalidRequestError(ProviderError):
    """The provider rejected the request itself; sending it elsewhere would not help."""

    def __init__(self, provider: str, message: str = "request rejected as invalid") -> None:
        super().__init__(provider, message)


class ProviderAuthenticationError(ProviderError):
    """The provider rejected the gateway's own credentials."""

    def __init__(self, provider: str, message: str = "provider rejected credentials") -> None:
        super().__init__(provider, message)
