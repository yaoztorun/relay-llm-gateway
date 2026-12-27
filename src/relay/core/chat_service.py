"""Chat completion use case, independent of HTTP and of any concrete provider."""

from dataclasses import dataclass

from relay.providers.base import Message, Provider, ProviderRequest, ProviderResponse


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """What a caller asked for. ``model`` is the client-facing alias, not an upstream name."""

    model: str
    messages: tuple[Message, ...]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    user: str | None = None


@dataclass(frozen=True, slots=True)
class ChatResult:
    provider: str
    response: ProviderResponse


class ChatService:
    """Sends a chat request to a provider.

    Every alias currently resolves to the single configured provider and upstream model.
    Provider errors and cancellation propagate unchanged.
    """

    def __init__(self, provider: Provider, upstream_model: str) -> None:
        self._provider = provider
        self._upstream_model = upstream_model

    async def complete(self, request: ChatRequest) -> ChatResult:
        response = await self._provider.complete(
            ProviderRequest(
                model=self._upstream_model,
                messages=request.messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stop=request.stop,
                user=request.user,
            )
        )
        return ChatResult(provider=self._provider.name, response=response)
