import asyncio

import pytest

from relay.core.chat_service import ChatRequest, ChatService
from relay.providers.base import (
    Message,
    ProviderAuthenticationError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequest,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
)
from relay.providers.mock import Fail, Fault, MockProvider, Succeed

MESSAGES = (Message(role="system", content="Be brief"), Message(role="user", content="Hello there"))


async def test_alias_is_replaced_by_the_upstream_model() -> None:
    provider = MockProvider("mock")
    service = ChatService(provider, upstream_model="upstream-large")

    result = await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))

    assert provider.calls[0].model == "upstream-large"
    assert result.response.model == "upstream-large"


async def test_every_request_field_reaches_the_provider() -> None:
    provider = MockProvider("mock")
    service = ChatService(provider, upstream_model="upstream-large")
    request = ChatRequest(
        model="client-alias",
        messages=MESSAGES,
        max_tokens=7,
        temperature=0.5,
        top_p=0.9,
        stop=("END", "STOP"),
        user="user-1",
    )

    await service.complete(request)

    assert provider.calls == [
        ProviderRequest(
            model="upstream-large",
            messages=MESSAGES,
            max_tokens=7,
            temperature=0.5,
            top_p=0.9,
            stop=("END", "STOP"),
            user="user-1",
        )
    ]


async def test_optional_fields_default_to_unset() -> None:
    provider = MockProvider("mock")
    service = ChatService(provider, upstream_model="upstream-large")

    await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))

    assert provider.calls == [ProviderRequest(model="upstream-large", messages=MESSAGES)]


async def test_result_names_the_provider_and_carries_its_response() -> None:
    provider = MockProvider("mock-a", [Succeed("one two three")])
    service = ChatService(provider, upstream_model="upstream-large")

    result = await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))

    assert result.provider == "mock-a"
    assert result.response.content == "one two three"
    assert result.response.finish_reason == "stop"
    assert result.response.usage == TokenUsage(prompt_tokens=4, completion_tokens=3)


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("timeout", ProviderTimeoutError),
        ("rate_limited", ProviderRateLimitError),
        ("unavailable", ProviderUnavailableError),
        ("invalid_request", ProviderInvalidRequestError),
        ("authentication", ProviderAuthenticationError),
    ],
)
async def test_provider_errors_propagate_unchanged(
    fault: Fault, expected: type[ProviderError]
) -> None:
    provider = MockProvider("mock", [Fail(fault)])
    service = ChatService(provider, upstream_model="upstream-large")

    with pytest.raises(expected):
        await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))


async def test_a_failure_is_not_retried() -> None:
    provider = MockProvider("mock", [Fail("unavailable")])
    service = ChatService(provider, upstream_model="upstream-large")

    with pytest.raises(ProviderUnavailableError):
        await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))

    assert provider.call_count == 1


async def test_caller_cancellation_propagates() -> None:
    provider = MockProvider("mock", [Succeed(latency=30)])
    service = ChatService(provider, upstream_model="upstream-large")

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await service.complete(ChatRequest(model="client-alias", messages=MESSAGES))

    assert provider.call_count == 1


async def test_cancelling_the_task_raises_cancelled_error() -> None:
    provider = MockProvider("mock", [Succeed(latency=30)])
    service = ChatService(provider, upstream_model="upstream-large")
    task = asyncio.create_task(
        service.complete(ChatRequest(model="client-alias", messages=MESSAGES))
    )
    await asyncio.sleep(0)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
