import asyncio
from dataclasses import FrozenInstanceError

import pytest

from relay.providers.base import (
    Message,
    Provider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequest,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
)
from relay.providers.mock import Fail, Fault, MockProvider, Step, Succeed


def make_request(
    content: str = "Hello there",
    *,
    messages: tuple[Message, ...] | None = None,
    max_tokens: int | None = None,
) -> ProviderRequest:
    return ProviderRequest(
        model="mock-small",
        messages=messages or (Message(role="user", content=content),),
        max_tokens=max_tokens,
    )


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def test_mock_provider_satisfies_the_provider_protocol() -> None:
    provider: Provider = MockProvider("mock")

    assert provider.name == "mock"


async def test_default_reply_reports_model_and_usage() -> None:
    provider = MockProvider("mock")

    response = await provider.complete(make_request("one two three"))

    assert response.model == "mock-small"
    assert response.finish_reason == "stop"
    assert response.content.startswith("Mock reply from mock for conversation ")
    assert response.usage == TokenUsage(prompt_tokens=3, completion_tokens=7)
    assert response.usage.total_tokens == 10


async def test_identical_requests_get_identical_responses() -> None:
    first = await MockProvider("mock").complete(make_request())
    second = await MockProvider("mock").complete(make_request())

    assert first == second


async def test_reply_does_not_depend_on_call_order() -> None:
    provider = MockProvider("mock")

    early = await provider.complete(make_request("question"))
    await provider.complete(make_request("something else"))
    late = await provider.complete(make_request("question"))

    assert early == late


async def test_different_conversations_get_different_replies() -> None:
    provider = MockProvider("mock")

    first = await provider.complete(make_request("first question"))
    second = await provider.complete(make_request("second question"))

    assert first.content != second.content


async def test_prompt_tokens_count_every_message() -> None:
    messages = (
        Message(role="system", content="Be brief"),
        Message(role="user", content="What is Redis"),
    )

    response = await MockProvider("mock").complete(make_request(messages=messages))

    assert response.usage.prompt_tokens == 5


async def test_scripted_content_is_returned_verbatim() -> None:
    provider = MockProvider("mock", [Succeed(content="fixed answer")])

    response = await provider.complete(make_request())

    assert response.content == "fixed answer"
    assert response.usage.completion_tokens == 2


@pytest.mark.parametrize(
    ("max_tokens", "expected_content", "expected_finish"),
    [
        (2, "one two", "length"),
        (4, "one two three four", "stop"),
        (5, "one two three four", "stop"),
        (None, "one two three four", "stop"),
    ],
)
async def test_max_tokens_caps_the_completion(
    max_tokens: int | None, expected_content: str, expected_finish: str
) -> None:
    provider = MockProvider("mock", [Succeed(content="one two three four")])

    response = await provider.complete(make_request(max_tokens=max_tokens))

    assert response.content == expected_content
    assert response.finish_reason == expected_finish
    assert response.usage.completion_tokens == len(expected_content.split())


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
async def test_each_fault_raises_its_typed_error(
    fault: Fault, expected: type[ProviderError]
) -> None:
    provider = MockProvider("mock-primary", [Fail(fault)])

    with pytest.raises(expected) as caught:
        await provider.complete(make_request())

    assert isinstance(caught.value, ProviderError)
    assert caught.value.provider == "mock-primary"
    assert "mock-primary" in str(caught.value)


async def test_rate_limit_error_carries_retry_after() -> None:
    provider = MockProvider("mock", [Fail("rate_limited", retry_after=1.5)])

    with pytest.raises(ProviderRateLimitError) as caught:
        await provider.complete(make_request())

    assert caught.value.retry_after == 1.5


async def test_unavailable_error_carries_a_status_code() -> None:
    provider = MockProvider("mock", [Fail("unavailable")])

    with pytest.raises(ProviderUnavailableError) as caught:
        await provider.complete(make_request())

    assert caught.value.status_code == 503


async def test_script_runs_in_order_then_falls_back_to_the_default() -> None:
    provider = MockProvider("mock", [Fail("timeout"), Succeed(content="recovered")])

    with pytest.raises(ProviderTimeoutError):
        await provider.complete(make_request())
    second = await provider.complete(make_request())
    third = await provider.complete(make_request())

    assert second.content == "recovered"
    assert third.content.startswith("Mock reply from mock")


async def test_default_step_can_be_a_permanent_failure() -> None:
    provider = MockProvider("mock", default=Fail("unavailable"))

    for _ in range(3):
        with pytest.raises(ProviderUnavailableError):
            await provider.complete(make_request())


async def test_every_call_is_recorded_including_failures() -> None:
    provider = MockProvider("mock", [Fail("unavailable")])
    failed, succeeded = make_request("first"), make_request("second")

    with pytest.raises(ProviderUnavailableError):
        await provider.complete(failed)
    await provider.complete(succeeded)

    assert provider.calls == [failed, succeeded]


async def test_latency_is_applied_before_success_and_before_failure() -> None:
    sleep = RecordingSleep()
    provider = MockProvider(
        "mock", [Succeed(latency=0.25), Fail("timeout", latency=2.0)], sleep=sleep
    )

    await provider.complete(make_request())
    with pytest.raises(ProviderTimeoutError):
        await provider.complete(make_request())

    assert sleep.delays == [0.25, 2.0]


async def test_zero_latency_does_not_sleep() -> None:
    sleep = RecordingSleep()

    await MockProvider("mock", sleep=sleep).complete(make_request())

    assert sleep.delays == []


async def test_concurrent_calls_take_script_steps_in_call_order() -> None:
    provider = MockProvider(
        "mock",
        [
            Succeed(content="first", latency=0.03),
            Succeed(content="second", latency=0.02),
            Succeed(content="third", latency=0.01),
        ],
    )

    responses = await asyncio.gather(*(provider.complete(make_request()) for _ in range(3)))

    assert [response.content for response in responses] == ["first", "second", "third"]


async def test_slow_call_can_be_cancelled_by_the_caller_deadline() -> None:
    provider = MockProvider("mock", [Succeed(latency=30.0)])

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await provider.complete(make_request())

    assert len(provider.calls) == 1


def test_requests_and_responses_are_immutable() -> None:
    request = make_request()

    with pytest.raises(FrozenInstanceError):
        request.model = "other"  # type: ignore[misc]


def test_request_optional_fields_default_to_unset() -> None:
    request = ProviderRequest(model="m", messages=(Message(role="user", content="hi"),))

    assert request.max_tokens is None
    assert request.temperature is None
    assert request.top_p is None
    assert request.stop == ()
    assert request.user is None


async def test_call_count_matches_recorded_calls() -> None:
    provider = MockProvider("mock", [Fail("unavailable")])

    with pytest.raises(ProviderUnavailableError):
        await provider.complete(make_request())
    await provider.complete(make_request())

    assert provider.call_count == 2
    assert len(provider.calls) == 2


async def test_recording_can_be_disabled_without_changing_behaviour() -> None:
    script: list[Step] = [Fail("timeout"), Succeed("second"), Succeed("third")]
    provider = MockProvider("mock", script, record_calls=False)

    with pytest.raises(ProviderTimeoutError):
        await provider.complete(make_request())
    contents = [(await provider.complete(make_request())).content for _ in range(3)]

    assert contents[:2] == ["second", "third"]
    assert contents[2].startswith("Mock reply from mock")
    assert provider.call_count == 4
    assert provider.calls == []
