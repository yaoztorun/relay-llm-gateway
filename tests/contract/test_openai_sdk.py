"""The official OpenAI SDK, talking to Relay in-process, is the compatibility oracle."""

from collections.abc import AsyncIterator, Sequence

import httpx2
import pytest
from openai import AsyncOpenAI, BadRequestError, InternalServerError
from openai.types.chat import ChatCompletion

from relay.config import Settings
from relay.core.chat_service import ChatService
from relay.main import create_app
from relay.providers.mock import Fail, Fault, MockProvider, Step, Succeed


class Gateway:
    """A Relay application with a scripted provider and an SDK client pointed at it."""

    def __init__(self, script: Sequence[Step] = ()) -> None:
        self.provider = MockProvider("mock-a", script)
        app = create_app(
            Settings(), chat_service=ChatService(self.provider, upstream_model="upstream-large")
        )
        self.http_client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))
        # Retries are disabled so that one SDK call is exactly one gateway request.
        self.sdk = AsyncOpenAI(
            api_key="not-checked-yet",
            base_url="http://testserver/v1",
            http_client=self.http_client,
            max_retries=0,
        )

    async def ask(self, **extra: object) -> ChatCompletion:
        return await self.sdk.chat.completions.create(
            model="demo", messages=[{"role": "user", "content": "Hello there"}], extra_body=extra
        )


@pytest.fixture
async def gateways() -> AsyncIterator[list[Gateway]]:
    created: list[Gateway] = []
    yield created
    for gateway in created:
        await gateway.sdk.close()


def start(gateways: list[Gateway], script: Sequence[Step] = ()) -> Gateway:
    gateway = Gateway(script)
    gateways.append(gateway)
    return gateway


async def test_sdk_parses_a_successful_completion(gateways: list[Gateway]) -> None:
    gateway = start(gateways, [Succeed("Hi from the mock")])

    completion = await gateway.sdk.chat.completions.create(
        model="demo",
        messages=[
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Hello there"},
        ],
        max_completion_tokens=50,
        temperature=0.5,
        top_p=0.9,
        stop=["END"],
        user="user-1",
    )

    assert completion.id.startswith("chatcmpl-")
    assert completion.object == "chat.completion"
    assert completion.model == "demo"
    assert len(completion.choices) == 1
    assert completion.choices[0].index == 0
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content == "Hi from the mock"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 4
    assert completion.usage.completion_tokens == 4
    assert completion.usage.total_tokens == 8
    assert gateway.provider.calls[0].max_tokens == 50
    assert gateway.provider.calls[0].stop == ("END",)


async def test_sdk_exposes_the_relay_block_as_an_extra_field(gateways: list[Gateway]) -> None:
    gateway = start(gateways)

    completion = await gateway.ask()

    assert completion.model_extra is not None
    metadata = completion.model_extra["relay"]
    assert metadata["provider"] == "mock-a"
    assert metadata["upstream_model"] == "upstream-large"
    assert metadata["request_id"].startswith("req_")


async def test_sdk_reports_a_truncated_completion(gateways: list[Gateway]) -> None:
    gateway = start(gateways, [Succeed("one two three")])

    completion = await gateway.sdk.chat.completions.create(
        model="demo", messages=[{"role": "user", "content": "Hello"}], max_tokens=2
    )

    assert completion.choices[0].finish_reason == "length"
    assert completion.choices[0].message.content == "one two"


@pytest.mark.parametrize(
    ("extra", "code", "param"),
    [
        ({"n": 2}, "unsupported_value", "n"),
        ({"seed": 7}, "unsupported_parameter", "seed"),
        ({"banana": 1}, "unknown_parameter", "banana"),
    ],
)
async def test_sdk_raises_bad_request_for_an_invalid_request(
    gateways: list[Gateway], extra: dict[str, object], code: str, param: str
) -> None:
    gateway = start(gateways)

    with pytest.raises(BadRequestError) as raised:
        await gateway.ask(**extra)

    assert raised.value.status_code == 400
    assert raised.value.type == "invalid_request_error"
    assert raised.value.code == code
    assert raised.value.param == param
    assert gateway.provider.call_count == 0


async def test_sdk_raises_bad_request_when_the_upstream_rejects(gateways: list[Gateway]) -> None:
    gateway = start(gateways, [Fail("invalid_request")])

    with pytest.raises(BadRequestError) as raised:
        await gateway.ask()

    assert raised.value.code == "upstream_invalid_request"


@pytest.mark.parametrize(
    ("fault", "status_code", "code"),
    [
        ("timeout", 504, "upstream_timeout"),
        ("rate_limited", 503, "upstream_rate_limited"),
        ("unavailable", 502, "upstream_unavailable"),
        ("authentication", 502, "upstream_unavailable"),
    ],
)
async def test_sdk_raises_a_server_error_for_upstream_failures(
    gateways: list[Gateway], fault: Fault, status_code: int, code: str
) -> None:
    gateway = start(gateways, [Fail(fault)])

    with pytest.raises(InternalServerError) as raised:
        await gateway.ask()

    assert raised.value.status_code == status_code
    assert raised.value.type == "upstream_error"
    assert raised.value.code == code
    assert gateway.provider.call_count == 1
