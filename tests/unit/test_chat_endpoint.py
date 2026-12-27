import asyncio
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import relay.main
from relay.config import Settings
from relay.core.chat_service import ChatService
from relay.main import DEFAULT_PROVIDER_NAME, DEFAULT_UPSTREAM_MODEL, create_app
from relay.providers.base import (
    Message,
    ProviderRequest,
    ProviderResponse,
    ProviderUnavailableError,
)
from relay.providers.mock import Fail, Fault, MockProvider, Step, Succeed

URL = "/v1/chat/completions"
UPSTREAM_MODEL = "upstream-large"
VALID: dict[str, Any] = {"model": "demo", "messages": [{"role": "user", "content": "Hello there"}]}
SECRET = "sk-upstream-secret-10.0.0.7"


def build(script: Sequence[Step] = (), *, name: str = "mock-a") -> tuple[FastAPI, MockProvider]:
    provider = MockProvider(name, script)
    app = create_app(Settings(), chat_service=ChatService(provider, upstream_model=UPSTREAM_MODEL))
    return app, provider


class RaisingProvider:
    """A provider whose failure carries text that must never reach a client."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    @property
    def name(self) -> str:
        return "raising"

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        raise self._error


def test_successful_completion_has_the_documented_shape() -> None:
    app, _ = build([Succeed("Hi from the mock")])
    before = int(time.time())

    with TestClient(app) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"id", "object", "created", "model", "choices", "usage", "relay"}
    assert re.fullmatch(r"chatcmpl-[0-9a-f]{32}", body["id"])
    assert body["object"] == "chat.completion"
    assert before <= body["created"] <= int(time.time())
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hi from the mock", "refusal": None},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ]
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}
    assert set(body["relay"]) == {"request_id", "provider", "upstream_model"}
    assert re.fullmatch(r"req_[0-9a-f]{32}", body["relay"]["request_id"])


def test_response_keeps_the_alias_and_reports_the_upstream_model() -> None:
    app, provider = build()

    with TestClient(app) as client:
        body = client.post(URL, json={**VALID, "model": "team-default"}).json()

    assert body["model"] == "team-default"
    assert body["relay"]["upstream_model"] == UPSTREAM_MODEL
    assert body["relay"]["provider"] == "mock-a"
    assert provider.calls[0].model == UPSTREAM_MODEL


def test_every_supported_field_is_mapped_to_the_provider_request() -> None:
    app, provider = build()
    payload = {
        "model": "demo",
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "developer", "content": "Plain text"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
        "max_completion_tokens": 50,
        "temperature": 0.5,
        "top_p": 0.9,
        "stop": ["END", "STOP"],
        "n": 1,
        "stream": False,
        "user": "user-1",
    }

    with TestClient(app) as client:
        assert client.post(URL, json=payload).status_code == 200

    assert provider.calls == [
        ProviderRequest(
            model=UPSTREAM_MODEL,
            messages=(
                Message(role="system", content="Be brief"),
                Message(role="developer", content="Plain text"),
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ),
            max_tokens=50,
            temperature=0.5,
            top_p=0.9,
            stop=("END", "STOP"),
            user="user-1",
        )
    ]


def test_omitted_and_null_fields_are_left_unset() -> None:
    app, provider = build()

    with TestClient(app) as client:
        client.post(URL, json=VALID)
        client.post(URL, json={**VALID, "max_tokens": None, "stop": None, "user": None})

    expected = ProviderRequest(
        model=UPSTREAM_MODEL, messages=(Message(role="user", content="Hello there"),)
    )
    assert provider.calls == [expected, expected]


@pytest.mark.parametrize(
    ("overrides", "limit"),
    [
        ({"max_tokens": 3}, 3),
        ({"max_completion_tokens": 4}, 4),
        ({"max_tokens": 5, "max_completion_tokens": 5}, 5),
    ],
)
def test_either_token_limit_parameter_reaches_the_provider(
    overrides: dict[str, int], limit: int
) -> None:
    app, provider = build()

    with TestClient(app) as client:
        client.post(URL, json={**VALID, **overrides})

    assert provider.calls[0].max_tokens == limit


def test_a_single_stop_string_becomes_one_sequence() -> None:
    app, provider = build()

    with TestClient(app) as client:
        client.post(URL, json={**VALID, "stop": "END"})

    assert provider.calls[0].stop == ("END",)


def test_usage_counts_every_message() -> None:
    app, _ = build([Succeed("a b c")])
    messages = [
        {"role": "system", "content": "one two"},
        {"role": "user", "content": "three four five"},
    ]

    with TestClient(app) as client:
        usage = client.post(URL, json={**VALID, "messages": messages}).json()["usage"]

    assert usage == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


@pytest.mark.parametrize(
    ("limit", "content", "finish_reason", "completion_tokens"),
    [
        (2, "one two", "length", 2),
        (3, "one two three", "stop", 3),
        (4, "one two three", "stop", 3),
    ],
)
def test_finish_reason_reflects_the_token_limit(
    limit: int, content: str, finish_reason: str, completion_tokens: int
) -> None:
    app, _ = build([Succeed("one two three")])

    with TestClient(app) as client:
        body = client.post(URL, json={**VALID, "max_tokens": limit}).json()

    assert body["choices"][0]["message"]["content"] == content
    assert body["choices"][0]["finish_reason"] == finish_reason
    assert body["usage"]["completion_tokens"] == completion_tokens


def test_each_response_gets_its_own_identifiers() -> None:
    app, _ = build()

    with TestClient(app) as client:
        bodies = [client.post(URL, json=VALID).json() for _ in range(5)]

    assert len({body["id"] for body in bodies}) == 5
    assert len({body["relay"]["request_id"] for body in bodies}) == 5


@pytest.mark.parametrize(
    ("payload", "code", "param"),
    [
        ({"model": "demo"}, "missing_required_parameter", "messages"),
        ({**VALID, "tools": []}, "unsupported_parameter", "tools"),
        ({**VALID, "stream": True}, "unsupported_value", "stream"),
        ({**VALID, "n": 2}, "unsupported_value", "n"),
        ({**VALID, "banana": 1}, "unknown_parameter", "banana"),
        ({**VALID, "temperature": 3}, "invalid_value", "temperature"),
        ({**VALID, "max_tokens": "5"}, "invalid_type", "max_tokens"),
        (
            {"model": "demo", "messages": [{"role": "user", "content": [{"type": "text"}]}]},
            "unsupported_value",
            "messages[0].content",
        ),
    ],
)
def test_invalid_request_is_rejected_before_reaching_the_provider(
    payload: dict[str, Any], code: str, param: str
) -> None:
    app, provider = build()

    with TestClient(app) as client:
        response = client.post(URL, json=payload)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == code
    assert error["param"] == param
    assert provider.call_count == 0


def test_malformed_json_is_rejected_before_reaching_the_provider() -> None:
    app, provider = build()

    with TestClient(app) as client:
        response = client.post(
            URL, content=b'{"model": ', headers={"content-type": "application/json"}
        )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert provider.call_count == 0


def test_get_is_not_allowed() -> None:
    app, provider = build()

    with TestClient(app) as client:
        response = client.get(URL)

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.json()["error"]["message"] == f"Not allowed to GET on {URL}"
    assert provider.call_count == 0


@pytest.mark.parametrize(
    ("fault", "status_code", "error_type", "code"),
    [
        ("timeout", 504, "upstream_error", "upstream_timeout"),
        ("rate_limited", 503, "upstream_error", "upstream_rate_limited"),
        ("unavailable", 502, "upstream_error", "upstream_unavailable"),
        ("authentication", 502, "upstream_error", "upstream_unavailable"),
        ("invalid_request", 400, "invalid_request_error", "upstream_invalid_request"),
    ],
)
def test_provider_failure_maps_to_status_and_code(
    fault: Fault, status_code: int, error_type: str, code: str
) -> None:
    app, provider = build([Fail(fault)])

    with TestClient(app) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code == status_code
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"message", "type", "param", "code"}
    assert body["error"]["type"] == error_type
    assert body["error"]["code"] == code
    assert body["error"]["param"] is None
    assert body["error"]["message"]
    assert "retry-after" not in response.headers
    assert provider.call_count == 1


@pytest.mark.parametrize("fault", ["timeout", "rate_limited", "unavailable", "authentication"])
def test_upstream_failures_are_never_reported_as_client_errors(fault: Fault) -> None:
    app, _ = build([Fail(fault)])

    with TestClient(app) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code >= 500
    assert response.status_code not in {401, 403, 429}


@pytest.mark.parametrize(
    ("retry_after", "header"), [(2.0, "2"), (2.3, "3"), (0.2, "1"), (0.0, None), (None, None)]
)
def test_rate_limit_forwards_a_whole_second_retry_after(
    retry_after: float | None, header: str | None
) -> None:
    app, _ = build([Fail("rate_limited", retry_after=retry_after)])

    with TestClient(app) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code == 503
    assert response.headers.get("retry-after") == header


def test_a_failed_request_does_not_affect_the_next_one() -> None:
    app, provider = build([Fail("unavailable"), Succeed("recovered")])

    with TestClient(app) as client:
        first = client.post(URL, json=VALID)
        second = client.post(URL, json=VALID)

    assert first.status_code == 502
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "recovered"
    assert provider.call_count == 2


def test_provider_error_details_are_not_exposed() -> None:
    provider = RaisingProvider(ProviderUnavailableError("internal-name", SECRET, status_code=500))
    app = create_app(Settings(), chat_service=ChatService(provider, upstream_model=UPSTREAM_MODEL))

    with TestClient(app) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code == 502
    assert SECRET not in response.text
    assert "internal-name" not in response.text
    assert UPSTREAM_MODEL not in response.text


def test_unexpected_provider_exception_becomes_a_generic_500() -> None:
    provider = RaisingProvider(RuntimeError(SECRET))
    app = create_app(Settings(), chat_service=ChatService(provider, upstream_model=UPSTREAM_MODEL))

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(URL, json=VALID)

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert SECRET not in response.text


def test_prompt_text_is_not_echoed_in_error_responses() -> None:
    app, _ = build([Fail("unavailable")])
    messages = [{"role": "user", "content": SECRET}]

    with TestClient(app) as client:
        response = client.post(URL, json={**VALID, "messages": messages})

    assert response.status_code == 502
    assert SECRET not in response.text


async def test_concurrent_requests_each_get_their_own_answer() -> None:
    # Earlier requests are slower, so responses complete in reverse order.
    count = 20
    script = [Succeed(latency=0.002 * (count - index)) for index in range(count)]
    app, provider = build(script)
    reference = MockProvider("mock-a")
    prompts = [f"Question number {index}" for index in range(count)]

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        responses = await asyncio.gather(
            *(
                client.post(URL, json={**VALID, "messages": [{"role": "user", "content": prompt}]})
                for prompt in prompts
            )
        )

    assert [response.status_code for response in responses] == [200] * count
    for prompt, response in zip(prompts, responses, strict=True):
        expected = await reference.complete(
            ProviderRequest(model=UPSTREAM_MODEL, messages=(Message(role="user", content=prompt),))
        )
        assert response.json()["choices"][0]["message"]["content"] == expected.content
    assert len({response.json()["relay"]["request_id"] for response in responses}) == count
    assert provider.call_count == count


def test_applications_do_not_share_providers() -> None:
    first_app, first_provider = build([Succeed("from first")], name="first")
    second_app, second_provider = build([Fail("unavailable")], name="second")

    with TestClient(first_app) as first, TestClient(second_app) as second:
        assert first.post(URL, json=VALID).json()["relay"]["provider"] == "first"
        assert second.post(URL, json=VALID).status_code == 502
        assert first.post(URL, json=VALID).status_code == 200

    assert first_provider.call_count == 2
    assert second_provider.call_count == 1


def test_default_application_answers_with_the_built_in_mock(client: TestClient) -> None:
    body = client.post(URL, json=VALID).json()

    assert body["model"] == "demo"
    assert body["relay"]["provider"] == DEFAULT_PROVIDER_NAME
    assert body["relay"]["upstream_model"] == DEFAULT_UPSTREAM_MODEL
    assert body["choices"][0]["finish_reason"] == "stop"


def test_default_application_does_not_retain_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[MockProvider] = []

    class SpyProvider(MockProvider):
        def __init__(self, name: str, *, record_calls: bool = True) -> None:
            super().__init__(name, record_calls=record_calls)
            created.append(self)

    monkeypatch.setattr(relay.main, "MockProvider", SpyProvider)

    with TestClient(create_app(Settings())) as client:
        for _ in range(3):
            assert client.post(URL, json=VALID).status_code == 200

    assert len(created) == 1
    assert created[0].call_count == 3
    assert created[0].calls == []


def test_health_check_does_not_touch_the_provider() -> None:
    app, provider = build()

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200

    assert provider.call_count == 0


def test_health_check_works_while_the_provider_is_failing() -> None:
    app, _ = build(name="down")
    failing = create_app(
        Settings(),
        chat_service=ChatService(
            MockProvider("down", default=Fail("unavailable")), upstream_model=UPSTREAM_MODEL
        ),
    )

    with TestClient(app) as healthy, TestClient(failing) as client:
        assert client.post(URL, json=VALID).status_code == 502
        assert client.get("/healthz").json() == healthy.get("/healthz").json()


def test_route_is_documented_in_development_and_served_in_production() -> None:
    development = create_app(Settings(environment="development"))
    production = create_app(Settings(environment="production"))

    with TestClient(development) as dev_client, TestClient(production) as prod_client:
        operation = dev_client.get("/openapi.json").json()["paths"][URL]["post"]
        assert {"200", "400", "502", "503", "504"} <= set(operation["responses"])
        assert prod_client.get("/openapi.json").status_code == 404
        assert prod_client.post(URL, json=VALID).status_code == 200
