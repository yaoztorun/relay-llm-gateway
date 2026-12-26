from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from relay.api.schemas import (
    UNSUPPORTED_MESSAGE_FIELDS,
    UNSUPPORTED_PARAMETERS,
    ChatCompletionRequest,
)
from relay.config import Settings
from relay.main import create_app

VALID: dict[str, Any] = {"model": "demo", "messages": [{"role": "user", "content": "Hello"}]}
SECRET = "sk-do-not-echo-this"


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """The real application plus test-only routes that exercise the error handlers."""
    app = create_app(settings)

    @app.post("/_test/chat")
    async def accept(body: ChatCompletionRequest) -> dict[str, int | None]:
        return {"output_token_limit": body.output_token_limit}

    @app.get("/_test/crash")
    async def crash() -> None:
        raise RuntimeError(SECRET)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def post(client: TestClient, **overrides: Any) -> tuple[int, dict[str, Any]]:
    response = client.post("/_test/chat", json={**VALID, **overrides})
    body: dict[str, Any] = response.json()
    return response.status_code, body


def assert_invalid_request(
    result: tuple[int, dict[str, Any]], *, code: str | None, param: str | None
) -> str:
    status_code, body = result
    assert status_code == 400
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["type"] == "invalid_request_error"
    assert error["code"] == code
    assert error["param"] == param
    message: str = error["message"]
    assert message
    return message


def test_valid_request_passes_validation(client: TestClient) -> None:
    assert post(client, max_tokens=32) == (200, {"output_token_limit": 32})


@pytest.mark.parametrize("parameter", sorted(UNSUPPORTED_PARAMETERS))
def test_unsupported_parameters_are_named_in_the_error(client: TestClient, parameter: str) -> None:
    message = assert_invalid_request(
        post(client, **{parameter: None}), code="unsupported_parameter", param=parameter
    )

    assert parameter in message


@pytest.mark.parametrize("field", sorted(UNSUPPORTED_MESSAGE_FIELDS))
def test_unsupported_message_fields_are_named_in_the_error(client: TestClient, field: str) -> None:
    messages = [{"role": "user", "content": "Hello", field: None}]

    assert_invalid_request(
        post(client, messages=messages),
        code="unsupported_parameter",
        param=f"messages[0].{field}",
    )


def test_unknown_top_level_parameter(client: TestClient) -> None:
    assert_invalid_request(post(client, banana=1), code="unknown_parameter", param="banana")


def test_unknown_message_field(client: TestClient) -> None:
    messages = [{"role": "user", "content": "Hello", "banana": 1}]

    assert_invalid_request(
        post(client, messages=messages), code="unknown_parameter", param="messages[0].banana"
    )


def test_message_level_name_is_not_treated_as_a_top_level_parameter(client: TestClient) -> None:
    assert_invalid_request(post(client, name="x"), code="unknown_parameter", param="name")


@pytest.mark.parametrize("missing", ["model", "messages"])
def test_missing_required_parameter(client: TestClient, missing: str) -> None:
    payload = {key: value for key, value in VALID.items() if key != missing}
    response = client.post("/_test/chat", json=payload)

    assert_invalid_request(
        (response.status_code, response.json()), code="missing_required_parameter", param=missing
    )


@pytest.mark.parametrize(
    ("overrides", "code", "param"),
    [
        ({"max_tokens": "5"}, "invalid_type", "max_tokens"),
        ({"temperature": "hot"}, "invalid_type", "temperature"),
        ({"messages": "Hello"}, "invalid_type", "messages"),
        ({"messages": ["Hello"]}, "invalid_type", "messages[0]"),
        ({"messages": [{"role": "user", "content": 5}]}, "invalid_type", "messages[0].content"),
        ({"stop": [1]}, "invalid_type", "stop"),
        ({"messages": []}, "invalid_value", "messages"),
        ({"messages": [{"role": "tool", "content": "x"}]}, "invalid_value", "messages[0].role"),
        ({"temperature": 2.5}, "invalid_value", "temperature"),
        ({"max_tokens": 0}, "invalid_value", "max_tokens"),
        ({"stop": ["a", "b", "c", "d", "e"]}, "invalid_value", "stop"),
        ({"max_tokens": 5, "max_completion_tokens": 6}, "invalid_value", "max_completion_tokens"),
        ({"stream": True}, "unsupported_value", "stream"),
        ({"n": 2}, "unsupported_value", "n"),
        (
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
            "unsupported_value",
            "messages[0].content",
        ),
    ],
)
def test_invalid_values_map_to_code_and_param(
    client: TestClient, overrides: dict[str, Any], code: str, param: str
) -> None:
    assert_invalid_request(post(client, **overrides), code=code, param=param)


def test_error_points_at_the_offending_message_index(client: TestClient) -> None:
    messages = [{"role": "user", "content": "ok"}, {"role": "user", "content": None}]

    assert_invalid_request(
        post(client, messages=messages), code="invalid_type", param="messages[1].content"
    )


def test_only_the_first_problem_is_reported(client: TestClient) -> None:
    status_code, body = post(client, temperature=9, top_p=9)

    assert status_code == 400
    assert body["error"]["param"] == "temperature"


def test_rejected_input_is_not_echoed_back(client: TestClient) -> None:
    messages = [{"role": "user", "content": {"text": SECRET}}]
    response = client.post("/_test/chat", json={**VALID, "messages": messages, "user": SECRET})

    assert response.status_code == 400
    assert SECRET not in response.text


def test_malformed_json_body(client: TestClient) -> None:
    response = client.post(
        "/_test/chat", content=b'{"model": ', headers={"content-type": "application/json"}
    )

    message = assert_invalid_request((response.status_code, response.json()), code=None, param=None)
    assert "JSON" in message


def test_missing_body(client: TestClient) -> None:
    response = client.post("/_test/chat")

    assert_invalid_request((response.status_code, response.json()), code=None, param=None)


@pytest.mark.parametrize("payload", [[VALID], "text", 5])
def test_body_that_is_not_a_json_object(client: TestClient, payload: object) -> None:
    response = client.post("/_test/chat", json=payload)

    assert_invalid_request((response.status_code, response.json()), code="invalid_type", param=None)


def test_unknown_route_uses_the_envelope(client: TestClient) -> None:
    response = client.get("/v1/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "message": "Invalid URL (GET /v1/does-not-exist)",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }


def test_wrong_method_uses_the_envelope_and_keeps_the_allow_header(client: TestClient) -> None:
    response = client.get("/_test/chat")

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.json()["error"] == {
        "message": "Not allowed to GET on /_test/chat",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }


def test_unhandled_exception_returns_a_generic_server_error(client: TestClient) -> None:
    response = client.get("/_test/crash")

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "message": "The server had an error while processing your request.",
            "type": "server_error",
            "param": None,
            "code": None,
        }
    }
    assert SECRET not in response.text


def test_error_responses_are_json(client: TestClient) -> None:
    for response in (
        client.get("/missing"),
        client.post("/_test/chat"),
        client.get("/_test/crash"),
    ):
        assert response.headers["content-type"] == "application/json"
