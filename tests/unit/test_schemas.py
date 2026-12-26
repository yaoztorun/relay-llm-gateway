from typing import Any

import pytest
from pydantic import ValidationError

from relay.api.schemas import (
    UNSUPPORTED_PARAMETERS,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ErrorDetail,
    ErrorResponse,
    RelayMetadata,
    ResponseMessage,
    Usage,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Hello"}]


def parse(**overrides: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "demo", "messages": MESSAGES, **overrides}
    )


def error_types(**overrides: Any) -> list[str]:
    with pytest.raises(ValidationError) as caught:
        parse(**overrides)
    return [error["type"] for error in caught.value.errors()]


def test_minimal_request_leaves_optional_fields_unset() -> None:
    request = parse()

    assert request.model == "demo"
    assert request.messages == [ChatMessage(role="user", content="Hello")]
    assert request.max_tokens is None
    assert request.temperature is None
    assert request.stop is None
    assert request.output_token_limit is None


def test_workbook_fixture_request_is_accepted() -> None:
    request = parse(max_tokens=32)

    assert request.output_token_limit == 32


def test_every_supported_field_is_accepted() -> None:
    request = parse(
        max_completion_tokens=64,
        temperature=0.7,
        top_p=0.9,
        stop=["END", "STOP"],
        n=1,
        stream=False,
        user="user-123",
    )

    assert request.temperature == 0.7
    assert request.top_p == 0.9
    assert request.stop == ["END", "STOP"]
    assert request.user == "user-123"


@pytest.mark.parametrize("role", ["system", "developer", "user", "assistant"])
def test_supported_roles_are_accepted(role: str) -> None:
    request = parse(messages=[{"role": role, "content": "text"}])

    assert request.messages[0].role == role


@pytest.mark.parametrize("role", ["tool", "function", "User", ""])
def test_other_roles_are_rejected(role: str) -> None:
    assert error_types(messages=[{"role": role, "content": "text"}]) == ["literal_error"]


def test_empty_message_content_is_allowed() -> None:
    assert parse(messages=[{"role": "user", "content": ""}]).messages[0].content == ""


def test_content_parts_are_rejected_as_unsupported() -> None:
    parts = [{"type": "text", "text": "Hello"}]

    assert error_types(messages=[{"role": "user", "content": parts}]) == ["unsupported_value"]


@pytest.mark.parametrize("content", [None, 5, {"text": "Hello"}])
def test_non_string_content_is_rejected(content: object) -> None:
    assert error_types(messages=[{"role": "user", "content": content}]) == ["string_type"]


def test_at_least_one_message_is_required() -> None:
    assert error_types(messages=[]) == ["too_short"]


def test_model_must_not_be_empty() -> None:
    assert error_types(model="") == ["string_too_short"]


@pytest.mark.parametrize("missing", ["model", "messages"])
def test_required_fields(missing: str) -> None:
    payload = {"model": "demo", "messages": MESSAGES}
    del payload[missing]

    with pytest.raises(ValidationError) as caught:
        ChatCompletionRequest.model_validate(payload)

    assert [(error["type"], error["loc"]) for error in caught.value.errors()] == [
        ("missing", (missing,))
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", 0),
        ("temperature", 2),
        ("temperature", 1),
        ("top_p", 0),
        ("top_p", 1),
        ("max_tokens", 1),
        ("max_completion_tokens", 1),
        ("stop", "END"),
        ("stop", ["a"]),
        ("stop", ["a", "b", "c", "d"]),
        ("n", 1),
        ("stream", False),
    ],
)
def test_boundary_values_are_accepted(field: str, value: object) -> None:
    assert getattr(parse(**{field: value}), field) == value


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("temperature", -0.01, "greater_than_equal"),
        ("temperature", 2.01, "less_than_equal"),
        ("top_p", -0.01, "greater_than_equal"),
        ("top_p", 1.01, "less_than_equal"),
        ("max_tokens", 0, "greater_than_equal"),
        ("max_tokens", -1, "greater_than_equal"),
        ("max_completion_tokens", 0, "greater_than_equal"),
        ("n", 0, "greater_than_equal"),
        ("n", 2, "unsupported_value"),
        ("stream", True, "unsupported_value"),
        ("stop", [], "invalid_value"),
        ("stop", ["a", "b", "c", "d", "e"], "invalid_value"),
        ("stop", ["a", 1], "invalid_type"),
        ("stop", 3, "invalid_type"),
    ],
)
def test_out_of_range_values_are_rejected(field: str, value: object, expected: str) -> None:
    assert error_types(**{field: value}) == [expected]


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("max_tokens", "5", "int_type"),
        ("max_tokens", True, "int_type"),
        ("max_tokens", 5.5, "int_type"),
        ("temperature", "0.5", "float_type"),
        ("stream", "false", "bool_type"),
        ("stream", 0, "bool_type"),
        ("user", 42, "string_type"),
        ("model", 42, "string_type"),
    ],
)
def test_values_are_not_coerced_between_types(field: str, value: object, expected: str) -> None:
    assert error_types(**{field: value}) == [expected]


def test_matching_token_limits_are_accepted() -> None:
    assert parse(max_tokens=10, max_completion_tokens=10).output_token_limit == 10


def test_conflicting_token_limits_are_rejected() -> None:
    assert error_types(max_tokens=10, max_completion_tokens=20) == ["invalid_value"]


def test_max_completion_tokens_alone_sets_the_limit() -> None:
    assert parse(max_completion_tokens=20).output_token_limit == 20


@pytest.mark.parametrize("parameter", sorted(UNSUPPORTED_PARAMETERS))
def test_unsupported_openai_parameters_are_rejected(parameter: str) -> None:
    assert error_types(**{parameter: None}) == ["extra_forbidden"]


def test_unknown_parameters_are_rejected() -> None:
    assert error_types(not_a_parameter=1) == ["extra_forbidden"]


def test_supported_and_unsupported_parameters_do_not_overlap() -> None:
    assert UNSUPPORTED_PARAMETERS.isdisjoint(ChatCompletionRequest.model_fields)


def test_requests_are_immutable() -> None:
    request = parse()

    with pytest.raises(ValidationError):
        request.__setattr__("model", "other")


def test_response_serialises_to_the_openai_shape_with_a_relay_block() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-123",
        created=1_700_000_000,
        model="demo",
        choices=[
            Choice(index=0, message=ResponseMessage(content="Hi there"), finish_reason="stop")
        ],
        usage=Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        relay=RelayMetadata(request_id="req_1", provider="mock", upstream_model="mock-small"),
    )

    assert response.model_dump() == {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "demo",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi there", "refusal": None},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "relay": {"request_id": "req_1", "provider": "mock", "upstream_model": "mock-small"},
    }


def test_usage_total_must_equal_the_sum_of_its_parts() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=5, completion_tokens=3, total_tokens=9)


def test_usage_counts_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=-1, completion_tokens=1, total_tokens=0)


def test_error_envelope_always_carries_all_four_fields() -> None:
    envelope = ErrorResponse(error=ErrorDetail(message="Nope", type="invalid_request_error"))

    assert envelope.model_dump() == {
        "error": {
            "message": "Nope",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }
