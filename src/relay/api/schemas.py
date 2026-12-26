"""Public API contract: a documented subset of the OpenAI Chat Completions API.

See docs/api.md for the supported fields, unsupported fields and deliberate deviations.
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticCustomError

MAX_STOP_SEQUENCES = 4

# OpenAI request parameters that Relay recognises but does not implement.
UNSUPPORTED_PARAMETERS: frozenset[str] = frozenset(
    {
        "audio",
        "frequency_penalty",
        "function_call",
        "functions",
        "logit_bias",
        "logprobs",
        "metadata",
        "modalities",
        "moderation",
        "parallel_tool_calls",
        "prediction",
        "presence_penalty",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning_effort",
        "response_format",
        "safety_identifier",
        "seed",
        "service_tier",
        "store",
        "stream_options",
        "tool_choice",
        "tools",
        "top_logprobs",
        "verbosity",
        "web_search_options",
    }
)

# OpenAI message fields that Relay recognises but does not implement.
UNSUPPORTED_MESSAGE_FIELDS: frozenset[str] = frozenset(
    {"audio", "function_call", "name", "refusal", "tool_call_id", "tool_calls"}
)

FinishReason = Literal["stop", "length", "content_filter"]


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ChatMessage(_RequestModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str

    @field_validator("content", mode="before")
    @classmethod
    def _reject_content_parts(cls, value: object) -> object:
        if isinstance(value, list):
            raise PydanticCustomError(
                "unsupported_value",
                "content parts are not supported; send the message content as a string",
            )
        return value


class ChatCompletionRequest(_RequestModel):
    model: Annotated[str, Field(min_length=1)]
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    max_tokens: Annotated[int, Field(ge=1)] | None = None
    max_completion_tokens: Annotated[int, Field(ge=1)] | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    top_p: Annotated[float, Field(ge=0, le=1)] | None = None
    stop: str | list[str] | None = None
    n: Annotated[int, Field(ge=1)] | None = None
    stream: bool | None = None
    user: str | None = None

    @field_validator("max_completion_tokens")
    @classmethod
    def _agrees_with_max_tokens(cls, value: int | None, info: ValidationInfo) -> int | None:
        legacy = info.data.get("max_tokens")
        if value is not None and legacy is not None and value != legacy:
            raise PydanticCustomError(
                "invalid_value", "conflicts with 'max_tokens'; send only one of the two"
            )
        return value

    @field_validator("stop", mode="before")
    @classmethod
    def _validate_stop(cls, value: object) -> object:
        if value is None or isinstance(value, str):
            return value
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise PydanticCustomError("invalid_type", "expected a string or an array of strings")
        if not 1 <= len(value) <= MAX_STOP_SEQUENCES:
            raise PydanticCustomError(
                "invalid_value",
                "expected between 1 and {limit} stop sequences",
                {"limit": MAX_STOP_SEQUENCES},
            )
        return value

    @field_validator("n")
    @classmethod
    def _single_choice_only(cls, value: int | None) -> int | None:
        if value is not None and value != 1:
            raise PydanticCustomError("unsupported_value", "only one choice (n=1) is supported")
        return value

    @field_validator("stream")
    @classmethod
    def _no_streaming(cls, value: bool | None) -> bool | None:
        if value:
            raise PydanticCustomError("unsupported_value", "streaming is not supported")
        return value

    @property
    def output_token_limit(self) -> int | None:
        """The requested completion cap, whichever of the two parameters carried it."""
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None
    refusal: None = None


class Choice(BaseModel):
    index: Annotated[int, Field(ge=0)]
    message: ResponseMessage
    finish_reason: FinishReason
    logprobs: None = None


class Usage(BaseModel):
    prompt_tokens: Annotated[int, Field(ge=0)]
    completion_tokens: Annotated[int, Field(ge=0)]
    total_tokens: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _total_is_the_sum(self) -> Self:
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError("total_tokens must equal prompt_tokens + completion_tokens")
        return self


class RelayMetadata(BaseModel):
    """Gateway-specific details, kept apart from the OpenAI-defined fields."""

    request_id: str
    provider: str
    upstream_model: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    relay: RelayMetadata


class ErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
