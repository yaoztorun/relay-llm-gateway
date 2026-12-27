"""Chat completions endpoint."""

import time
from typing import Any
from uuid import uuid4

from fastapi import APIRouter

from relay.api.deps import ChatServiceDep
from relay.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ErrorResponse,
    RelayMetadata,
    ResponseMessage,
    Usage,
)
from relay.core.chat_service import ChatRequest, ChatResult
from relay.providers.base import Message

router = APIRouter(prefix="/v1", tags=["chat"])

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid or unsupported request"},
    502: {"model": ErrorResponse, "description": "The upstream provider failed"},
    503: {"model": ErrorResponse, "description": "The upstream provider is rate limited"},
    504: {"model": ErrorResponse, "description": "The upstream provider timed out"},
}


@router.post("/chat/completions", summary="Create a chat completion", responses=_ERROR_RESPONSES)
async def create_chat_completion(
    body: ChatCompletionRequest, service: ChatServiceDep
) -> ChatCompletionResponse:
    result = await service.complete(_to_chat_request(body))
    return _to_response(body.model, result)


def _to_chat_request(body: ChatCompletionRequest) -> ChatRequest:
    return ChatRequest(
        model=body.model,
        messages=tuple(Message(role=m.role, content=m.content) for m in body.messages),
        max_tokens=body.output_token_limit,
        temperature=body.temperature,
        top_p=body.top_p,
        stop=_stop_sequences(body.stop),
        user=body.user,
    )


def _stop_sequences(stop: str | list[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,)
    return tuple(stop)


def _to_response(model: str, result: ChatResult) -> ChatCompletionResponse:
    response = result.response
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid4().hex}",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(content=response.content),
                finish_reason=response.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        ),
        relay=RelayMetadata(
            request_id=f"req_{uuid4().hex}",
            provider=result.provider,
            upstream_model=response.model,
        ),
    )
