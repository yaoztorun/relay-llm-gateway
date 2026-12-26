"""Translate framework errors into the OpenAI-style error envelope."""

from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from relay.api.schemas import (
    UNSUPPORTED_MESSAGE_FIELDS,
    UNSUPPORTED_PARAMETERS,
    ErrorDetail,
    ErrorResponse,
)

INVALID_REQUEST = "invalid_request_error"
SERVER_ERROR = "server_error"

# Error types raised by the schema validators that already name the public error code.
_CUSTOM_CODES = frozenset({"invalid_type", "invalid_value", "unsupported_value"})


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _respond(400, _describe_validation_error(exc.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def _on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            message = f"Invalid URL ({request.method} {request.url.path})"
        elif exc.status_code == 405:
            message = f"Not allowed to {request.method} on {request.url.path}"
        else:
            message = str(exc.detail)
        error_type = SERVER_ERROR if exc.status_code >= 500 else INVALID_REQUEST
        detail = ErrorDetail(message=message, type=error_type)
        return _respond(exc.status_code, detail, exc.headers)

    @app.exception_handler(Exception)
    async def _on_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        detail = ErrorDetail(
            message="The server had an error while processing your request.", type=SERVER_ERROR
        )
        return _respond(500, detail)


def _respond(
    status_code: int, detail: ErrorDetail, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(error=detail).model_dump(),
        headers=dict(headers) if headers else None,
    )


def _describe_validation_error(errors: Sequence[Mapping[str, Any]]) -> ErrorDetail:
    """Describe the first validation error; clients fix one problem at a time."""
    error = errors[0]
    kind = str(error["type"])
    path = tuple(error["loc"])[1:]  # drop the leading source segment, e.g. "body"

    if kind == "json_invalid":
        return ErrorDetail(message="The request body is not valid JSON.", type=INVALID_REQUEST)
    if not path:
        if kind == "missing":
            return ErrorDetail(message="A JSON request body is required.", type=INVALID_REQUEST)
        return ErrorDetail(
            message="The request body must be a JSON object.",
            type=INVALID_REQUEST,
            code="invalid_type",
        )

    param = _format_param(path)
    reason = str(error["msg"])

    if kind == "missing":
        code = "missing_required_parameter"
        message = f"Missing required parameter: '{param}'."
    elif kind == "extra_forbidden":
        recognised = UNSUPPORTED_PARAMETERS if len(path) == 1 else UNSUPPORTED_MESSAGE_FIELDS
        if path[-1] in recognised:
            code = "unsupported_parameter"
            message = f"Unsupported parameter: '{param}' is not supported by this gateway."
        else:
            code = "unknown_parameter"
            message = f"Unknown parameter: '{param}'."
    elif kind == "unsupported_value":
        code = kind
        message = f"Unsupported value for '{param}': {reason}."
    elif kind == "invalid_type" or kind.endswith(("_type", "_parsing")):
        code = "invalid_type"
        message = f"Invalid type for '{param}': {reason}."
    else:
        code = kind if kind in _CUSTOM_CODES else "invalid_value"
        message = f"Invalid value for '{param}': {reason}."

    return ErrorDetail(message=message, type=INVALID_REQUEST, param=param, code=code)


def _format_param(path: Sequence[str | int]) -> str:
    """Render a location such as ``("messages", 0, "content")`` as ``messages[0].content``."""
    rendered = ""
    for segment in path:
        if isinstance(segment, int):
            rendered += f"[{segment}]"
        else:
            rendered += f".{segment}" if rendered else segment
    return rendered
