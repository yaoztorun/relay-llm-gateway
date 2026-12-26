# API reference

Relay exposes a **subset** of the OpenAI Chat Completions API. It is not a complete
implementation: anything outside the subset below is rejected with an explicit error
rather than silently ignored.

Field names, types and limits were checked against the type definitions in the official
[`openai-python`](https://github.com/openai/openai-python) SDK, which are generated from
OpenAI's OpenAPI specification.

> Status: this document describes the request, response and error **contract**. The
> `POST /v1/chat/completions` route itself is not implemented yet.

## Chat completion request

| Field | Type | Constraints | Notes |
|---|---|---|---|
| `model` | string | required, non-empty | |
| `messages` | array of message | required, at least 1 | |
| `messages[].role` | string | `system`, `developer`, `user`, `assistant` | |
| `messages[].content` | string | required, may be empty | String content only |
| `max_completion_tokens` | integer | ≥ 1 | Preferred output cap |
| `max_tokens` | integer | ≥ 1 | Deprecated by OpenAI; accepted as an alias |
| `temperature` | number | 0 to 2 | |
| `top_p` | number | 0 to 1 | |
| `stop` | string or array of strings | 1 to 4 sequences | |
| `n` | integer | must be 1 if present | |
| `stream` | boolean | must be `false` if present | |
| `user` | string | | |

All optional fields also accept `null`.

### Unsupported request parameters

These OpenAI parameters are recognised and rejected with `unsupported_parameter`:

`audio`, `frequency_penalty`, `function_call`, `functions`, `logit_bias`, `logprobs`,
`metadata`, `modalities`, `moderation`, `parallel_tool_calls`, `prediction`,
`presence_penalty`, `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`,
`reasoning_effort`, `response_format`, `safety_identifier`, `seed`, `service_tier`, `store`,
`stream_options`, `tool_choice`, `tools`, `top_logprobs`, `verbosity`, `web_search_options`.

Unsupported message fields: `audio`, `function_call`, `name`, `refusal`, `tool_call_id`,
`tool_calls`.

Unsupported values, rejected with `unsupported_value`: `stream: true`, `n` greater than 1,
and array ("content parts") message content. The `tool` and `function` roles are rejected
with `invalid_value`.

In practice this means no streaming, tool calling, multimodal input or structured outputs.

## Chat completion response

```json
{
  "id": "chatcmpl-123",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "demo",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Hi there", "refusal": null},
      "finish_reason": "stop",
      "logprobs": null
    }
  ],
  "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
  "relay": {"request_id": "req_1", "provider": "mock", "upstream_model": "mock-small"}
}
```

- `finish_reason` is one of `stop`, `length`, `content_filter`.
- `relay` is the only non-OpenAI field. All gateway-specific metadata lives inside it.

## Errors

Every error response uses the OpenAI envelope, with all four fields always present:

```json
{
  "error": {
    "message": "Unsupported parameter: 'tools' is not supported by this gateway.",
    "type": "invalid_request_error",
    "param": "tools",
    "code": "unsupported_parameter"
  }
}
```

| Status | `type` | `code` | Cause |
|---|---|---|---|
| 400 | `invalid_request_error` | `missing_required_parameter` | Required field absent |
| 400 | `invalid_request_error` | `invalid_type` | Wrong JSON type; values are never coerced |
| 400 | `invalid_request_error` | `invalid_value` | Right type, value out of range or not allowed |
| 400 | `invalid_request_error` | `unsupported_parameter` | OpenAI parameter Relay does not implement |
| 400 | `invalid_request_error` | `unsupported_value` | Supported parameter, unsupported value |
| 400 | `invalid_request_error` | `unknown_parameter` | Field that is not an OpenAI parameter |
| 400 | `invalid_request_error` | `null` | Body missing or not valid JSON |
| 404 | `invalid_request_error` | `null` | Unknown URL |
| 405 | `invalid_request_error` | `null` | Method not allowed (`Allow` header is set) |
| 500 | `server_error` | `null` | Unhandled failure; no internal detail is exposed |

`param` is a path to the offending field, for example `messages[0].content`.

## Deliberate deviations from OpenAI

- **Unsupported parameters are rejected, never ignored**, so a request cannot succeed
  while silently dropping behaviour the caller asked for.
- **Only the first validation problem is reported** per response.
- **`max_tokens` and `max_completion_tokens` are interchangeable.** Sending both with
  different values is an error.
- **Request content is never echoed** in error messages.
- **Error `code` values follow OpenAI's naming but are Relay's own.** The envelope shape
  and HTTP status codes are what clients should rely on; exact `message` and `code`
  strings are not guaranteed to match OpenAI's for the same mistake.
- **The response carries a `relay` object** that OpenAI responses do not have.
