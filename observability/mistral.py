"""Mistral chat calls traced as Langfuse generations.

    from observability import chat

    response = chat(name="generate-answer", model="mistral-small-latest", messages=[...])

`name` says what the step does, verb first, and stays the same from one run to the next
("classify-question", "generate-answer"): evaluators, dashboards and filters select
generations by name. Keep the model and per-request values out of it; the model is
recorded on its own.

Each generation records:
  - input: the messages sent, plus the tool definitions when tools are given;
  - the model that answered, and the request parameters (temperature, max_tokens, ...);
  - output: the reply, with its thinking and tool calls;
  - token usage, with cached prompt tokens in their own bucket, so cost is not overstated;
  - metadata: finish reason, Mistral response id, model requested;
  - level WARNING when the reply was cut (max_tokens or context window), ERROR on exceptions.

The other keyword arguments go to the Mistral client unchanged.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from langfuse import observe
from mistralai.client import Mistral

from .tracing import langfuse

# Request arguments that configure the HTTP call, not the model: not recorded as parameters.
TRANSPORT_ARGS = {"retries", "server_url", "timeout_ms", "http_headers"}
TRUNCATED = {"length": "Reply cut at max_tokens", "model_length": "Reply cut at the context window"}

_default_client: Optional[Mistral] = None


def mistral_client() -> Mistral:
    """The shared Mistral client, created on first use from MISTRAL_API_KEY."""
    global _default_client
    if _default_client is None:
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set: add it to .env (see .env.example).")
        _default_client = Mistral(api_key=api_key)
    return _default_client


@observe(as_type="generation", capture_input=False, capture_output=False)
def chat(*, name: str, client: Optional[Mistral] = None, **kwargs: Any):
    """client.chat.complete(**kwargs), traced as a generation called `name`."""
    _record_request(name, kwargs)
    response = (client or mistral_client()).chat.complete(**kwargs)
    _record_response(response, kwargs.get("model"))
    return response


@observe(as_type="generation", capture_input=False, capture_output=False)
async def chat_async(*, name: str, client: Optional[Mistral] = None, **kwargs: Any):
    """await client.chat.complete_async(**kwargs), traced as a generation called `name`."""
    _record_request(name, kwargs)
    response = await (client or mistral_client()).chat.complete_async(**kwargs)
    _record_response(response, kwargs.get("model"))
    return response


@observe(as_type="generation", capture_input=False, capture_output=False)
def stream_chat(*, name: str, client: Optional[Mistral] = None, **kwargs: Any) -> Iterator[str]:
    """client.chat.stream(**kwargs), traced as one generation called `name`. Yields the reply text.

    The generation ends when the stream is consumed, and records the time to first token.
    Thinking and tool calls are not yielded but are recorded in the output.
    """
    _record_request(name, kwargs)
    text, thinking, tool_calls = [], [], []
    model = usage = finish_reason = None
    started = False
    try:
        for event in (client or mistral_client()).chat.stream(**kwargs):
            chunk = event.data
            if not started:
                started = True
                langfuse.update_current_generation(completion_start_time=datetime.now(timezone.utc))
            model = chunk.model or model
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            content = choice.delta.content
            parts = [content] if isinstance(content, str) else (content or [])
            for part in parts:
                if isinstance(part, str):
                    piece = part
                elif getattr(part, "type", None) == "thinking":
                    thinking.extend(t.text for t in part.thinking if getattr(t, "text", None))
                    continue
                else:
                    piece = getattr(part, "text", None)
                if piece:
                    text.append(piece)
                    yield piece
            tool_calls.extend(choice.delta.tool_calls or [])
    finally:
        # Also runs when the caller stops reading early: the generation keeps what arrived.
        if started:
            _record_stream_reply(text, thinking, tool_calls, model, usage, finish_reason, kwargs)


def _record_stream_reply(text, thinking, tool_calls, model, usage, finish_reason, kwargs) -> None:
    reply: Any = "".join(text)
    if thinking:
        reply = [
            {"type": "thinking", "thinking": [{"type": "text", "text": "".join(thinking)}]},
            {"type": "text", "text": reply},
        ]
    message = {"role": "assistant", "content": reply}
    if tool_calls:
        message["tool_calls"] = [_tool_call(call) for call in tool_calls]
    _record_reply(
        output=message,
        model=model or kwargs.get("model"),
        usage=usage,
        finish_reason=finish_reason,
        requested_model=kwargs.get("model"),
    )


def _record_request(name: str, kwargs: dict) -> None:
    messages = [_message(m) for m in kwargs.get("messages", [])]
    tools = kwargs.get("tools")
    parameters = {}
    for key, value in kwargs.items():
        if key in ("model", "messages", "tools") or key in TRANSPORT_ARGS or value is None:
            continue
        value = _plain(value)
        parameters[key] = value if isinstance(value, (str, int, float, bool)) else json.dumps(value)
    langfuse.update_current_generation(
        name=name,
        # Same shape as Langfuse's OpenAI integration, which the Messages tab reads.
        input={"tools": [_plain(t) for t in tools], "messages": messages} if tools else messages,
        model=kwargs.get("model"),
        model_parameters=parameters,
    )


def _record_response(response: Any, requested_model: Optional[str]) -> None:
    choices = response.choices or []
    replies = [_message(c.message) for c in choices]
    _record_reply(
        output=replies[0] if len(replies) == 1 else replies,
        model=response.model or requested_model,
        usage=response.usage,
        finish_reason=choices[0].finish_reason if choices else None,
        requested_model=requested_model,
        response_id=response.id,
    )


def _record_reply(*, output, model, usage, finish_reason, requested_model, response_id=None) -> None:
    update: dict[str, Any] = {
        "output": output,
        "model": model,  # the model that answered, e.g. mistral-small-2506 for mistral-small-latest
        "usage_details": _usage(usage),
        "metadata": {
            "finish_reason": finish_reason,
            "requested_model": requested_model,
            "mistral_response_id": response_id,
        },
    }
    if finish_reason in TRUNCATED:
        update.update(level="WARNING", status_message=TRUNCATED[finish_reason])
    langfuse.update_current_generation(**update)


def _usage(usage: Any) -> Optional[dict]:
    """Token counts as separate buckets. Mistral counts cached tokens inside prompt_tokens."""
    if not usage:
        return None
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None) or 0
    details = {"input": (usage.prompt_tokens or 0) - cached, "output": usage.completion_tokens or 0}
    if cached:
        details["input_cached_tokens"] = cached
    return details


def _plain(obj: Any) -> Any:
    """A Mistral SDK object as JSON-ready data; anything else unchanged."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True, by_alias=True)
    return obj


def _message(message: Any) -> dict:
    """A chat message in OpenAI chat format, which Langfuse reads into the Messages tab.

    Mistral uses the same roles and fields; thinking chunks are kept as Mistral sends them.
    """
    message = dict(_plain(message))
    if message.get("prefix") is False:
        del message["prefix"]
    if message.get("tool_calls"):
        message["tool_calls"] = [_tool_call(call) for call in message["tool_calls"]]
    return message


def _tool_call(call: Any) -> dict:
    """A tool call in OpenAI chat format, with the arguments as a JSON string."""
    call = _plain(call)
    function = _plain(call.get("function") or {})
    arguments = function.get("arguments")
    return {
        "id": call.get("id"),
        "type": "function",
        "function": {
            "name": function.get("name"),
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }
