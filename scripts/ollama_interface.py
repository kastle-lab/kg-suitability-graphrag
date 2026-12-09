"""Capability-complete wrapper around the official Ollama Python SDK."""

from __future__ import annotations

import copy
import base64
import dataclasses
import itertools
import inspect
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import httpx
from ollama import AsyncClient, Client, ResponseError


# Possible LLM hosts which can contain an Ollama server. Uncomment the server
# you need. Keep connection and API-key configuration here for now.
# -----------------------------------------------------------------------------
OLLAMA_HOST = "<OLLAMA_SERVER_ADDRESS>" 
CLOUD_HOST = "https://ollama.com"

DEFAULT_TIMEOUT = 24 * 60 * 60
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2

# Omit num_ctx by default: Ollama chooses a context that fits the server's VRAM.
# Set OLLAMA_NUM_CTX only for a deliberate per-request override.
DEFAULT_OPTIONS: dict[str, Any] = {
    "temperature": 0.8,
    "top_p": 0.9,
    "top_k": 40,
    "num_predict": -1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.1,
    "stop": [],
}

# Research usage cookbook
# =======================
# All calls use OLLAMA_HOST above. Supply `options` to override DEFAULT_OPTIONS
# per run; include a fixed `seed` for reproducible sampling.
#
# Basic chat (returns an Ollama response; read response.message.content):
# response = chat_with_model(
#     "qwen3:8b", [{"role": "user", "content": "Summarize this abstract."}],
#     options={"temperature": 0.2, "seed": 42, "num_predict": 512},
# )
#
# Structured output, thinking, and vision:
# schema = {"type": "object", "properties": {"label": {"type": "string"}},
#           "required": ["label"]}
# response = chat_with_model("gemma4", [{"role": "user", "content": "Classify."}],
#                            format=schema, think=False)
# response = chat_with_model("gemma4", [{"role": "user", "content": "Describe."}],
#                            image_paths=["/absolute/path/to/image.png"], think=True)
#
# Text-only streaming preserves the original interface. For thinking, tool-call,
# log-probability, and final usage events, use stream_chat_events instead:
# for text in chat_with_model("qwen3:8b", messages, stream=True): print(text, end="")
# for event in stream_chat_events("qwen3:8b", messages, think=True): print(event)
#
# Completion/FIM, image generation, and embeddings:
# completion = generate_with_model("qwen3:8b", "Draft a methods paragraph", raw=False)
# fim = generate_with_model("coder-model", "def f():", suffix="\n    return result")
# image = generate_image("image-model", "A labeled microscopy diagram", width=1024, height=1024)
# vectors = embed_text("embeddinggemma", ["control sample", "treated sample"])
#
# Inspect a model and its actual allocated context before a large experiment:
# details = show_model("qwen3:8b")
# running = list_running_models()
# available = get_ollama_models()
#
# Reproducible experiment record and JSONL artifact:
# config = ExperimentConfig(
#     name="temperature-study", model="qwen3:8b",
#     options={"temperature": 0.2, "seed": 42, "num_predict": 512},
#     metadata={"dataset": "pilot-v1", "researcher": "name"},
# )
# record = run_experiment(config, messages, artifact_path="artifacts/pilot.jsonl")
# sweep = run_parameter_grid(
#     config, messages, {"temperature": [0.0, 0.2, 0.8], "seed": [1, 2, 3]},
#     artifact_path="artifacts/temperature-grid.jsonl",
# )  # failures are recorded and the sweep continues
#
# Tool-use experiments execute only handlers explicitly supplied by the caller:
# response = chat_with_tools("qwen3:8b", messages, tools=[tool_schema],
#                            handlers={"lookup_sample": lookup_sample})
#
# Async experiments have the same official SDK surface:
# response = await async_chat_with_model("qwen3:8b", messages, options={"seed": 42})
# vectors = await async_embed_text("embeddinggemma", ["sample A", "sample B"])
# async_client = get_async_client()  # e.g. await async_client.ps(); await async_client.close()
#
# Optional cloud/compatibility studies:
# usage = cloud_usage("7d")  # requires OLLAMA_API_KEY
# balance = cloud_balance()
# openai_result = openai_chat_completions({"model": "qwen3:8b", "messages": messages})
# anthropic_result = anthropic_messages({"model": "qwen3:8b", "max_tokens": 256, "messages": messages})


def _make_client(timeout: float | None = None) -> Client:
    """Create a client with a genuine HTTP timeout, rather than a worker thread."""
    return Client(host=OLLAMA_HOST, timeout=DEFAULT_TIMEOUT if timeout is None else timeout)


def get_async_client(timeout: float | None = None) -> AsyncClient:
    """Return the official AsyncClient, which exposes every async SDK endpoint."""
    return AsyncClient(host=OLLAMA_HOST, timeout=DEFAULT_TIMEOUT if timeout is None else timeout)


# Retained for callers that import the original module-level client.
client = _make_client()


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from either SDK Pydantic responses or mapping responses."""
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _response_error_status(exc: Exception) -> int | None:
    return getattr(exc, "status_code", None)


def _is_retryable(exc: Exception) -> bool:
    """Retry transient HTTP failures, connection failures, and rate limits."""
    status = _response_error_status(exc)
    if status in {429, 500, 502, 503, 504}:
        return True
    return not isinstance(exc, ResponseError)


def _num_ctx_from_options(options: Mapping[str, Any]) -> int | None:
    value = options.get("num_ctx", os.getenv("OLLAMA_NUM_CTX"))
    if value is None:
        return None
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("num_ctx must be a positive integer") from exc
    if value <= 0:
        raise ValueError("num_ctx must be a positive integer")
    return value


def _retry_call(call: Callable[[], Any], *, options: dict[str, Any]) -> Any:
    """Call once per retry, with conservative integer context backoff if needed."""
    current_ctx = _num_ctx_from_options(options)
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            return call()
        except Exception as exc:
            last_error = exc
            if not _is_retryable(exc) or attempt == MAX_RETRIES - 1:
                raise
            if current_ctx and current_ctx > 16_384 and _response_error_status(exc) in {500, 502}:
                current_ctx = max(16_384, current_ctx // 2)
                options["num_ctx"] = current_ctx
            time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
    raise last_error  # pragma: no cover


def _method_kwargs(method: Callable[..., Any], values: dict[str, Any]) -> dict[str, Any]:
    """Validate optional SDK features against the installed client version."""
    supported = inspect.signature(method).parameters
    unsupported = [name for name, value in values.items() if value is not None and name not in supported]
    if unsupported:
        raise RuntimeError(
            f"Installed ollama package does not support: {', '.join(unsupported)}. "
            "Upgrade it with `python -m pip install -U ollama`."
        )
    return {name: value for name, value in values.items() if value is not None and name in supported}


def get_ollama_models(timeout: float | None = None) -> list[str]:
    """Return model identifiers available on the configured server."""
    models_info = list_models(timeout)
    return [_field(model, "model", _field(model, "name")) for model in _field(models_info, "models", [])]


def list_models(timeout: float | None = None) -> Any:
    current_client = _make_client(timeout)
    return _http_fallback(current_client.list, method="GET", path="/api/tags", timeout=timeout or DEFAULT_TIMEOUT)


def show_model(model_name: str, timeout: float | None = None) -> Any:
    """Return capabilities, context metadata, template, and thinking controls."""
    current_client = _make_client(timeout)
    return _http_fallback(lambda: current_client.show(model_name), method="POST", path="/api/show",
                          payload={"model": model_name}, timeout=timeout or DEFAULT_TIMEOUT)


def list_running_models(timeout: float | None = None) -> Any:
    """Return loaded models, allocated context, VRAM use, and expiry."""
    current_client = _make_client(timeout)
    return _http_fallback(current_client.ps, method="GET", path="/api/ps", timeout=timeout or DEFAULT_TIMEOUT)


def _messages_with_images(messages: Sequence[Mapping[str, Any]], image_paths: Sequence[str | Path] | None) -> list[dict[str, Any]]:
    final_messages = copy.deepcopy(list(messages))
    if not final_messages:
        raise ValueError("messages must contain at least one message")
    if not image_paths:
        return final_messages

    images: list[str] = []
    for path in image_paths:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        images.append(str(file_path))  # The SDK encodes paths for the REST API.

    for message in reversed(final_messages):
        if message.get("role") == "user":
            message["images"] = [*message.get("images", []), *images]
            return final_messages
    raise ValueError("image_paths requires at least one user message")


def stream_chat_events(
    model_name: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    options: Mapping[str, Any] | None = None,
    image_paths: Sequence[str | Path] | None = None,
    tools: Sequence[Any] | None = None,
    format: Any = None,
    think: bool | str | None = None,
    keep_alive: float | str | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    timeout: float | None = None,
) -> Iterator[Any]:
    """Yield native chunks, including thinking, tool calls, and final usage."""
    final_options = {**DEFAULT_OPTIONS, **(options or {})}
    current_client = _make_client(timeout)
    kwargs = _method_kwargs(current_client.chat, {
        "model": model_name, "messages": _messages_with_images(messages, image_paths),
        "tools": tools, "stream": True, "think": think, "format": format,
        "options": final_options, "keep_alive": keep_alive,
        "logprobs": logprobs, "top_logprobs": top_logprobs,
    })
    # Retrying after output starts can duplicate text or tool calls. The HTTP
    # fallback is therefore allowed only before the first event is emitted.
    yield from _stream_with_http_fallback(
        lambda: current_client.chat(**kwargs), method="POST", path="/api/chat",
        payload=kwargs, timeout=timeout or DEFAULT_TIMEOUT,
    )


def chat_with_model(
    model_name: str,
    messages: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
    image_paths: Sequence[str | Path] | None = None,
    stream: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    tools: Sequence[Any] | None = None,
    format: Any = None,
    think: bool | str | None = None,
    keep_alive: float | str | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
) -> Any | Iterator[str]:
    """Chat with native tools, vision, JSON schemas, thinking, and retries.

    Non-streaming calls return the SDK ChatResponse. Streaming retains the
    original iterator-of-text-fragments behavior; use stream_chat_events when
    thinking, tool calls, logprobs, or usage metrics are needed.
    """
    if stream:
        def text_stream() -> Iterator[str]:
            for chunk in stream_chat_events(
                model_name, messages, options=options, image_paths=image_paths,
                tools=tools, format=format, think=think, keep_alive=keep_alive,
                logprobs=logprobs, top_logprobs=top_logprobs, timeout=timeout,
            ):
                content = _field(_field(chunk, "message", {}), "content", "")
                if content:
                    yield content
        return text_stream()

    final_options = {**DEFAULT_OPTIONS, **(options or {})}
    current_client = _make_client(timeout)
    kwargs = _method_kwargs(current_client.chat, {
        "model": model_name, "messages": _messages_with_images(messages, image_paths),
        "tools": tools, "stream": False, "think": think, "format": format,
        "options": final_options, "keep_alive": keep_alive,
        "logprobs": logprobs, "top_logprobs": top_logprobs,
    })
    return _http_fallback(
        lambda: _retry_call(lambda: current_client.chat(**kwargs), options=final_options),
        method="POST", path="/api/chat", payload=kwargs, timeout=timeout,
    )


async def async_chat_with_model(
    model_name: str,
    messages: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
    image_paths: Sequence[str | Path] | None = None,
    stream: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    **kwargs: Any,
) -> Any:
    """Async equivalent of chat_with_model; streaming returns an async iterator."""
    final_options = {**DEFAULT_OPTIONS, **(options or {})}
    current_client = get_async_client(timeout)
    request = _method_kwargs(current_client.chat, {
        "model": model_name, "messages": _messages_with_images(messages, image_paths),
        "options": final_options, "stream": stream, **kwargs,
    })
    return await current_client.chat(**request)


async def async_generate_with_model(
    model_name: str, prompt: str, *, options: Mapping[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT, **kwargs: Any,
) -> Any:
    """Async generation; pass the same optional fields as generate_with_model."""
    current_client = get_async_client(timeout)
    request = _method_kwargs(current_client.generate, {
        "model": model_name, "prompt": prompt,
        "options": {**DEFAULT_OPTIONS, **(options or {})}, **kwargs,
    })
    return await current_client.generate(**request)


async def async_embed_text(
    model_name: str, input: str | Sequence[str], *, timeout: float = DEFAULT_TIMEOUT,
    **kwargs: Any,
) -> Any:
    """Async embedding; other AsyncClient methods are available via get_async_client."""
    return await get_async_client(timeout).embed(model=model_name, input=input, **kwargs)


def chat_with_tools(
    model_name: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Any],
    handlers: Mapping[str, Callable[..., Any]],
    *,
    max_rounds: int = 8,
    **kwargs: Any,
) -> Any:
    """Run caller-provided tools until the model returns a final chat response.

    Only functions explicitly supplied in `handlers` can run. Tool exceptions are
    returned to the model as text instead of being silently ignored.
    """
    conversation: list[Any] = copy.deepcopy(list(messages))
    for _ in range(max_rounds):
        response = chat_with_model(model_name, conversation, tools=tools, **kwargs)
        message = _field(response, "message")
        calls = _field(message, "tool_calls", []) or []
        if not calls:
            return response
        conversation.append(message)
        for call in calls:
            function = _field(call, "function", {})
            name = _field(function, "name")
            arguments = _field(function, "arguments", {}) or {}
            handler = handlers.get(name)
            if handler is None:
                result = f"No handler is registered for tool {name!r}."
            else:
                try:
                    result = handler(**arguments)
                except Exception as exc:
                    result = f"Tool {name!r} failed: {type(exc).__name__}: {exc}"
            conversation.append({"role": "tool", "tool_name": name, "content": str(result)})
    raise RuntimeError(f"Tool loop exceeded max_rounds={max_rounds}")


def generate_with_model(
    model_name: str, prompt: str, *, options: Mapping[str, Any] | None = None,
    images: Sequence[str | Path] | None = None, suffix: str | None = None,
    system: str | None = None, template: str | None = None,
    context: Sequence[int] | None = None, format: Any = None,
    think: bool | str | None = None, raw: bool | None = None,
    keep_alive: float | str | None = None, stream: bool = False,
    logprobs: bool | None = None, top_logprobs: int | None = None,
    width: int | None = None, height: int | None = None, steps: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Use completion, FIM, raw prompts, vision, logprobs, or image generation."""
    final_options = {**DEFAULT_OPTIONS, **(options or {})}
    current_client = _make_client(timeout)
    kwargs = _method_kwargs(current_client.generate, {
        "model": model_name, "prompt": prompt, "suffix": suffix, "system": system,
        "template": template, "context": context, "format": format, "think": think,
        "raw": raw, "images": [str(Path(path)) for path in images] if images else None,
        "options": final_options, "keep_alive": keep_alive, "stream": stream,
        "logprobs": logprobs, "top_logprobs": top_logprobs,
        "width": width, "height": height, "steps": steps,
    })
    if stream:
        return _stream_with_http_fallback(
            lambda: current_client.generate(**kwargs), method="POST", path="/api/generate",
            payload=kwargs, timeout=timeout,
        )
    return _http_fallback(
        lambda: _retry_call(lambda: current_client.generate(**kwargs), options=final_options),
        method="POST", path="/api/generate", payload=kwargs, timeout=timeout,
    )


def generate_image(
    model_name: str, prompt: str, *, width: int | None = None,
    height: int | None = None, steps: int | None = None,
    options: Mapping[str, Any] | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Generate an image with a compatible model using Ollama's generate API."""
    return generate_with_model(
        model_name, prompt, width=width, height=height, steps=steps,
        options=options, timeout=timeout,
    )


def embed_text(
    model_name: str, input: str | Sequence[str], *, truncate: bool | None = None,
    dimensions: int | None = None, options: Mapping[str, Any] | None = None,
    keep_alive: float | str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Create one or many embeddings through the modern `/api/embed` endpoint."""
    current_client = _make_client(timeout)
    payload = {"model": model_name, "input": input, "truncate": truncate,
               "dimensions": dimensions, "options": options, "keep_alive": keep_alive}
    return _http_fallback(
        lambda: current_client.embed(**{key: value for key, value in payload.items() if value is not None}),
        method="POST", path="/api/embed", payload=payload, timeout=timeout,
    )


def legacy_embeddings(
    model_name: str, prompt: str, *, options: Mapping[str, Any] | None = None,
    keep_alive: float | str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Compatibility wrapper for the older single-prompt `/api/embeddings` API."""
    current_client = _make_client(timeout)
    payload = {"model": model_name, "prompt": prompt, "options": options, "keep_alive": keep_alive}
    return _http_fallback(
        lambda: current_client.embeddings(**{key: value for key, value in payload.items() if value is not None}),
        method="POST", path="/api/embeddings", payload=payload, timeout=timeout,
    )


def web_search(query: str, max_results: int = 3, timeout: float = DEFAULT_TIMEOUT) -> Any:
    current_client = _make_client(timeout)
    payload = {"query": query, "max_results": max_results}
    return _http_fallback(lambda: current_client.web_search(**payload), method="POST",
                          path="/api/web_search", payload=payload, timeout=timeout,
                          base_url=CLOUD_HOST)


def web_fetch(url: str, timeout: float = DEFAULT_TIMEOUT) -> Any:
    current_client = _make_client(timeout)
    return _http_fallback(lambda: current_client.web_fetch(url), method="POST",
                          path="/api/web_fetch", payload={"url": url}, timeout=timeout,
                          base_url=CLOUD_HOST)


def pull_model(model_name: str, *, insecure: bool = False, stream: bool = False, timeout: float = DEFAULT_TIMEOUT) -> Any:
    return _make_client(timeout).pull(model_name, insecure=insecure, stream=stream)


def push_model(model_name: str, *, insecure: bool = False, stream: bool = False, timeout: float = DEFAULT_TIMEOUT) -> Any:
    return _make_client(timeout).push(model_name, insecure=insecure, stream=stream)


def create_model(model_name: str, **kwargs: Any) -> Any:
    """Create a local model; kwargs mirror Client.create (from_, files, adapters)."""
    return client.create(model_name, **kwargs)


def create_blob(path: str | Path, timeout: float = DEFAULT_TIMEOUT) -> str:
    """Upload a blob for model creation without loading it all into a request body."""
    return _make_client(timeout).create_blob(path)


def copy_model(source: str, destination: str, timeout: float = DEFAULT_TIMEOUT) -> Any:
    return _make_client(timeout).copy(source, destination)


def delete_model(model_name: str, timeout: float = DEFAULT_TIMEOUT) -> Any:
    return _make_client(timeout).delete(model_name)


def system_one(
    model_name: str, state: Any, questions: Mapping[str, Any], *,
    keep_alive: float | str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Call System One when supported by ollama-python >= 0.6.3 and the server."""
    current_client = _make_client(timeout)
    method = getattr(current_client, "systemone", None)
    if method is None:
        raise RuntimeError("System One requires ollama-python >= 0.6.3.")
    return method(model=model_name, state=state, questions=questions, keep_alive=keep_alive)


def _api_headers(api_key: str | None = None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    key = api_key or os.getenv("OLLAMA_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if extra:
        headers.update(extra)
    return headers


def _url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    normalized_path = path.lstrip("/")
    if base.endswith("/v1") and normalized_path.startswith("v1/"):
        normalized_path = normalized_path[3:]
    return f"{base}/{normalized_path}"


def _json_request(
    method: str, path: str, *, base_url: str, timeout: float = DEFAULT_TIMEOUT,
    api_key: str | None = None, params: Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    with httpx.Client(timeout=timeout) as http_client:
        response = http_client.request(
            method, _url(base_url, path), params=params, json=payload,
            headers=_api_headers(api_key, headers),
        )
        response.raise_for_status()
        return response.json()


def _stream_json_request(
    method: str, path: str, *, base_url: str, timeout: float = DEFAULT_TIMEOUT,
    api_key: str | None = None, payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield JSON event objects from OpenAI SSE or Ollama-compatible streams."""
    with httpx.Client(timeout=timeout) as http_client:
        with http_client.stream(
            method, _url(base_url, path), json=payload,
            headers=_api_headers(api_key, headers),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = line[6:] if line.startswith("data: ") else line
                if data == "[DONE]":
                    return
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    continue


def _jsonable(value: Any) -> Any:
    """Convert SDK/Pydantic values to the JSON values accepted by raw endpoints."""
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(exclude_none=True))
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _http_fallback(
    sdk_call: Callable[[], Any], *, method: str, path: str,
    payload: Mapping[str, Any] | None = None, stream: bool = False,
    timeout: float = DEFAULT_TIMEOUT, base_url: str = OLLAMA_HOST,
) -> Any:
    """Use the SDK first, then retry through the raw Ollama HTTP endpoint.

    The raw path is useful when a client-side request/parser failure occurs. It
    cannot make an unavailable server available, but it preserves the original
    exception as the cause when both transports fail.
    """
    try:
        return sdk_call()
    except Exception as sdk_error:
        # Invalid requests and missing models have a useful definitive SDK error.
        if isinstance(sdk_error, ResponseError) and _response_error_status(sdk_error) in {400, 401, 403, 404}:
            raise
        try:
            if stream:
                return _stream_json_request(method, path, base_url=base_url,
                                            payload=_jsonable(payload), timeout=timeout)
            return _json_request(method, path, base_url=base_url,
                                 payload=_jsonable(payload), timeout=timeout)
        except Exception as http_error:
            raise RuntimeError(
                f"SDK and HTTP fallback both failed for {method} {path}: {http_error}"
            ) from sdk_error


def _stream_with_http_fallback(
    sdk_stream: Callable[[], Iterator[Any]], *, method: str, path: str,
    payload: Mapping[str, Any], timeout: float = DEFAULT_TIMEOUT,
) -> Iterator[Any]:
    """Fall back before the first streamed event; never duplicate partial output."""
    emitted = False
    try:
        for event in sdk_stream():
            emitted = True
            yield event
    except Exception:
        if emitted:
            raise
        yield from _stream_json_request(method, path, base_url=OLLAMA_HOST,
                                        payload=_jsonable(payload), timeout=timeout)


def server_version(timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Return the configured Ollama server's version from `/api/version`."""
    return _json_request("GET", "/api/version", base_url=OLLAMA_HOST, timeout=timeout)


def cloud_usage(
    range: str = "24h", *, api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Return direct-cloud usage for `24h`, `7d`, or `30d`."""
    if range not in {"24h", "7d", "30d"}:
        raise ValueError("range must be one of: 24h, 7d, 30d")
    return _json_request("GET", "/api/usage", base_url=CLOUD_HOST, api_key=api_key,
                         params={"range": range}, timeout=timeout)


def cloud_balance(*, api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Return remaining included and purchased direct-cloud credits."""
    return _json_request("GET", "/api/balance", base_url=CLOUD_HOST,
                         api_key=api_key, timeout=timeout)


def openai_chat_completions(
    payload: Mapping[str, Any], *, base_url: str | None = None,
    api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """Use Ollama's `/v1/chat/completions` compatibility endpoint directly."""
    target = base_url or OLLAMA_HOST
    if payload.get("stream"):
        return _stream_json_request("POST", "/v1/chat/completions", base_url=target,
                                    api_key=api_key, payload=payload, timeout=timeout)
    return _json_request("POST", "/v1/chat/completions", base_url=target,
                         api_key=api_key, payload=payload, timeout=timeout)


def openai_responses(
    payload: Mapping[str, Any], *, base_url: str | None = None,
    api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """Use Ollama's compatible stateless `/v1/responses` endpoint directly."""
    target = base_url or OLLAMA_HOST
    if payload.get("stream"):
        return _stream_json_request("POST", "/v1/responses", base_url=target,
                                    api_key=api_key, payload=payload, timeout=timeout)
    return _json_request("POST", "/v1/responses", base_url=target,
                         api_key=api_key, payload=payload, timeout=timeout)


def anthropic_messages(
    payload: Mapping[str, Any], *, base_url: str | None = None,
    api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """Use Ollama's `/v1/messages` Anthropic-compatible endpoint directly."""
    target = base_url or OLLAMA_HOST
    headers = {"anthropic-version": "2023-06-01"}
    # Local Ollama ignores this placeholder. Cloud requests receive a bearer key.
    if not api_key and not os.getenv("OLLAMA_API_KEY") and target.rstrip("/") != CLOUD_HOST:
        headers["x-api-key"] = "ollama"
    if payload.get("stream"):
        return _stream_json_request("POST", "/v1/messages", base_url=target,
                                    api_key=api_key, payload=payload, headers=headers,
                                    timeout=timeout)
    return _json_request("POST", "/v1/messages", base_url=target, api_key=api_key,
                         payload=payload, headers=headers, timeout=timeout)


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """Reproducible settings shared by one or more scientific model runs."""

    name: str
    model: str
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    think: bool | str | None = None
    format: Any = None
    keep_alive: float | str | None = None
    timeout: float = DEFAULT_TIMEOUT
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ExperimentRecord:
    """A JSON-serializable record of one request, response, or handled failure."""

    id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    config: dict[str, Any]
    messages: list[dict[str, Any]]
    response: Any | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(dataclasses.asdict(self))


def run_experiment(
    config: ExperimentConfig,
    messages: Sequence[Mapping[str, Any]],
    *,
    artifact_path: str | Path | None = None,
    raise_on_error: bool = False,
) -> ExperimentRecord:
    """Run and optionally persist one fully reproducible chat experiment."""
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    try:
        response = chat_with_model(
            config.model, messages, options=config.options, think=config.think,
            format=config.format, keep_alive=config.keep_alive, timeout=config.timeout,
        )
        error = None
    except Exception as exc:
        response = None
        error = f"{type(exc).__name__}: {exc}"
        if raise_on_error:
            raise
    finished = datetime.now(timezone.utc)
    record = ExperimentRecord(
        id=str(uuid4()), started_at=started.isoformat(), finished_at=finished.isoformat(),
        duration_seconds=time.perf_counter() - clock,
        config=_jsonable(dataclasses.asdict(config)),
        messages=_jsonable(copy.deepcopy(list(messages))),
        response=_jsonable(response), error=error,
    )
    if artifact_path:
        append_experiment_record(artifact_path, record)
    return record


def append_experiment_record(path: str | Path, record: ExperimentRecord | Mapping[str, Any]) -> None:
    """Append one durable JSONL record; ideal for long unattended parameter sweeps."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = record.to_dict() if isinstance(record, ExperimentRecord) else _jsonable(record)
    with target.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def run_parameter_grid(
    config: ExperimentConfig,
    messages: Sequence[Mapping[str, Any]],
    parameter_grid: Mapping[str, Sequence[Any]],
    *,
    artifact_path: str | Path | None = None,
    raise_on_error: bool = False,
) -> list[ExperimentRecord]:
    """Run every Cartesian combination of options, recording successes and failures."""
    names = list(parameter_grid)
    values = [parameter_grid[name] for name in names]
    records: list[ExperimentRecord] = []
    for combination in itertools.product(*values):
        sweep_options = {**config.options, **dict(zip(names, combination))}
        sweep_config = dataclasses.replace(config, options=sweep_options)
        records.append(run_experiment(
            sweep_config, messages, artifact_path=artifact_path,
            raise_on_error=raise_on_error,
        ))
    return records


def close() -> None:
    """Close the retained module-level HTTP client when the application exits."""
    client.close()
