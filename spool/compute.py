"""Run-scoped inference. Compute owns model processes, never agents or messages."""

import os
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

from .models import LocalModels, model_settings

BACKENDS = ("vllm", "llama", "openai")
Backend = str | dict[str, str]


def validate_backend(backend: Backend, models):
    if isinstance(backend, dict):
        if backend.keys() != set(models.values()):
            raise ValueError("Provide exactly one backend per requested model.")
        values = backend.values()
    else:
        values = (backend,)
    if any(value not in BACKENDS for value in values):
        raise ValueError("Invalid inference backend")


def backend_for(backend: Backend, model: str) -> str:
    return backend[model] if isinstance(backend, dict) else backend


@dataclass(frozen=True, kw_only=True)
class ModelOptions:
    """Overrides for one model across all roles and replicas in a run."""

    max_tokens: int | None = None
    thinking: bool | None = None
    reasoning_effort: str | None = None

    def validate(self, backend):
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer")
        if self.thinking is not None:
            if type(self.thinking) is not bool or backend == "openai":
                raise ValueError("thinking requires a boolean and a llama or vllm backend")
            if self.thinking and self.max_tokens is None:
                raise ValueError("Set max_tokens for reasoning and the final answer")
        if self.reasoning_effort is not None:
            if backend != "openai" or self.reasoning_effort not in ("low", "medium", "high"):
                raise ValueError("Use low, medium or high reasoning_effort with openai")

    def apply(self, body):
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort


def model_settings_log(options):
    return {
        model: {key: value for key, value in vars(settings).items() if value is not None}
        for model, settings in options.items()
    }


@dataclass(frozen=True)
class Inference:
    """One endpoint pool per distinct model. Slots apply to each replica."""

    routes: Mapping[str, str]
    slots: int = 128
    backend: Backend = "vllm"
    options: Mapping[str, ModelOptions] = field(default_factory=dict)

    def validate(self, models):
        validate_backend(self.backend, models)
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("Invalid inference configuration")
        if not self.routes or set(self.routes) != set(models.values()):
            raise ValueError("Provide exactly one endpoint pool per requested model.")
        for model, settings in self.options.items():
            if model not in self.routes or not isinstance(settings, ModelOptions):
                raise ValueError("Provide ModelOptions only for routed models")
            settings.validate(backend_for(self.backend, model))
        for pool in self.routes.values():
            if not isinstance(pool, str):
                raise TypeError("Use comma-separated URLs for each endpoint pool.")
            for url in pool.split(","):
                parts = urlsplit(url.strip())
                if parts.scheme not in ("http", "https") or not parts.hostname:
                    raise ValueError("Expected an HTTP(S) inference endpoint.")


class Compute(Protocol):
    """Connect or start the selected models and release owned resources on exit."""

    def connect(
        self, models: Mapping[str, str]
    ) -> AbstractAsyncContextManager[Inference]:
        """Receive role-to-model assignments. Yield model-to-pool routes."""
        ...


@dataclass(frozen=True)
class VLLM:
    """Use an existing OpenAI-compatible server or independent model pools."""

    base_url: str | Mapping[str, str]
    slots: int = 128
    backend: Backend = "vllm"
    options: Mapping[str, ModelOptions] = field(default_factory=dict)

    @asynccontextmanager
    async def connect(self, models):
        routes = (
            dict.fromkeys(models.values(), self.base_url)
            if isinstance(self.base_url, str)
            else dict(self.base_url)
        )
        yield Inference(routes, self.slots, self.backend, self.options)


class Local:
    """Run private llama.cpp processes for the selected weights only."""

    @asynccontextmanager
    async def connect(self, models):
        local = LocalModels(private_ports=True)
        try:
            await local.ready(models.values())
            yield Inference(
                {model: local.url(model) for model in models.values()},
                slots=3,
                backend="llama",
            )
        finally:
            await local.close()


def remote_settings(models):
    backend = os.getenv("SPOOL_BACKEND", "vllm")
    if backend not in BACKENDS:
        backend = "vllm"
    slots = int(os.getenv("SPOOL_IN_FLIGHT", "3" if backend == "llama" else "128"))
    if any(f"SPOOL_{role.upper()}_BACKEND" in os.environ for role in models):
        backend = model_settings(models, "BACKEND", backend)
    return backend, slots


def default_compute(models, base_url):
    """Preserve the legacy Python API's explicit URL and environment precedence."""
    endpoint = base_url or os.getenv("VLLM_BASE_URL")
    if not endpoint:
        return Local()
    backend, slots = remote_settings(models)
    return VLLM(
        endpoint if base_url is not None else model_settings(models, "URL", endpoint),
        slots=slots,
        backend=backend,
    )
