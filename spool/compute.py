"""Run-scoped inference. Compute owns model processes, never agents or messages."""

import os
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Inference:
    """One endpoint pool per distinct model. Slots apply to each replica."""

    routes: Mapping[str, str]
    slots: int = 128
    backend: Backend = "vllm"

    def validate(self, models):
        validate_backend(self.backend, models)
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("Invalid inference configuration")
        if not self.routes or set(self.routes) != set(models.values()):
            raise ValueError("Provide exactly one endpoint pool per requested model.")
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

    @asynccontextmanager
    async def connect(self, models):
        routes = (
            dict.fromkeys(models.values(), self.base_url)
            if isinstance(self.base_url, str)
            else dict(self.base_url)
        )
        yield Inference(routes, self.slots, self.backend)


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
    backend = os.getenv("SPOOL_BACKEND") or "vllm"
    validate_backend(backend, models)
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
