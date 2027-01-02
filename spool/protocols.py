"""The chat knows about runs. Each protocol owns its participants and turn order."""

import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Protocol

from .board import Board
from .compute import (
    Backend, ModelOptions, backend_for, model_settings_log, validate_backend,
)
from .data import Replay
from .harness import Harness, Spool
from .market_task import PolymarketTask
from .research import SIZE, Usage, discuss, generate
from .roles import PeerRole, Role
from .task import ResearchTools, Task


@dataclass(frozen=True)
class Run:
    data: Replay | Task
    directory: Path
    question: str
    notes: str
    size: int
    base_url: str
    slots: int
    backend: Backend
    progress: Callable[[str, int, int], None]
    seed: int = 102729
    researchers: ResearchTools | None = None
    routes: dict[str, str] | None = None
    options: Mapping[str, ModelOptions] = field(default_factory=dict)

    @cached_property
    def task(self):
        if isinstance(self.data, Task):
            return self.data
        return PolymarketTask(self.data, question=self.question)

    @property
    def text(self):
        return not isinstance(self.task, PolymarketTask)

    def request_text(self):
        parts = [self.question, self.notes]
        if not self.text:
            parts.insert(1, self.task.data.market["url"])
        return "\n".join(parts).strip()


class SwarmProtocol(Protocol):
    name: str
    models: dict[str, str]
    routes: dict[str, str] | None

    def settings(self) -> dict:
        """Return public defaults, bounds and model names, never credentials."""
        ...

    def participants(self, size: int) -> dict:
        """Validate the requested population and return the run header."""
        ...

    async def run(self, request: Run) -> None: ...

    @staticmethod
    def results(path: Path, meta: dict) -> tuple[Board, dict]:
        """Rebuild the answer from a recorded run, independent of current config."""
        ...


class Participants(dict):
    """Bind tools only after the router admits the identity to this run."""

    def __init__(self, bus, researchers, observe):
        super().__init__(user=Harness("user", bus))
        self.bus, self.researchers, self.observe = bus, researchers, observe

    def bind(self, key, *, researcher):
        if key in self:
            raise ValueError("Duplicate participant")
        self[key] = (
            self.researchers(key, self.bus, self.observe)
            if researcher
            else Harness(key, self.bus, self.observe)
        )


class RoleProtocol:
    """Shared inference, tool binding and recording for role-based protocols."""

    def __init__(self, roles, routes=None):
        self.roles = {key: Role(**value) for key, value in roles.items()}
        self.models = {key: role.model for key, role in self.roles.items()}
        self.routes = routes

    def role_settings(self):
        return {
            "models": self.models,
            "channels": {key: role.channels for key, role in self.roles.items()},
        }

    async def run_roles(self, request, network, discussion, researchers, **fields):
        header = self.participants(request.size)
        validate_backend(request.backend, self.models)
        if request.slots < 1:
            raise ValueError("Invalid inference configuration")
        policy = network.policy()
        log = request.directory / "messages.jsonl"
        routes = (
            request.routes
            or self.routes
            or {model: request.base_url for model in self.models.values()}
        )
        usage = Usage()
        counts = Counter()

        def observe(owner, name, args, result):
            counts[name] += 1

        begin = time.monotonic()
        async with Spool.start(
            log,
            list(policy["access"]),
            policy,
            request.base_url,
            slots=request.slots,
            model_routes=routes,
        ) as bus:
            bus.metrics = usage
            bus.backend = request.backend
            bus.options = request.options
            tools = Participants(
                bus, request.researchers or ResearchTools(request.task), observe
            )
            for key in network.roles:
                tools.bind(key, researcher=key in researchers)
            study = discussion(request, network, bus, tools)
            # A dynamic protocol may only know its actual population at completion.
            header.update(await study.execute() or {})

        meta = dict(
            **header,
            protocol=self.name,
            question=request.question,
            notes=request.notes,
            **fields,
            channels=self.settings()["channels"],
            seed=request.seed,
            backend=request.backend,
            model_options=model_settings_log(request.options),
            tools=dict(counts),
            usage=dict(usage.total),
            timings_s=study.timings,
            completed=datetime.now(UTC).isoformat(),
            clock_s=round(time.monotonic() - begin, 3),
        )
        if request.text:
            meta["answer_format"] = "text"
            meta["choices"] = request.task.choices
        board, result = self.results(request.directory, meta)
        meta.update(stats=board.stats, **result)
        (request.directory / "metadata.json").write_text(json.dumps(meta, indent=2))


class StagedDiscussion:
    """A bounded set of tasks per stage. The next stage sees only finished work."""

    def __init__(self, request, network, bus, tools):
        self.run, self.network, self.bus, self.tools = request, network, bus, tools
        self.timings = {}

    async def respond(
        self,
        key,
        prompt,
        index,
        *,
        assess=False,
        budget=None,
        neutral=False,
        final=False,
    ):
        """One text response using the same assigned model, gateway and budget."""
        role = self.network.roles[key]
        system, content, kind = self.run.task.response(
            None if neutral else role, f"You are {key}. {prompt}", assess=assess
        )
        return await generate(
            self.bus,
            key,
            role.model,
            system,
            content,
            kind,
            self.run.seed + index,
            budget=budget,
            choices=self.run.task.choices if final else (),
        )

    async def stage(self, name, jobs, action):
        start = time.monotonic()
        done = 0
        self.run.progress(name, done, len(jobs))
        queue = iter(enumerate(jobs))

        async def worker():
            nonlocal done
            for i, item in queue:
                await action(item, i)
                done += 1
                self.run.progress(name, done, len(jobs))

        async with asyncio.TaskGroup() as group:
            for _ in range(min(len(jobs), self.run.slots * 2)):
                group.create_task(worker())
        self.timings[name] = round(time.monotonic() - start, 3)


class PeerToPeerProtocol:
    name = "peer_to_peer"

    def __init__(self, model=PeerRole.model, agents=16, max_agents=None, **permissions):
        if max_agents is not None and (
            type(max_agents) is not int or max_agents < 2 * SIZE or max_agents % SIZE
        ):
            raise ValueError(
                "Peer max_agents must be a multiple of eight of at least 16."
            )
        self.max_agents = max_agents
        self.role = PeerRole(model=model, **permissions)
        self.agents = agents
        self.models = {"peer": model}
        self.routes = None
        self.participants(agents)

    def settings(self):
        return {
            "size": self.agents,
            "min": 2 * SIZE,
            "max": self.max_agents,
            "step": SIZE,
            "model": self.role.model,
            "models": self.models,
            "channels": {"peer": self.role.channels},
        }

    def participants(self, size):
        if type(size) is not int or size < 2 * SIZE or size % SIZE:
            raise ValueError("Use at least 16 agents in groups of eight.")
        if self.max_agents is not None and size > self.max_agents:
            raise ValueError(f"This host allows up to {self.max_agents:,} peers.")
        return {"agents": size, "model": self.role.model, "models": self.models}

    async def run(self, request):
        routes = request.routes or self.routes
        await discuss(
            request.task,
            request.directory,
            routes[self.role.model] if routes else request.base_url,
            researchers=request.researchers,
            count=request.size,
            seed=request.seed,
            peer=self.role,
            question=request.question,
            notes=request.notes,
            slots=request.slots,
            progress=request.progress,
            control_run=False,
            backend=backend_for(request.backend, self.role.model),
            options=request.options,
        )

    @staticmethod
    def results(path, meta):
        ids = [f"agent-{i:05d}" for i in range(meta["agents"])]
        private = meta.get("private_final", False)
        return Board(
            path / "messages.jsonl",
            ids,
            private_final=private,
            text=meta.get("answer_format") == "text",
        ), {
            "private_final": private,
            "channels": meta.get("channels", {"peer": PeerRole().channels}),
            "models": {"peer": meta["model"]},
        }
