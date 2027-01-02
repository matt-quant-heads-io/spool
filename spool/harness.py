"""The agent-facing boundary. Only decorated methods are callable by tools."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager, nullcontext
from functools import cache, cached_property, partial
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class TruncatedResponse(RuntimeError):
    """The model reached a length limit before finishing its answer."""


class Spool:
    """Multiplex tool and model requests over a run-private Rust pipe."""

    def __init__(self, process):
        self.process = process
        self.waiting = {}
        self.sequence = 0
        self.metrics = None

    async def receive(self):
        try:
            async for line in self.process.stdout:
                reply = json.loads(line)
                future = self.waiting.pop(reply["id"], None)
                if future is None or future.done():
                    continue
                if "error" in reply:
                    if reply.get("error", "").startswith("inference"):
                        future.set_exception(RuntimeError(reply["error"]))
                    else:
                        future.set_exception(ValueError(reply["error"]))
                else:
                    future.set_result(reply["result"])
        finally:
            for future in self.waiting.values():
                if not future.done():
                    future.set_exception(RuntimeError("Spool process stopped"))

    async def request(self, agent, op, *, retry=False, **params):
        if op != "chat":
            return await self._send(agent, op, params)
        model = params["body"].get("model")
        start = time.monotonic()
        try:
            result = await self._send(agent, op, params)
        except (RuntimeError, TimeoutError):
            if self.metrics is not None:
                self.metrics.chat(time.monotonic() - start, None, model=model,
                                  retry=retry, truncated=False, failed=True)
            raise
        truncated = result.get("finish_reason") == "length"
        if self.metrics is not None:
            self.metrics.chat(
                time.monotonic() - start, result.get("usage"),
                model=model, retry=retry, truncated=truncated,
            )
        if truncated:
            raise TruncatedResponse(
                f"{model}: response truncated (finish_reason=length); "
                "check max_tokens, context and reasoning settings"
            )
        return result["content"]

    async def _send(self, agent, op, params):
        if self.process.returncode is not None:
            raise RuntimeError("Spool process stopped")
        self.sequence += 1
        ticket = self.sequence
        req = {"agent": agent, "op": op, "id": ticket, **params}
        future = self.waiting[ticket] = asyncio.get_running_loop().create_future()
        try:
            self.process.stdin.write(json.dumps(req, allow_nan=False).encode() + b"\n")
            await self.process.stdin.drain()
            return await asyncio.wait_for(future, 600)
        finally:
            self.waiting.pop(ticket, None)

    @classmethod
    @asynccontextmanager
    async def start(cls, log, ids, policy, base_url, *, slots=None, model_routes=None):
        binary = Path(os.environ.get("SPOOL_BIN", ROOT / "target/debug/spool"))
        if not binary.exists() and "SPOOL_BIN" not in os.environ:
            binary = ROOT / "target/release/spool"
        if not binary.is_file():
            raise FileNotFoundError(
                "Build Spool with cargo build --locked or set SPOOL_BIN"
            )
        env = {**os.environ, "VLLM_BASE_URL": base_url}
        if slots is not None:
            env["SPOOL_IN_FLIGHT"] = str(slots)
        proc = await asyncio.create_subprocess_exec(
            binary,
            log,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1048576,
        )
        bus = cls(proc)
        reader = None
        try:
            config = {"agents": ids, "policy": policy}
            if model_routes is not None:
                config["model_routes"] = model_routes
            proc.stdin.write(json.dumps(config).encode() + b"\n")
            ready = await asyncio.wait_for(proc.stdout.readline(), 15)
            if not ready or json.loads(ready).get("result") != "ready":
                raise RuntimeError(
                    "Spool startup failed. Check the policy and model settings."
                )
            reader = asyncio.create_task(bus.receive())
            yield bus
        finally:
            proc.stdin.close()
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()
            if reader:
                await reader


def tool(method):
    method.is_tool = True
    return method


@cache
def tool_names(cls):
    """Inspect a class once, even when binding hundreds of thousands of agents."""
    return tuple(
        name for name in dir(cls) if getattr(getattr(cls, name), "is_tool", False)
    )


def decorated_tools(obj):
    return {name: getattr(obj, name) for name in tool_names(type(obj))}


class Harness:
    """One host-assigned agent identity. The caller cannot supply a sender or inbox owner."""

    @classmethod
    def for_task(cls, task):
        """Return a constructor for this run. Bind shared data here, never an ID."""
        return cls

    def __init__(self, agent_id, bus, observe=None):
        self._id = agent_id
        self._bus = bus
        self._observe = observe

    @property
    def agent_id(self):
        return self._id

    @cached_property
    def tools(self):
        return decorated_tools(self)

    async def call(self, name, **args):
        fn = self.tools.get(name)
        if fn is None:
            raise ValueError(f"Tool unavailable: {name}")
        result = await fn(**args)
        if self._observe:
            self._observe(self._id, name, args, result)
        return result

    @tool
    async def send_message(
        self,
        message: str,
        *,
        recipient_ids: list[str] | None = None,
        board: str | None = None,
        message_type: str = "message",
    ):
        """Send to exactly one of a public board or a list of agent IDs."""
        if (
            not isinstance(message, str)
            or not isinstance(message_type, str)
            or (
                recipient_ids is not None
                and (
                    not isinstance(recipient_ids, list)
                    or not all(isinstance(agent, str) for agent in recipient_ids)
                )
            )
            or (board is not None and not isinstance(board, str))
        ):
            raise ValueError("Invalid message or destination")
        return await self._bus.request(
            self._id,
            "send_message",
            body={
                "message": message,
                "message_type": message_type,
                "board": board,
                "recipient_ids": recipient_ids,
            },
        )

    @tool
    async def read_inbox(self, after_id: int = 0):
        """Read my recent private messages, exclusively after a log ID."""
        self._validate_cursor(after_id)
        return await self._bus.request(self._id, "read_inbox", after_id=after_id)

    @tool
    async def read_message_boards(self, board: str = "research", after_id: int = 0):
        """Read recent public posts on a board, exclusively after a log ID."""
        self._validate_cursor(after_id)
        if not isinstance(board, str):
            raise TypeError("Invalid board")
        return await self._bus.request(
            self._id, "read_message_boards", board=board, after_id=after_id
        )

    @staticmethod
    def _validate_cursor(value):
        if type(value) is not int or not 0 <= value < 2**64:
            raise ValueError("Invalid message cursor")


class PolymarketHarness(Harness):
    """Bindings for one binary stock contract chosen by the run host."""

    @classmethod
    def for_task(cls, task):
        data = getattr(task, "data", None)
        if not hasattr(data, "market"):
            raise TypeError("PolymarketHarness needs a task with a market snapshot.")
        return partial(cls, market=data.market, data=data)

    def __init__(self, agent_id, bus, market, data, observe=None):
        super().__init__(agent_id, bus, observe)
        self._market = market
        self._data = data

    @tool
    async def get_order_book(self):
        """Read up to five YES price levels and sizes on each side of this contract."""
        return await self._data.book(self._market)

    @tool
    async def get_market_price(self):
        """Read the YES bid, ask, midpoint and complementary NO midpoint."""
        return await self._data.quote(self._market)

    @tool
    async def get_price_history(self, hours: int = 24):
        """Read historical YES prices for this contract. Supports 1, 6, 24 or 168 hours."""
        return await self._data.history(self._market, hours)


@asynccontextmanager
async def swarm(
    agent_ids,
    *,
    harness=Harness,
    boards=("research",),
    max_sends=64,
    max_recipients=8,
    max_chars=420,
    max_read=8,
    log=None,
    **options,
):
    """Bind one harness per agent to a shared Rust process. Pass a fresh log path to keep messages."""
    ids = list(agent_ids)
    policy = {
        "boards": list(boards),
        "max_sends": max_sends,
        "max_recipients": max_recipients,
        "max_chars": max_chars,
        "max_read": max_read,
    }
    with TemporaryDirectory() if log is None else nullcontext() as temp:
        path = Path(temp) / "messages.jsonl" if log is None else Path(log)
        async with Spool.start(
            path, ids, policy, os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        ) as bus:
            yield {agent: harness(agent, bus, **options) for agent in ids}
