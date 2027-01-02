"""Measure the largest complete two-decision swarm at a fixed deadline."""

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx
import yaml

from .data import MarketData, Replay
from .forecast import execute, new_run, predict
from .harness import ROOT

MODELS = {"0.6B": "Qwen/Qwen3-0.6B", "2B": "Qwen/Qwen3.5-2B", "9B": "Qwen/Qwen3.5-9B"}
HARDWARE = {"rtx-pro-6000": 1, "h100": 1, "8xh200": 8}
DEFAULT_SNAPSHOT = ROOT / "bench/market.json"
DEFAULT_DEADLINE = 360


async def capture(path, market_id):
    async with httpx.AsyncClient(timeout=25) as http:
        data = MarketData(http)
        markets = await data.markets()
        if market_id:
            markets = [m for m in markets if m["id"] == market_id]
        if not markets:
            raise ValueError("No active stock contract matches that ID")
        market = await data.verify(markets[0])
        book, history = await asyncio.gather(data.book(market), data.history(market))
        with path.open("x") as fp:
            json.dump(
                {"market": market, "book": book, "history": history}, fp, indent=1
            )
        print(market["question"], path)


class Metrics:
    def __init__(self):
        self.tools = Counter()
        self.latencies = []
        self.usage_count = 0
        self.tokens = Counter()

    def tool(self, name):
        self.tools[name] += 1

    def chat(self, latency, usage, *, failed=False, **details):
        if failed:
            return
        self.latencies.append(latency)
        if usage and all(
            isinstance(usage.get(k), int)
            for k in ("prompt_tokens", "completion_tokens")
        ):
            self.usage_count += 1
            self.tokens.update(
                {k: usage[k] for k in ("prompt_tokens", "completion_tokens")}
            )

    def stats(self, elapsed):
        n = len(self.latencies)
        p95 = sorted(self.latencies)[math.ceil(0.95 * n) - 1] if n else None
        return {
            "calls": n,
            "calls_s": round(n / elapsed, 2),
            "p95_call_ms": round(p95 * 1000, 2) if p95 else None,
            "tools": dict(self.tools),
            "usage_calls": self.usage_count,
            "prompt_tokens": self.tokens["prompt_tokens"]
            if n and self.usage_count == n
            else None,
            "output_tokens": self.tokens["completion_tokens"]
            if n and self.usage_count == n
            else None,
        }


async def no_inference(bus, agent, model, prompt):
    """Fixed test payload solely for the communication control."""
    return {
        "probability": 50,
        "reason": "Messaging-only control. Exercise bounded delivery and read paths with a fixed payload.",
    }


def expand(config, size, trial_id):
    # Distinct IDs exercise realistic prompt suffixes, even at identical swarm sizes.
    roles = config["agents"]
    agents = []
    for index in range(size):
        spec = roles[index % len(roles)]
        agents.append(
            {**spec, "role": spec["id"], "id": f"{spec['id']}-{trial_id}-{index}"}
        )
    return {"policy": config["policy"], "agents": agents}


async def measure(
    snapshot,
    config,
    size,
    slots,
    deadline,
    base_url,
    model,
    *,
    transport=False,
    bounded=False,
):
    stats = Metrics()
    start = time.monotonic()
    settings = expand(config, size, format(time.time_ns(), "x")[-8:])
    run = new_run(snapshot.market, settings, model)
    timed_out = False
    with tempfile.TemporaryDirectory() as directory:
        try:
            async with asyncio.timeout_at(
                asyncio.get_running_loop().time()
                + max(0, deadline - (time.monotonic() - start))
            ):
                await execute(
                    run,
                    settings,
                    snapshot,
                    Path(directory),
                    base_url,
                    metrics=stats,
                    slots=slots,
                    predictor=no_inference
                    if transport
                    else partial(predict, bounded=bounded),
                )
        except TimeoutError:
            timed_out = True
        elapsed = time.monotonic() - start

    done = sum(
        a["final"] is not None and a["initial"] is not None for a in run["agents"]
    )
    required = {
        "send_message": size * 2,
        "read_inbox": size,
        "read_message_boards": size,
        "get_order_book": size,
        "get_market_price": size,
        "get_price_history": size,
    }
    passed = (
        not timed_out
        and elapsed <= deadline
        and run["phase"] == "complete"
        and done == size
        and stats.tools == required
        and (transport or len(stats.latencies) >= 2 * size)
    )
    return {
        "agents": size,
        "slots_per_replica": slots,
        "seconds": round(elapsed, 4),
        "completed": done,
        "model_agents": 0 if transport else done,
        "passed": passed,
        "failure": "deadline" if timed_out or elapsed > deadline else run["error"],
        **stats.stats(elapsed),
    }


async def capacity(attempt, start, maximum, step):
    """Bracket with doubling, then bisect. Return only a measured passing size."""
    low = 0
    probe = min(start, maximum)
    while await attempt(probe):
        low = probe
        if low == maximum:
            return low
        probe = min(2 * low, maximum)
    high = probe
    if low == 0:
        if high == 3 or not await attempt(3):
            return 0
        low = 3
    while high - low > step:
        middle = (high + low) // 2
        if await attempt(middle):
            low = middle
        else:
            high = middle
    return low


async def verify_models(urls, model):
    headers = {}
    if key := os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    async with httpx.AsyncClient(headers=headers, timeout=12) as client:
        for url in urls:
            response = await client.get(url.rstrip("/") + "/models")
            response.raise_for_status()
            if model not in [m["id"] for m in response.json()["data"]]:
                raise ValueError(f"Expected {model} on every replica")


async def benchmark(args):
    snapshot = Replay(args.snapshot)
    config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
    transport = args.mode == "messages"
    bounded = getattr(args, "bounded", False) and not transport
    names = args.endpoints.split(",") if not transport and args.endpoints else []
    if transport:
        model = "none"
        base_url = "http://127.0.0.1:1/v1"
        args.slots = [1]
    else:
        model = MODELS[args.model]
        if len(names) != HARDWARE[args.hardware] or len(set(names)) != len(names):
            raise ValueError(
                "Supply one distinct /v1 endpoint per GPU, separated by commas"
            )
        await verify_models(names, model)
        base_url = args.endpoints

    label = "messages" if transport else args.hardware + "-" + args.model
    folder = args.results / (
        label + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    folder.mkdir(exist_ok=False, parents=True)
    meta = {
        "mode": args.mode,
        "model": model,
        "hardware": None if transport else args.hardware,
        "replicas": 0 if transport else len(names),
        "deadline_s": args.deadline,
        "market_id": snapshot.market["id"],
        "snapshot_ms": snapshot.snapshot["as_of"],
        "repeats": args.repeats,
        "upper_bound": args.maximum,
        "precision_agents": args.step,
        "reason_limit": 64 if bounded else None,
    }
    print(json.dumps(meta), flush=True)
    results = {}
    for slots in args.slots:

        async def trial(size, slot_count=slots, *, warmup=False):
            for repeat in range(1, (1 if warmup else args.repeats) + 1):
                sample = await measure(
                    snapshot,
                    config,
                    size,
                    slot_count,
                    args.deadline,
                    base_url,
                    model,
                    transport=transport,
                    bounded=bounded,
                )
                record = {**meta, **sample, "repeat": repeat, "warmup": warmup}
                with (folder / "trials.jsonl").open("a") as file:
                    file.write(json.dumps(record) + "\n")
                print(json.dumps(sample), flush=True)
                if not sample["passed"]:
                    if sample["failure"] != "deadline":
                        raise RuntimeError(
                            f"Invalid run: {sample['failure']}. See {folder}/trials.jsonl"
                        )
                    return False
            return True

        if not transport:
            await trial(max(3, len(names) * 2), warmup=True)
        results[slots] = await capacity(trial, args.start, args.maximum, args.step)
    best = max(results, key=results.get)
    summary = {
        **meta,
        "best_slots_per_replica": best if not transport and results[best] else None,
        "tested_capacity": results[best],
        "ceiling_reached": results[best] == args.maximum,
        "by_slots": results,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Summary: {folder}/summary.json", flush=True)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    grab = actions.add_parser(
        "capture", help="Save a fresh Polymarket sample to a new file"
    )
    grab.add_argument("path", type=Path)
    grab.add_argument("--market-id")
    for mode in ("capacity", "messages"):
        p = actions.add_parser(mode)
        p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
        p.add_argument("--start", type=int, default=500)
        p.add_argument("--maximum", type=int, default=30000)
        p.add_argument("--step", type=int, default=50)
        p.add_argument("--deadline", type=float, default=DEFAULT_DEADLINE)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--results", type=Path, default=ROOT / "bench-results")
        if mode == "capacity":
            p.add_argument(
                "--bounded",
                action="store_true",
                help="Use the GPU pilot format with 64-character reasons",
            )
            p.add_argument("--hardware", choices=HARDWARE, required=True)
            p.add_argument("--model", choices=MODELS, required=True)
            p.add_argument("--slots", type=int, nargs="+", default=[32, 64, 128])
            p.add_argument("--endpoints", default=os.getenv("VLLM_BASE_URL", ""))
    args = parser.parse_args()
    if args.mode == "capture":
        asyncio.run(capture(args.path, args.market_id))
        return
    if (
        min(args.start, args.maximum) < 3
        or min(args.step, args.repeats, *getattr(args, "slots", [1])) < 1
        or not math.isfinite(args.deadline)
        or args.deadline <= 0
    ):
        parser.error("Need at least 3 agents and positive limits")
    os.environ.setdefault("SPOOL_BIN", str(ROOT / "target/release/spool"))
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
