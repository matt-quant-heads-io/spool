"""Compare two research budgets on the same recorded incident, without a GPU launcher."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from examples.incident import ResearchTask
from spool import Recursive, Swarm, VLLM


async def compare(url, model, backend, output=None):
    if output is not None:
        output.mkdir(mode=0o700, parents=True)
    compute = VLLM(url, backend=backend)
    observations = []
    for trial, order in enumerate(((1, 3), (3, 1))):
        for cap in order:
            name = f"trial-{trial}-cap-{cap}"
            swarm = Swarm(protocol=Recursive(max_depth=1), agents=cap, model=model,
                          compute=compute, seed=42 + trial)
            result = await swarm.run(ResearchTask(), output=output / name if output else None)
            details = result.details
            usage = details["usage"]
            tokens = usage["prompt_tokens"] + usage["completion_tokens"]
            observations.append({
                "run": name, "model": model, "backend": backend,
                "seed": None if backend == "openai" else swarm.seed,
                "agent_cap": cap, "agents": details["agents"], "answer": result.answer,
                "correct": result.evaluation, "seconds": details["duration"],
                "calls": usage["calls"], "reported_tokens_partial": tokens or None,
            })
    return observations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(
        os.environ["VLLM_BASE_URL"], os.environ["SPOOL_MODEL"],
        os.getenv("SPOOL_BACKEND", "vllm"), args.output,
    )), indent=2))
