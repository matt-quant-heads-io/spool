"""Check one Chat Completions endpoint before starting a swarm."""

import argparse
import asyncio
import json
import os
from collections import Counter

import httpx

from spool.research import llama_schema, valid_local


async def check(client, model, token, **options):
    # Only the schema tells the model which answer belongs to this request.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Return a short JSON assessment."}],
        "response_format": llama_schema("text_assessment", (token,)),
        **options,
    }
    try:
        response = await client.post("chat/completions", json=body)
        if not response.is_success:
            return f"HTTP {response.status_code}"
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            return "truncated (finish_reason=length)"
        content = choice["message"]["content"]
        row = json.loads(content)
        if valid_local("text_assessment", row) and row["text"] == token:
            return "pass"
    except httpx.RequestError as error:
        return type(error).__name__
    except (ValueError, TypeError, KeyError, IndexError):
        return "invalid response"
    return "schema mismatch"


async def probe(url, model, slots):
    key = os.getenv("VLLM_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    limits = httpx.Limits(max_connections=slots)
    async with httpx.AsyncClient(
        base_url=url, headers=headers, limits=limits, timeout=60
    ) as client:
        result = await check(client, model, "baseline")
        print("json_schema:", result)
        if result != "pass":
            return False
        print("seed:", await check(client, model, "seeded", seed=42))
        template = await check(
            client, model, "template", chat_template_kwargs={"enable_thinking": False}
        )
        print("chat_template_kwargs:", template)
        if slots == 1:
            return True
        calls = (check(client, model, f"slot-{i}") for i in range(slots))
        counts = Counter(await asyncio.gather(*calls))
        passed = counts.pop("pass", 0)
        print(f"batch: {passed}/{slots} passed")
        for reason, count in counts.items():
            print(f"  {reason}: {count}")
        return passed == slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Trusted base URL, including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--slots", type=int, default=1)
    args = parser.parse_args()
    if args.slots < 1:
        parser.error("--slots must be positive")
    if not asyncio.run(probe(args.url, args.model, args.slots)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
