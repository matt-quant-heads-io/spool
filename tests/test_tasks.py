"""Run the public task API through Spool's real router without downloading a model."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

from examples.incident import ResearchTask
from examples.nvda import run as run_nvda
from examples.scripted import reply
from spool import (
    ModelOptions, PolymarketTask, Recursive, Swarm, Task, TaskResult, VLLM, tool,
)
from spool.harness import ROOT
from spool.research import MARKET
from spool.runner import ProtocolCatalog, completed
from tests.fakes import model_app

# Population, researchers, final voters, calls (including a fully expanded tree).
CASES = {
    "peer_to_peer": (16, 16, 16, 64),
    "hierarchical": (11, 8, 1, 14),
    "debate": (8, 8, 8, 32),
    "recursive": (7, 7, 1, 10),
    "committee": (13, 9, 1, 13),
}


class TaskTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(os.environ, SPOOL_BACKEND="vllm", SPOOL_IN_FLIGHT="4")
        )
        self.calls = []

        async def record(request):
            self.calls.append(await request.json())
            return await reply(request)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", record)
        server = await self.enterAsyncContext(TestServer(app))
        self.url = str(server.make_url("/v1"))

    def config(self, name, **changes):
        chat = yaml.safe_load((ROOT / "swarm.yaml").read_text())["chat"]
        chat.update(default_protocol=name, allow_protocol_switch=False)
        chat[name].update(changes)
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump({"chat": chat}))
        return path

    async def test_all_protocols_text_tools_and_replay(self):
        for name, (agents, researchers, voters, calls) in CASES.items():
            with self.subTest(protocol=name):
                self.calls.clear()
                task = ResearchTask()
                task.evaluate = AsyncMock(wraps=task.evaluate)
                stages = []
                path = self.root / name
                result = await Swarm(protocol=name, base_url=self.url).run(
                    task,
                    output=path,
                    progress=lambda stage, *_, log=stages: log.append(stage),
                )
                self.assertIsInstance(result, TaskResult)
                self.assertEqual(result.answer, "database limit")
                self.assertEqual(result.details["choices"], list(task.choices))
                self.assertEqual(set(result.answers.values()), {result.answer})
                self.assertTrue(result.evaluation)
                task.evaluate.assert_awaited_once_with(result.answer)
                self.assertEqual(len(result.answers), voters)
                self.assertEqual(len(self.calls), calls)
                self.assertTrue(stages)
                self.assertEqual(result.details["usage"]["calls"], calls)
                self.assertEqual(result.details["tools"]["read_log"], researchers)
                self.assertEqual(result.details["agents"], agents)
                self.assertNotIn("mean", result.details["stats"])
                self.assertEqual(
                    result.details["stats"]["counts"], {result.answer: voters}
                )
                self.assertEqual(
                    result.board.search(message_type="final_answer")["total"], voters
                )
                self.assertFalse((path / "snapshot.json").exists())
                self.assertEqual(
                    json.loads((path / "result.json").read_text()),
                    {"answer": result.answer, "evaluation": True},
                )
                replay, board = completed(path)
                self.assertEqual(result.details, replay)
                self.assertEqual(result.answers, board.answers)
                self.assertEqual(task.evaluate.await_count, 1)
                prompts = "\n".join(
                    m["content"] for c in self.calls for m in c["messages"]
                )
                self.assertIn("postgres: remaining", prompts)
                self.assertIn(task.evidence, prompts)
                self.assertIn(task.question, prompts)
                for phrase in (
                    "polymarket",
                    "forecast yes",
                    "order book",
                    "settlement",
                    "market price",
                    "yes probability",
                ):
                    self.assertNotIn(phrase, prompts.casefold())

    async def test_market_api_runs_the_original_protocols(self):
        server = await self.enterAsyncContext(TestServer(model_app()))
        for name, (_, _, voters, _) in CASES.items():
            with self.subTest(protocol=name):
                path = self.root / name
                task = PolymarketTask(MARKET)
                result = await Swarm(
                    protocol=name, base_url=str(server.make_url("/v1"))
                ).run(task, output=path)
                self.assertIsNone(result.evaluation)
                self.assertEqual(result.answer, result.details["stats"]["mean"])
                self.assertEqual(len(result.answers), voters)
                self.assertEqual(result.details["midpoint"], 0.51)
                self.assertEqual(completed(path)[0], result.details)
                self.assertEqual(
                    (path / "snapshot.json").read_bytes(), MARKET.read_bytes()
                )

    async def test_host_selected_tools_and_aggregation(self):
        class Investigation(Task):
            question = "Who owns the incident?"
            evidence: ClassVar = {"module": "déploiement"}
            focuses = ("Check timing.",)

            @tool
            async def fetch(self, *, source):
                return {"source": source, "line": "café / 503"}

            @tool
            async def unused(self):
                raise AssertionError("Only the requested tool may run")

            async def observe(self, agent):
                self.seen[agent.id] = agent.assignment
                return await agent.call("fetch", source=agent.id)

            def aggregate(self, answers):
                return "Selected by " + ",".join(answers)

            async def evaluate(self, answer):
                return {"graded": answer.startswith("Selected by")}

        task = Investigation()
        task.seen = {}
        with patch.dict(os.environ, SPOOL_BACKEND="llama"):
            result = await Swarm(protocol="debate", agents=2, base_url=self.url).run(
                task
            )
        self.assertEqual(result.answer, "Selected by con-0000,pro-0000")
        self.assertEqual(result.evaluation, {"graded": True})
        self.assertEqual(result.details["tools"]["fetch"], 2)
        self.assertEqual(set(task.seen), set(result.answers))
        self.assertEqual(set(task.seen.values()), {task.question})
        for payload in self.calls:
            self.assertIn("response_format", payload)
            self.assertIn("déploiement", payload["messages"][0]["content"])
            self.assertIn("café / 503", payload["messages"][1]["content"])

    async def test_custom_yaml_caps_private_delivery_and_replay_checks(self):
        config = self.config(
            "recursive", max_agents=2, max_calls=3, uncertainty_threshold=0
        )
        settings = yaml.safe_load(config.read_text())
        for role in settings["chat"]["recursive"]["roles"].values():
            role.update(post_boards=False, read_boards=False)
        config.write_text(yaml.safe_dump(settings))
        swarm = Swarm(config=config, base_url=self.url)
        saved = self.root / "trace"
        result = await swarm.run(
            Task("Explain the failure.", evidence=["a", "b"]), output=saved
        )
        self.assertEqual(result.details["depth_counts"], [1, 1])
        self.assertEqual(result.details["call_attempts"], 3)
        self.assertEqual(result.board.search()["total"], 0)
        self.assertEqual(set(result.answers), {"lead"})
        self.assertNotIn("read_log", result.details["tools"])
        with self.assertRaises(FileExistsError):
            await swarm.run(ResearchTask(), output=saved)
        log = saved / "messages.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[-1]["message"] = json.dumps({"p": 51, "text": "Wrong format"})
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaises(ValueError):
            completed(saved)

    async def test_model_reasoning_settings_apply_to_the_assigned_roles(self):
        calls = []

        async def respond(request):
            calls.append(await request.json())
            return await reply(request)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        server = await self.enterAsyncContext(TestServer(app))
        pool = VLLM(str(server.make_url("/v1")),
                    backend={"a": "llama", "b": "openai"},
                    options={"a": ModelOptions(thinking=True, max_tokens=4096),
                             "b": ModelOptions(reasoning_effort="low")})
        run = Swarm(protocol=Recursive(max_depth=1), agents=2, compute=pool,
                    model={"lead": "a", "specialist": "b"})
        result = await run.run(ResearchTask())
        self.assertTrue(result.evaluation)
        self.assertEqual(result.details["model_options"]["a"], {"thinking": True, "max_tokens": 4096})
        for body in calls:
            if body["model"] == "a":
                self.assertEqual(body["max_tokens"], 4096)
                self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
            else:
                self.assertNotIn("chat_template_kwargs", body)
                self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(result.details["usage"]["calls"], 3)

    async def test_misconfigured_model_options_fail_before_inference(self):
        for backend, options in (
            ("openai", ModelOptions(max_tokens=0)),
            ("openai", ModelOptions(thinking=True, max_tokens=1024)),
            ("llama", ModelOptions(thinking=True)),
        ):
            with self.subTest(backend=backend, options=options), self.assertRaises(ValueError):
                await Swarm(protocol="recursive", model="a", compute=VLLM(
                    self.url, backend=backend, options={"a": options}
                )).run(ResearchTask())
        self.assertFalse(self.calls)

    async def test_example_evaluator(self):
        task = ResearchTask()
        self.assertTrue(await task.evaluate("Database limit. The pool filled up."))
        self.assertFalse(
            await task.evaluate("DNS failure. No database limit was reached.")
        )

    async def test_explicit_endpoint_overrides_role_routes(self):
        with patch.dict(
            os.environ,
            SPOOL_LEAD_URL="http://127.0.0.1:1/v1",
            SPOOL_SPECIALIST_URL="http://127.0.0.1:2/v1",
        ):
            result = await Swarm(protocol="recursive", agents=2, base_url=self.url).run(
                ResearchTask()
            )
        self.assertEqual(result.details["agents"], 2)
        self.assertEqual(len(self.calls), 3)

    async def test_minimal_peer_yaml_has_a_domain_independent_prompt(self):
        config = self.root / "peers.yaml"
        config.write_text(
            "chat:\n  default_protocol: peer_to_peer\n  peer_to_peer:\n    agents: 16\n"
        )
        result = await Swarm(config=config, base_url=self.url).run(ResearchTask())
        self.assertTrue(result.evaluation)
        self.assertEqual(len(result.answers), 16)
        for call in self.calls:
            self.assertNotIn("Polymarket", call["messages"][0]["content"])

    async def test_large_market_config_with_small_population_override(self):
        server = await self.enterAsyncContext(TestServer(model_app()))
        url = str(server.make_url("/v1"))
        path = ROOT / "examples/nvda-109k.yaml"
        chat = yaml.safe_load(path.read_text())["chat"]
        catalog = ProtocolCatalog(chat, url)
        protocol = catalog.select(catalog.default)
        self.assertEqual(protocol.settings()["size"], 109_000)
        self.assertIsNone(protocol.settings()["max"])
        output = self.root / "nvda"
        with patch.dict(os.environ, VLLM_BASE_URL=url, SPOOL_PEER_URL=url):
            result = await run_nvda(output=output)
        self.assertEqual(completed(output)[1].answers, result.answers)
        self.assertEqual(result.details["model"], "Qwen/Qwen3-0.6B")
        self.assertEqual(result.details["as_of"], 1798585942256)
        self.assertEqual(len(result.answers), 16)
        self.assertEqual(result.details["usage"]["calls"], 80)
        self.assertEqual(result.details["tools"]["send_message"], 80)

    async def test_invalid_vote_stops_before_grading_and_closes_local_server(self):
        task = Task("Choose a letter", choices=("A", "B"))
        task.evaluate = AsyncMock()
        with (
            patch.dict(os.environ, VLLM_BASE_URL=""),
            patch("spool.compute.LocalModels") as models,
        ):
            local = models.return_value
            local.available.return_value = True
            local.url.return_value = self.url
            local.ready = AsyncMock()
            local.close = AsyncMock()
            with self.assertRaises(ExceptionGroup) as raised:
                await Swarm(protocol="recursive", agents=1).run(task)
        self.assertIn("No valid model output", repr(raised.exception))
        self.assertEqual(len(self.calls), 3)
        schema = self.calls[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["text"]["enum"], ["A", "B"])
        task.evaluate.assert_not_awaited()
        local.ready.assert_awaited_once()
        local.close.assert_awaited_once()

    async def test_validation_precedes_inference(self):
        class Reserved(Task):
            @tool
            async def send_message(self):
                pass

        class Required(Task):
            @tool
            async def fetch(self, name):
                pass

        for task, error in (
            (Task(), ValueError),
            (Task("  "), ValueError),
            (Task("Q", choices=["only"]), ValueError),
            (Task("Q", choices=["A", "A"]), ValueError),
            (Task("Q", choices=["A", " B"]), ValueError),
            (Task("Q", choices="AB"), ValueError),
            (Reserved("Q"), ValueError),
            (Required("Q"), TypeError),
            (Task("Q", evidence=object()), TypeError),
        ):
            with self.assertRaises(error):
                await Swarm(base_url=self.url).run(task)
        cfg = self.config("debate")
        for protocol, count, exc in (
            ("committee", 3, PermissionError),
            ("debate", 7, ValueError),
        ):
            with self.assertRaises(exc):
                await Swarm(
                    protocol=protocol, agents=count, config=cfg, base_url=self.url
                ).run(Task("Q"))
        self.assertFalse(self.calls)

    async def test_bad_tool_cannot_trigger_evaluation(self):
        class Bad(Task):
            async def observe(self, agent):
                return await agent.call("read_inbox")

        task = Bad("Question")
        task.evaluate = AsyncMock()
        with self.assertRaises(ExceptionGroup):
            await Swarm(protocol="recursive", agents=1, base_url=self.url).run(task)
        task.evaluate.assert_not_awaited()
        self.assertFalse(self.calls)

    async def test_relay_tutorial_with_text_task(self):
        result = await Swarm(
            config=ROOT / "examples/relay.yaml", base_url=self.url
        ).run(ResearchTask())
        self.assertEqual(set(result.answers), {"reviewer-0", "reviewer-1"})
        self.assertEqual(result.details["tools"]["read_log"], 4)
