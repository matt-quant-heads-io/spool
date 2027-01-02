"""Both web applications share one host, history directory and active-run lock."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from aiohttp import web

from spool.data import Unavailable
from tests.demo import demo_site, inference


class DemoTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    async def connect(self, **options):
        self.demo, url = await self.enterAsyncContext(demo_site(self.root, **options))
        self.api = await self.enterAsyncContext(
            httpx.AsyncClient(base_url=url, trust_env=False)
        )
        self.market = self.demo.data.market
        self.payload = {"link": self.market["url"], "question": self.market["question"]}

    async def start(self, chat=False):
        route = "/api/research" if chat else "/api/runs"
        body = self.payload if chat else {"market_id": self.market["id"]}
        response = await self.api.post(route, json=body)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    async def test_dashboard_exchange_and_restart(self):
        await self.connect()
        response = await self.api.get("/api/markets")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        (item,) = response.json()
        self.assertFalse({"rules", "token"} & item.keys())
        url = "/api/markets/" + item["id"]
        self.assertEqual((await self.api.get(url + "/details")).json(), self.market)
        self.assertEqual((await self.api.get(url + "/quote")).json()["yes"], 0.51)
        self.assertTrue((await self.api.get(url + "/history?hours=24")).json())
        key = await self.start()
        await self.demo.job
        run = (await self.api.get("/api/runs/" + key)).json()
        self.assertEqual(run["phase"], "complete")
        self.assertEqual(run["consensus"], 54)
        self.assertTrue(run["ended"] >= run["started"])
        ids = [a["id"] for a in run["agents"]]
        messages = [e for e in run["events"] if e["tool"] == "send_message"]
        self.assertEqual(len(messages), 2 * len(ids))
        for i, agent in enumerate(run["agents"]):
            self.assertEqual(agent["initial"]["probability"], 49)
            self.assertEqual(agent["final"]["probability"], 54)
            public, private = [m for m in messages if m["sender"] == agent["id"]]
            self.assertEqual(public["board"], "research")
            self.assertIn("49%", public["message"])
            self.assertEqual(
                private["recipient_ids"], [ids[(i + 1) % len(ids)], ids[i - 1]]
            )
            self.assertEqual(private["message"], agent["signal"])
        self.assertEqual(json.loads((self.root / (key + ".json")).read_text()), run)
        self.assertFalse(list(self.root.glob("*.tmp")))
        (self.root / "partial.json").write_text("{")
        await self.connect()
        self.demo.data.markets = AsyncMock(
            side_effect=AssertionError("history needs no live catalog")
        )
        self.assertEqual((await self.api.get("/api/overview")).json()["run"], run)
        self.assertEqual((await self.api.get("/api/runs")).json()[0]["id"], key)
        self.assertEqual((await self.api.get(url + "/details")).json(), self.market)

    async def test_text_chat_limits_are_checked_before_creating_a_run(self):
        await self.connect(summary=True)
        route = "/api/research"
        choices = ["database limit", *(str(i).zfill(150) for i in range(26)), "x" * 59]
        payload = dict(answer_format="text", question="What failed?", protocol="recursive",
                       agents=1, evidence="試" * 12000, choices=choices)
        response = await self.api.post(route, json=payload)
        self.assertEqual(response.status_code, 202, response.text)
        key = response.json()["id"]
        job = self.demo.job
        assert job is not None
        await job
        self.assertEqual((await self.api.get(f"{route}/{key}")).json()["answer"], "database limit")
        summary = await self.api.post(f"{route}/{key}/summary", json={})
        self.assertEqual(summary.status_code, 404)
        for invalid in (
            {"agents": 0}, {"evidence": "a" * 12001}, {"answer_format": "unknown"},
            {"choices": choices[:-1] + ["x" * 60]},
        ):
            response = await self.api.post(route, json={**payload, **invalid})
            self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual([p.name for p in (self.root / "research").iterdir()], [key])

    async def test_invalid_requests_do_not_start_work(self):
        await self.connect()
        for path, kwargs, code in (
            ("/api/runs", {"content": "not json"}, 415),
            ("/api/runs", {"json": {"market_id": 42}}, 400),
            ("/api/runs", {"json": {"market_id": "99999"}}, 503),
            ("/api/research", {"content": "not json"}, 415),
            (
                "/api/research",
                {"json": self.payload, "headers": {"Sec-Fetch-Site": "cross-site"}},
                403,
            ),
            ("/api/research", {"json": []}, 400),
            ("/api/research", {"json": dict(self.payload, protocol=12)}, 400),
            ("/api/research", {"json": dict(self.payload, protocol="missing")}, 400),
        ):
            with self.subTest(path=path, code=code, kwargs=kwargs):
                response = await self.api.post(path, **kwargs)
                self.assertEqual(response.status_code, code)
                self.assertIsNone(self.demo.job)
        self.demo.data.quote = AsyncMock(side_effect=Unavailable("stale quote"))
        response = await self.api.post(
            "/api/runs", json={"market_id": self.market["id"]}
        )
        self.assertEqual(response.status_code, 503)
        self.assertIsNone(self.demo.job)
        for path in (
            "/api/runs/missing",
            "/api/research/invalid",
            "/api/research/" + "a" * 32,
        ):
            self.assertEqual((await self.api.get(path)).status_code, 404)

    async def test_dashboard_and_chat_cannot_spend_twice(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def waiting(request):
            entered.set()
            await release.wait()
            return await inference(request)

        await self.connect(handler=waiting)
        async with asyncio.timeout(25):
            for chat in (False, True):
                entered.clear()
                release.clear()
                await self.start(chat)
                try:
                    await entered.wait()
                    busy = await self.api.get("/api/research")
                    self.assertTrue(busy.json()["busy"])
                    for path in ("/api/research", "/api/runs"):
                        self.assertEqual(
                            (await self.api.post(path, json={})).status_code, 409
                        )
                finally:
                    release.set()
                await self.demo.job
                self.assertFalse((await self.api.get("/api/research")).json()["busy"])

    async def test_provider_failure_is_private_and_run_can_be_retried(self):
        fail = True

        async def handler(request):
            if fail:
                return web.Response(status=503, text="private provider diagnostics")
            return await inference(request)

        await self.connect(handler=handler)
        with self.assertLogs("spool.forecast", level="ERROR"):
            key = await self.start()
            await self.demo.job
        response = await self.api.get("/api/runs/" + key)
        self.assertEqual(response.json()["phase"], "failed")
        self.assertIsNone(response.json()["consensus"])
        self.assertNotIn("private provider", response.text)
        self.assertNotIn(self.demo.base_url, response.text)
        self.assertIsNone((await self.api.get("/api/overview")).json()["run"])
        fail = False
        await self.start()
        await self.demo.job
        self.assertEqual(self.demo.current["phase"], "complete")

    async def test_chat_restart_reverifies_saved_votes_and_skips_corrupt_runs(self):
        await self.connect()
        good = await self.start(chat=True)
        await self.demo.job
        self.payload["protocol"] = "debate"
        bad = await self.start(chat=True)
        await self.demo.job
        history = self.root / "research"
        (history / bad / "messages.jsonl").write_text("")
        broken = history / ("f" * 32)
        broken.mkdir()
        (broken / "metadata.json").write_text("{")
        with self.assertLogs("spool.chat", level="WARNING"):
            await self.connect()
        self.assertEqual(
            (await self.api.get("/api/research")).json()["run"]["id"], good
        )
        rows = (await self.api.get("/api/research/history")).json()
        self.assertNotIn(broken.name, {r["id"] for r in rows})
        self.assertEqual((await self.api.get("/api/research/" + bad)).status_code, 404)
        self.assertEqual(
            (await self.api.get(f"/api/research/{good}/posts?offset=-1")).status_code,
            400,
        )
        self.assertEqual(
            (await self.api.post(f"/api/research/{good}/summary", json={})).status_code,
            404,
        )

    async def test_summary_failure_keeps_votes_and_concurrent_retries_share_result(
        self,
    ):
        await self.connect(summary=True)
        key = await self.start(chat=True)
        await self.demo.job
        path = "/api/research/" + key
        original = (await self.api.get(path)).json()["stats"]
        with patch(
            "spool.chat.render", side_effect=[ValueError("bad summary"), "Checked."]
        ) as render:
            first = await self.api.post(path + "/summary", json={})
            self.assertEqual(first.status_code, 503)
            self.assertEqual((await self.api.get(path)).json()["stats"], original)
            replies = await asyncio.gather(
                *(self.api.post(path + "/summary", json={}) for _ in range(3))
            )
            self.assertTrue(all(r.json() == {"summary": "Checked."} for r in replies))
            self.assertEqual(render.await_count, 2)
