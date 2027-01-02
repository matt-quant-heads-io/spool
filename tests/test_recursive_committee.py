"""Role isolation, bounded expansion and replay through the actual Rust router."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from spool.__main__ import Demo
from spool.committee import Committee, CommitteeProtocol
from spool.data import Replay
from spool.harness import ROOT, Harness, Spool
from spool.recursive import RecursiveProtocol
from spool.reports import encode
from spool.research import MARKET, PATTERNS
from spool.runner import ProtocolCatalog, completed


async def snapshot(path, market):
    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
        self.recursive = self.config["chat"]["recursive"]
        self.committee = self.config["chat"]["committee"]
        self.calls = []
        self.invalid = 0
        self.uncertainty = 80
        self.uncertainties = {}
        self.confident_seeds = set()
        self.url = Replay(MARKET).market["url"]
        provider = web.Application()
        provider.router.add_post("/v1/chat/completions", self.model)
        endpoint = await self.enterAsyncContext(TestServer(provider))
        self.base = str(endpoint.make_url("/v1"))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SPOOL_RUNS": str(self.root),
                    "VLLM_BASE_URL": self.base,
                    "SPOOL_BACKEND": "vllm",
                    "SPOOL_IN_FLIGHT": "2",
                },
            )
        )
        self.enterContext(patch("spool.chat.capture", snapshot))

    async def model(self, request):
        body = await request.json()
        task = body["messages"][-1]["content"]
        self.calls.append(body)
        if self.invalid:
            self.invalid -= 1
            content = "{}"
        else:
            answer = {"p": 50, "text": "Market midpoint."}
            if "response_format" in body:
                assess = body["response_format"]["json_schema"]["name"] == "assessment"
            else:
                assess = body["structured_outputs"]["regex"] == PATTERNS["assessment"]
            if assess:
                answer.update(
                    uncertainty=0
                    if body.get("seed") in self.confident_seeds
                    else self.uncertainties.get(body.get("seed"), self.uncertainty),
                    question="Is the spread wide?",
                )
            if "Weigh the specialist reports" in task:
                answer["p"] = 60
            if "Forecast for your group" in task:
                answer["p"] = 40 if "settlement terms" in task else 70
                answer["text"] = "Group proposal."
            if "Weigh each forecast" in task:
                answer["p"] = 64
            content = json.dumps(answer, separators=(",", ":"))
        return web.json_response({"choices": [{"message": {"content": content}}]})

    def test_invalid_limits_and_roles(self):
        for key, bad in (
            ("max_agents", 0),
            ("max_children", 9),
            ("max_depth", -1),
            ("max_calls", True),
            ("uncertainty_threshold", 101),
            ("adaptive", "yes"),
            ("adaptive", 1),
            ("roles", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                RecursiveProtocol(**{**self.recursive, key: bad})
        for key, bad in (
            ("groups", 1),
            ("groups", 9),
            ("members", 7),
            ("members", True),
            ("focuses", ["only one"]),
            ("roles", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                CommitteeProtocol(**{**self.committee, key: bad})
        for name, role in (("recursive", "specialist"), ("committee", "delegate")):
            cfg = self.config["chat"][name]
            with (
                patch.dict(
                    cfg["roles"][role], direct_messages=False, read_boards=False
                ),
                self.assertRaisesRegex(ValueError, "No delivery path"),
            ):
                ProtocolCatalog(self.config["chat"], self.base)

    async def chat(self, name, **params):
        self.config["chat"].update(default_protocol=name, allow_protocol_switch=False)
        cfg = self.root / "swarm.yaml"
        cfg.write_text(yaml.safe_dump(self.config))
        demo = Demo(cfg)
        client = await self.enterAsyncContext(TestClient(TestServer(demo.app())))
        demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
        api = "/api/research"
        status = await (await client.get(api)).json()
        self.assertEqual(status["default_protocol"], name)
        self.assertTrue(status["protocols"]["peer_to_peer"]["disabled"])
        self.assertNotIn("system_prompt", str(status))
        payload = {
            "question": "How strong is the evidence?",
            "link": self.url,
            "notes": "Reference note",
            **params,
        }
        bad = await client.post(api, json={**payload, "agents": 0})
        self.assertEqual(bad.status, 400)
        demo.data.from_link.assert_not_called()
        response = await client.post(api, json=payload)
        self.assertEqual(response.status, 202)
        await demo.job
        run = (await (await client.get(api)).json())["run"]
        self.assertEqual(run["stage"], "complete")
        directory = self.root / "research" / run["id"]
        replay, board = completed(directory)
        self.assertEqual(replay, run)
        self.assertNotIn("Reference note", str(board.search()))
        self.log = directory / "messages.jsonl"
        self.rows = [json.loads(s) for s in self.log.read_text().splitlines()]
        return run, board

    def reject_change(self, row, **changes):
        with patch.dict(row, changes):
            self.log.write_text("".join(json.dumps(m) + "\n" for m in self.rows))
            with self.assertRaises(ValueError):
                completed(self.log.parent)

    async def test_adaptive_tree_gives_last_slot_to_more_uncertain_parent(self):
        self.recursive.update(adaptive=True, max_agents=4)
        self.uncertainty = 100
        self.uncertainties[102730] = 65
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2, 1])
        parents = json.loads((self.log.parent / "metadata.json").read_text())["parents"]
        self.assertEqual(parents, [0, 0, 2])

    async def test_adaptive_tree_uses_one_check_at_threshold(self):
        self.recursive["adaptive"] = True
        self.uncertainty = self.recursive["uncertainty_threshold"]
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 1, 1])
        self.assertEqual(run["call_attempts"], 5)

    async def test_adaptive_midpoint_expands_and_sibling_scores_must_match(self):
        self.recursive.update(adaptive=True, max_depth=1)
        self.uncertainty = 80
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2])
        for row in self.rows:
            if row["message_type"] == "assignment" and (
                row.get("board") == "branch-00001" or row.get("recipient_ids") == ["specialist-00001"]
            ):
                row["message"] = encode({**json.loads(row["message"]), "uncertainty": 60})
        self.log.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        with self.assertRaisesRegex(ValueError, "Invalid specialist assignment"):
            completed(self.log.parent)

    async def test_adaptive_threshold_at_maximum_uses_full_width(self):
        self.recursive.update(adaptive=True, uncertainty_threshold=100, max_depth=1)
        self.uncertainty = 100
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2])

    async def test_legacy_tree_without_adaptive_flag_replays_at_fixed_width(self):
        self.recursive.update(max_depth=1)
        self.uncertainty = 60
        await self.chat("recursive")
        file = self.log.parent / "metadata.json"
        saved = json.loads(file.read_text())
        del saved["adaptive"]
        file.write_text(json.dumps(saved))
        self.assertEqual(completed(file.parent)[0]["depth_counts"], [1, 2])

    async def test_adaptive_tree_still_reserves_parent_reviews(self):
        self.recursive.update(adaptive=True, max_calls=6)
        self.uncertainty = 100
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2, 1])
        self.assertEqual(run["call_attempts"], 6)

    async def test_low_uncertainty_needs_no_specialist_even_at_fifty_percent(self):
        self.uncertainty = 10
        run, board = await self.chat(
            "recursive", uncertainty_threshold=0, max_agents=10000
        )
        self.assertEqual(
            (run["agents"], run["call_attempts"], run["max_agents"]), (1, 1, 7)
        )
        self.assertEqual(run["depth_counts"], [1])
        self.assertIsNone(run["specialist_stats"])
        self.assertEqual(board.answers, {"lead": 50})
        self.reject_change(self.rows[0], message="A different question")

    async def test_two_levels_and_parent_review(self):
        self.recursive["roles"]["specialist"]["model"] = "special-model"
        self.uncertainty = self.recursive["uncertainty_threshold"]
        run, board = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2, 4])
        self.assertEqual(run["call_attempts"], 10)
        self.assertEqual(run["traffic"], {"direct": 13, "board": 13})
        self.assertEqual(run["specialist_stats"]["count"], 6)
        self.assertEqual(board.answers, {"lead": 60})
        self.assertEqual(board.search(message_type="research")["total"], 6)
        self.assertEqual(sum(c["model"] == "special-model" for c in self.calls), 8)
        self.assertIn("Is the spread wide?", self.calls[1]["messages"][1]["content"])
        self.assertNotIn("Reference note", self.calls[1]["messages"][1]["content"])
        self.assertIn(
            "specialist-00001 gave 60%", self.calls[-1]["messages"][1]["content"]
        )
        for call in self.calls:
            task = call["messages"][-1]["content"]
            self.assertIn("Prices: bid 49%, ask 53%, midpoint 51%.", task)
            self.assertIn("Order sizes: 52.5 shares bid, 22.16 shares offered.", task)
        self.reject_change(self.rows[1], recipient_ids=["lead"])
        report = next(m for m in self.rows if m["message_type"] == "research")
        self.reject_change(report, message='{"p":20,"text":"Conflicting report."}')

    async def test_only_uncertain_sibling_spawns(self):
        self.confident_seeds.add(102729 + 1)
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2, 2])
        self.assertEqual(run["call_attempts"], 7)
        parents = {
            row["sender"] for row in self.rows if row["message_type"] == "assignment"
        }
        self.assertEqual(parents, {"lead", "specialist-00002"})

    async def test_retry_spends_capacity_but_keeps_final_call(self):
        self.invalid = 1
        self.recursive.update(max_calls=4)
        run, _ = await self.chat("recursive", max_calls=2000)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(run["call_attempts"], 4)
        self.assertEqual(run["depth_counts"], [1, 1])
        self.assertEqual(run["decision"]["p"], 60)

    async def test_retry_cannot_take_reserved_call(self):
        self.recursive.update(max_calls=1)
        self.invalid = 1
        catalog = ProtocolCatalog(self.config["chat"], self.base)
        with self.assertRaises(ExceptionGroup):
            await catalog.execute(
                catalog.select("recursive"),
                1,
                self.root,
                Replay(MARKET),
                "Why?",
                "",
                lambda *_: None,
            )
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.root / "metadata.json").exists())

    async def test_openai_chat_validates_market_votes_without_vllm_fields(self):
        self.invalid = 1
        with patch.dict(os.environ, SPOOL_BACKEND="openai"):
            run, _ = await self.chat("recursive", agents=2)
        self.assertEqual(run["decision"]["p"], 60)
        for body in self.calls:
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertNotIn("structured_outputs", body)
            self.assertNotIn("chat_template_kwargs", body)
            self.assertNotIn("seed", body)

    async def test_private_recursive_chat_with_population_override(self):
        for role in self.recursive["roles"].values():
            role.update(post_boards=False, read_boards=False)
        with patch.dict(os.environ, SPOOL_BACKEND="llama"):
            run, board = await self.chat("recursive", agents=4)
        self.assertEqual(run["depth_counts"], [1, 2, 1])
        self.assertEqual(run["traffic"], {"direct": 8})
        self.assertEqual(board.posts, [])
        self.assertTrue(run["private_final"])
        self.assertEqual(run["stats"]["count"], 1)
        self.assertEqual(run["max_agents"], 4)

    async def test_board_only_recursive_chat_with_depth_cap(self):
        for role in self.recursive["roles"].values():
            role.update(direct_messages=False)
        self.recursive["max_depth"] = 1
        run, _ = await self.chat("recursive")
        self.assertEqual(run["depth_counts"], [1, 2])
        self.assertEqual(run["traffic"], {"direct": 1, "board": 5})
        self.assertEqual(run["tools"]["read_inbox"], 1)

    async def test_recursive_mixed_routes_and_no_depth(self):
        self.recursive["roles"]["lead"].update(read_boards=False)
        run, board = await self.chat("recursive", agents=2)
        self.assertEqual(run["traffic"], {"direct": 3, "board": 2})
        self.assertEqual(board.search(message_type="research")["total"], 0)
        self.recursive["max_depth"] = 0
        run, _ = await self.chat("recursive")
        self.assertEqual(run["call_attempts"], 1)
        self.assertEqual(run["depth_counts"], [1])

    async def test_private_proposals_and_public_judgment(self):
        self.committee["roles"]["delegate"].update(post_boards=False)
        run, board = await self.chat("committee", agents=3)
        self.assertEqual(run["traffic"], {"direct": 6, "board": 5})
        self.assertEqual(board.search(message_type="proposal")["total"], 0)
        self.assertNotIn("Group proposal", str(board.search()))
        self.assertEqual(board.answers, {"judge": 64})
        self.assertEqual(run["committee_stats"]["count"], 3)

    async def test_committee_keeps_forecasts_separate_from_judgment(self):
        run, board = await self.chat("committee", agents=6)
        self.assertEqual((run["members"], run["groups"], run["agents"]), (6, 3, 10))
        self.assertEqual(len(self.calls), 10)
        self.assertEqual(run["traffic"], {"direct": 9, "board": 11})
        self.assertEqual(run["committee_stats"]["mean"], 60)
        self.assertEqual(run["decision"]["p"], 64)
        self.assertEqual(board.answers, {"judge": 64})
        self.assertEqual(board.search(message_type="proposal")["total"], 3)
        self.assertEqual(board.search(message_type="research")["total"], 6)
        tasks = [c["messages"][-1]["content"] for c in self.calls]
        for task in tasks[6:9]:
            self.assertIn("2 reports", task)
            self.assertNotIn("Group proposal.", task)
        self.assertEqual(tasks[-1].count("Group proposal."), 3)
        self.assertNotIn("Market midpoint.", tasks[-1])
        proposal = next(m for m in self.rows if m["message_type"] == "proposal")
        self.reject_change(proposal, recipient_ids=["delegate-01"])
        self.reject_change(self.rows[-1], message='{"p":64,"text":"Changed decision."}')

    async def test_committee_dm_only_and_board_only(self):
        for direct in (True, False):
            for role in self.committee["roles"].values():
                role.update(
                    direct_messages=direct,
                    read_boards=not direct,
                    post_boards=not direct,
                )
            run, board = await self.chat("committee", agents=3)
            self.assertEqual(run["traffic"], {"direct": 14} if direct else {"board": 8})
            self.assertEqual(len(board.posts), 0 if direct else 7)
            self.assertEqual(run["committee_stats"]["count"], 3)

    async def test_committee_isolation_enforced_in_rust(self):
        protocol = CommitteeProtocol(**self.committee)
        net = Committee(3, 3, protocol.roles, protocol.focuses)
        policy = net.policy()
        async with Spool.start(
            self.root / "log", list(policy["access"]), policy, self.base
        ) as bus:
            member = Harness("member-00-000", bus)
            delegate = Harness("delegate-00", bus)
            with self.assertRaisesRegex(ValueError, "denied"):
                await member.send_message("Leak", recipient_ids=["delegate-01"])
            with self.assertRaisesRegex(ValueError, "denied"):
                await delegate.read_message_boards("committee-01")
            with self.assertRaisesRegex(ValueError, "denied"):
                await delegate.read_message_boards("proposals")
            with self.assertRaisesRegex(ValueError, "denied"):
                await delegate.send_message("Vote", board="answers")
            with self.assertRaisesRegex(ValueError, "denied"):
                await Harness("judge", bus).read_message_boards("committee-00")
