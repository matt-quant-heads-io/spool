"""End-to-end CLI checks with simulated hardware and a local inference endpoint."""

import asyncio
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from scripts import gpu_matrix, gpu_pilot, hf_jobs, pilot_report, probe_server
from spool import benchmark
from spool.harness import ROOT


def cli(module, *args):
    output = io.StringIO()
    with (
        patch.object(sys, "argv", [module.__name__, *map(str, args)]),
        redirect_stdout(output),
    ):
        module.main()
    return output.getvalue()


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                SPOOL_BIN=os.environ.get("SPOOL_BIN", str(ROOT / "target/debug/spool")),
            )
        )

    def test_transport_baseline_without_a_provider(self):
        cli(
            benchmark,
            "messages",
            "--start",
            3,
            "--maximum",
            6,
            "--repeats",
            2,
            "--results",
            self.directory,
        )
        (directory,) = self.directory.iterdir()
        summary = json.loads((directory / "summary.json").read_text())
        self.assertTrue(summary["ceiling_reached"])
        self.assertEqual(summary["tested_capacity"], 6)
        self.assertIsNone(summary["best_slots_per_replica"])
        trials = [
            json.loads(line)
            for line in (directory / "trials.jsonl").read_text().splitlines()
        ]
        self.assertEqual([t["agents"] for t in trials], [3, 3, 6, 6])
        for t in trials:
            self.assertTrue(t["passed"])
            self.assertEqual((t["calls"], t["model_agents"]), (0, 0))
            self.assertEqual(t["tools"]["send_message"], 2 * t["agents"])

    def test_capacity_rejects_invalid_deadlines_or_replica_counts(self):
        with redirect_stderr(io.StringIO()):
            for deadline in ("0", "-1", "nan", "inf"):
                with self.subTest(deadline=deadline), self.assertRaises(SystemExit):
                    cli(
                        benchmark,
                        "messages",
                        "--deadline",
                        deadline,
                        "--results",
                        self.directory,
                    )
        with self.assertRaisesRegex(ValueError, "distinct"):
            cli(
                benchmark,
                "capacity",
                "--hardware",
                "8xh200",
                "--model",
                "2B",
                "--endpoints",
                ",".join(["http://127.0.0.1:1/v1"] * 8),
                "--results",
                self.directory,
            )
        self.assertFalse(list(self.directory.iterdir()))

    def test_server_probe_distinguishes_optional_fields_and_invalid_answers(self):
        asyncio.run(self.check_server_probe())

    async def check_server_probe(self):
        async def respond(request):
            body = await request.json()
            if "chat_template_kwargs" in body:
                return web.Response(status=400)
            schema = body["response_format"]["json_schema"]["schema"]
            text = schema["properties"]["text"]["enum"][0]
            if body["model"] == "ignores-schema":
                text = "wrong answer"
            row = {"text": text, "uncertainty": 20, "question": "Any errors?"}
            message = {"content": json.dumps(row)}
            if body["model"] == "truncated":
                return web.json_response({"choices": [{"message": message, "finish_reason": "length"}]})
            return web.json_response({"choices": [{"message": message}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        async with TestServer(app) as server:
            args = [probe_server, server.make_url("/v1"), "--model"]
            report = await asyncio.to_thread(cli, *args, "local", "--slots", 2)
            self.assertIn("seed: pass", report)
            self.assertIn("chat_template_kwargs: HTTP 400", report)
            self.assertIn("batch: 2/2 passed", report)
            with self.assertRaises(SystemExit) as error:
                await asyncio.to_thread(cli, *args, "ignores-schema")
            self.assertEqual(error.exception.code, 1)
            with self.assertRaises(SystemExit) as error:
                await asyncio.to_thread(cli, *args, "truncated")
            self.assertEqual(error.exception.code, 1)

    def test_gpu_sweep_and_pilot_confirm_real_rounds(self):
        asyncio.run(self.check_gpu_commands())

    async def check_gpu_commands(self):
        selected = benchmark.MODELS["2B"]

        async def models(request):
            return web.json_response({"data": [{"id": selected}]})

        async def forecast(request):
            body = await request.json()
            self.assertEqual(body["model"], selected)
            self.assertIn("regex", body["structured_outputs"])
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"probability":52,"reason":"Evidence"}'
                            }
                        }
                    ]
                }
            )

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", forecast)
        devices = [["0", "id", "NVIDIA H100", "80500", "driver"]]
        args = [
            "h100",
            "--models",
            "2B",
            "--slots",
            2,
            "--maximum",
            4,
            "--repeats",
            2,
            "--results",
            self.directory,
        ]
        async with TestServer(app) as server:
            url = str(server.make_url("/v1"))
            with (
                patch.object(gpu_matrix, "inventory", return_value=devices),
                patch.object(gpu_matrix, "replicas", return_value=nullcontext(url)),
                patch("scripts.gpu_matrix.shutil.which", return_value="vllm"),
                patch(
                    "scripts.gpu_matrix.subprocess.check_output", return_value="0.22.1"
                ),
            ):
                await asyncio.to_thread(cli, gpu_matrix, *args, "--bounded")
            with (
                patch.object(gpu_pilot, "inventory", return_value=devices),
                patch.object(gpu_pilot, "replicas", return_value=nullcontext(url)),
                patch(
                    "scripts.gpu_pilot.importlib.metadata.version",
                    return_value="0.22.1",
                ),
            ):
                await asyncio.to_thread(cli, gpu_pilot, *args)
        (csv_path,) = self.directory.glob("*/capacity.csv")
        with csv_path.open() as file:
            (row,) = csv.DictReader(file)
        self.assertEqual((row["model"], row["agents_passed"]), ("2B", "4"))
        (log,) = self.directory.glob("*/pilot.jsonl")
        (report,) = csv.DictReader(io.StringIO(cli(pilot_report, log)))
        self.assertEqual(report["model"], selected)
        self.assertEqual(report["agents"], "4")
        self.assertEqual(report["repeats"], "2")
        self.assertEqual(report["ceiling_reached"], "True")

    def test_hugging_face_dry_run_and_missing_credentials_never_submit(self):
        hardware = SimpleNamespace(
            name="rtx-pro-6000",
            pretty_name="6000 PRO",
            unit_label="minute",
            unit_cost_usd=0.05,
        )
        api = Mock()
        api.list_jobs_hardware.return_value = [hardware]
        hub = SimpleNamespace(HfApi=lambda: api, get_token=Mock(return_value=None))
        options = [
            "--protocol",
            "recursive",
            "--protocol",
            "committee",
            "--timeout",
            10,
        ]
        with (
            patch.dict(sys.modules, huggingface_hub=hub),
            patch.object(hf_jobs, "launch") as launch,
        ):
            text = cli(hf_jobs, *options)
            self.assertIn("Dry run", text)
            self.assertIn("$3.00/h", text)
            self.assertIn("$0.50", text)
            self.assertIn("recursive, committee", text)
            hub.get_token.assert_not_called()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(hf_jobs, *options, "--submit")
            hub.get_token.assert_called_once()
            launch.assert_not_called()
            api.run_job.assert_not_called()
