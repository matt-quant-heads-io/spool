"""CPU launch and lifecycle checks without model weights or a running llama.cpp."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from scripts import local_model
from spool import Local
from spool.compute import default_compute
from spool.data import Unavailable
from spool.models import LocalModels
from spool.research import generate

SMALL = "Qwen/Qwen3-0.6B"
MEDIUM = "Qwen/Qwen3.5-2B"


class LocalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / ".local"
        self.folder.mkdir()
        self.enterContext(patch("spool.models.ROOT", self.root))
        self.spawn = self.enterContext(
            patch("spool.models.asyncio.create_subprocess_exec")
        )

    def test_cached_weights_and_rejected_download_leave_original_intact(self):
        target = self.folder / "qwen.gguf"
        target.write_bytes(b"approved")
        expected = local_model.digest(target)
        with patch("scripts.local_model.urllib.request.urlretrieve") as fetch:
            local_model.download("unused", target, expected)
            fetch.assert_not_called()
            fetch.side_effect = lambda _, path: path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "checksum"):
                local_model.download("unused", target, "different")
            self.assertEqual(target.read_bytes(), b"approved")

    def test_environment_routing_precedence_and_conflicts(self):
        models = {"pro": MEDIUM, "con": MEDIUM}
        url = "http://127.0.0.1:8100/v1"
        other = "http://127.0.0.1:8101/v1"
        with patch.dict(
            os.environ,
            VLLM_BASE_URL=url,
            SPOOL_PRO_URL=other,
            SPOOL_CON_URL=url,
            SPOOL_IN_FLIGHT="7",
            SPOOL_BACKEND="llama",
        ):
            with self.assertRaisesRegex(ValueError, "consistent"):
                default_compute(models, None)
            explicit = default_compute(models, url)
            self.assertEqual((explicit.slots, explicit.backend), (7, "llama"))
            os.environ["SPOOL_CON_URL"] = other
            self.assertEqual(default_compute(models, None).base_url, {MEDIUM: other})
            os.environ["SPOOL_PRO_BACKEND"] = "openai"
            with self.assertRaisesRegex(ValueError, "consistent BACKEND"):
                default_compute(models, None)

    def test_misspelled_environment_backend_is_rejected(self):
        with (
            patch.dict(os.environ, SPOOL_BACKEND="lamma"),
            self.assertRaisesRegex(ValueError, "Invalid inference backend"),
        ):
            default_compute({"pro": MEDIUM}, "http://127.0.0.1:8100/v1")

    async def test_missing_weights_fail_before_launch(self):
        local = LocalModels()
        self.assertFalse(local.available("unknown"))
        with self.assertRaises(ValueError):
            local.url("unknown")
        with self.assertRaises(Unavailable):
            await local.start(MEDIUM)
        self.spawn.assert_not_awaited()

    async def test_cold_start_reuses_model_distinct_ports_and_closes_on_error(self):
        processes = [Mock(returncode=None, wait=AsyncMock()) for _ in range(2)]
        self.spawn.side_effect = processes
        for name in ("worker", "qwen"):
            (self.folder / (name + ".gguf")).touch()
        calls = []

        def health(request):
            calls.append(str(request.url))
            if len(calls) == 1:
                raise httpx.ConnectError("warming up")
            # A server with the wrong model loaded is not ready.
            model = ["unused", "unknown", SMALL, MEDIUM][len(calls) - 1]
            return httpx.Response(200, json={"data": [{"id": model}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(health))
        with (
            patch("spool.models.httpx.AsyncClient", return_value=client),
            patch("spool.models.asyncio.sleep", new_callable=AsyncMock),
            self.assertRaisesRegex(RuntimeError, "downstream"),
        ):
            async with Local().connect(
                {"peer": SMALL, "manager": MEDIUM, "second": SMALL}
            ) as session:
                self.assertEqual(session.backend, "llama")
                self.assertEqual(len(set(session.routes.values())), 2)
                self.assertEqual(
                    calls,
                    [session.routes[SMALL] + "/models"] * 3
                    + [session.routes[MEDIUM] + "/models"],
                )
                raise RuntimeError("downstream")
        self.assertEqual(self.spawn.await_count, 2)
        for call, process in zip(self.spawn.await_args_list, processes, strict=True):
            self.assertEqual(call.args[call.args.index("--host") + 1], "127.0.0.1")
            self.assertIn("--no-ui", call.args)
            process.terminate.assert_called_once()
            process.wait.assert_awaited_once()

    async def test_cancel_cold_start_and_process_exit(self):
        (self.folder / "qwen.gguf").touch()
        stopped = Mock(returncode=1, wait=AsyncMock())
        self.spawn.return_value = stopped
        with self.assertRaisesRegex(Unavailable, "stopped"):
            async with Local().connect({"peer": MEDIUM}):
                self.fail("Stopped model was used")
        stopped.terminate.assert_not_called()
        stopped.wait.assert_awaited_once()
        active = Mock(returncode=None, wait=AsyncMock())
        self.spawn.return_value = active
        with (
            patch(
                "spool.models.httpx.AsyncClient.get", side_effect=asyncio.CancelledError
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            async with Local().connect({"peer": MEDIUM}):
                self.fail("Cancelled model was used")
        active.terminate.assert_called_once()
        active.wait.assert_awaited_once()

    async def test_llama_schema_retries_invalid_votes_without_inventing_a_result(self):
        bus = Mock(backend="llama")
        bus.request = AsyncMock(
            side_effect=[
                '{"p":true,"text":"x"}',
                '{"p":101,"text":"x"}',
                '{"p":65,"text":"ok"}',
            ]
        )
        row = await generate(bus, "a", SMALL, "system", "request", "estimate", 42)
        self.assertEqual(row, {"p": 65, "text": "ok"})
        payloads = [call.kwargs["body"] for call in bus.request.await_args_list]
        self.assertEqual([p["seed"] for p in payloads], [42, 100042, 200042])
        for payload in payloads:
            self.assertNotIn("structured_outputs", payload)
            self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        bus.request = AsyncMock(return_value="no result")
        with self.assertRaisesRegex(ValueError, "No valid model"):
            await generate(bus, "a", SMALL, "system", "request", "estimate", 42)
        self.assertEqual(bus.request.await_count, 3)
