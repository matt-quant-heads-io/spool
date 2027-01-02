import json
import re
import unittest
from unittest.mock import AsyncMock

from scripts.gpu_pilot import pilot
from spool.benchmark import DEFAULT_DEADLINE
from spool.forecast import FORECAST_PATTERN, predict
from spool.harness import TruncatedResponse


class PilotTests(unittest.IsolatedAsyncioTestCase):
    async def test_forecast_does_not_retry_router_rejections(self):
        bus = AsyncMock()
        bus.request.side_effect = ValueError("model unavailable")
        with self.assertRaisesRegex(ValueError, "model unavailable"):
            await predict(bus, "a", "m", "?", bounded=True)
        bus.request.assert_awaited_once()

    async def test_bounded_forecast_retries_a_length_stop_once(self):
        vote = {"probability": 55, "reason": "Near the midpoint."}
        bus = AsyncMock()
        bus.request.side_effect = [TruncatedResponse(), json.dumps(vote)]
        self.assertEqual(await predict(bus, "a", "m", "?", bounded=True), vote)
        bus.request.side_effect = [TruncatedResponse(), TruncatedResponse()]
        with self.assertRaises(TruncatedResponse):
            await predict(bus, "a", "m", "?", bounded=True)

    async def test_bounded_forecast_is_a_model_decision(self):
        bus = AsyncMock()
        vote = {"probability": 79, "reason": "Bid depth favors YES."}
        bus.request.return_value = json.dumps(vote, separators=(",", ":"))
        self.assertEqual(await predict(bus, "a", "m", "?", bounded=True), vote)
        body = bus.request.call_args.kwargs["body"]
        self.assertNotIn("response_format", body)
        self.assertEqual(body["structured_outputs"]["regex"], FORECAST_PATTERN)
        self.assertEqual(body["max_tokens"], 96)
        bus.request.return_value = "{}"
        with self.assertRaisesRegex(RuntimeError, "valid forecast"):
            await predict(bus, "a", "m", "?", bounded=True)

    def test_forecast_grammar_limits(self):
        def encode(p, reason):
            return json.dumps(
                {"probability": p, "reason": reason}, separators=(",", ":")
            )

        for p in range(101):
            raw = encode(p, "A" * 64)
            self.assertIsNotNone(re.fullmatch(FORECAST_PATTERN, raw))
            self.assertLess(len(raw.encode()), 96)
        for raw in [
            encode(-1, "No"),
            encode(101, "Yes"),
            encode(5, ""),
            encode(10, "X" * 65),
            encode(21, " "),
        ]:
            self.assertIsNone(re.fullmatch(FORECAST_PATTERN, raw))

    async def test_fastest_equal_probe_needs_three_full_confirmations(self):
        runs = []

        async def timed(stage, size, cap):
            runs.append((stage, size, cap))
            return {"passed": True, "slots_per_replica": cap, "seconds": size / cap}

        result = await pilot(timed, [4, 8, 16], 2, 120, 30000, 3)
        self.assertEqual(result["slots_per_replica"], 16)
        self.assertEqual(result["agents"], 1728)
        self.assertEqual([r[1] for r in runs if r[0] == "probe"], [64] * 3)
        self.assertEqual(runs[-3:], [("confirm", 1728, 16)] * 3)
        self.assertFalse(result["ceiling_reached"])

    async def test_timeout_reduces_population_and_restarts_confirmations(self):
        runs = []

        async def timed(stage, size, cap):
            runs.append((stage, size))
            elapsed = size / cap if stage != "confirm" else size / cap * 1.2
            return {
                "passed": elapsed <= 120,
                "failure": "deadline" if elapsed > 120 else None,
                "slots_per_replica": cap,
                "seconds": elapsed,
            }

        result = await pilot(timed, [8], 1, 120, 30000, 3)
        self.assertEqual(runs[-4], ("confirm", 864))
        self.assertEqual(result["agents"], 717)
        self.assertEqual(runs[-3:], [("confirm", 717)] * 3)

    async def test_six_minute_deadline_keeps_confirmation_size_fixed(self):
        self.assertEqual(DEFAULT_DEADLINE, 360)
        sizes = []

        async def timed(stage, size, cap):
            if stage == "confirm":
                sizes.append(size)
            return {
                "passed": True,
                "slots_per_replica": cap,
                "seconds": size / cap if len(sizes) != 2 else 255.0,
            }

        result = await pilot(timed, [8], 1, DEFAULT_DEADLINE, 30000, 3)
        self.assertEqual(result["agents"], 2592)
        self.assertEqual(sizes, [2592] * 3)

    async def test_ceiling_still_requires_repeats(self):
        async def timed(stage, size, cap):
            return {"passed": True, "seconds": 1, "slots_per_replica": cap}

        result = await pilot(timed, [8], 1, 120, 100, 2)
        self.assertTrue(result["ceiling_reached"])
        self.assertEqual(result["agents"], 100)

    async def test_stalled_server_is_not_a_population_limit(self):
        async def stalled(stage, size, cap):
            if stage == "confirm":
                return {"passed": False, "failure": "deadline", "calls": 0}
            return {"passed": True, "slots_per_replica": cap, "seconds": 1}

        with self.assertRaisesRegex(RuntimeError, "No model calls finished"):
            await pilot(stalled, [8], 1, DEFAULT_DEADLINE, 30000, 3)

    async def test_invalid_model_output_cannot_pass(self):
        async def broken(stage, size, cap):
            return {"passed": False, "failure": "invalid response"}

        with self.assertRaisesRegex(RuntimeError, "invalid response"):
            await pilot(broken, [8], 1, 120, 100, 2)
