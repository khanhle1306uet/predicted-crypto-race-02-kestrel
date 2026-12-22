"""Unit tests for Kestrel Quant Desk."""

from __future__ import annotations

import base64
from decimal import Decimal
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from bot.config import StrategyConfig
from bot.execution import InstrumentSpec, OrderRefusedError, PredictedGGAdapter, make_client_order_id
from bot.indicators import Candle, compute_mppm, ema, rsi
from bot.risk import ManagedPosition, PortfolioGuardState, compute_position_notional, evaluate_exit
from bot.strategies import RegimeSnapshot, SignalCandidate, evaluate_rsi_mr_4h, evaluate_trend_1h, evaluate_tsmom_daily


def _make_candles(closes: list[float], start_ts: int = 1_700_000_000, step: int = 3600) -> list[Candle]:
    out = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        op = prev * 0.999 if c >= prev else prev * 1.001
        out.append(Candle(ts=start_ts + i * step, open=op, high=max(op, c) * 1.002, low=min(op, c) * 0.998, close=c, vwap=c, volume=100.0))
    return out


class TestIndicators(unittest.TestCase):
    def test_ema_and_rsi(self) -> None:
        up = [100.0 + i for i in range(40)]
        self.assertGreater(ema(up, 8) or 0, ema(up, 24) or 0)
        self.assertGreater(rsi(up, 14) or 0, 95.0)
        down = [200.0 - i for i in range(40)]
        r_down = rsi(down, 14)
        self.assertIsNotNone(r_down)
        assert r_down is not None
        self.assertLess(r_down, 5.0)

    def test_mppm_ordering(self) -> None:
        steady = compute_mppm([0.002, 0.002], [0.0, 0.0], gamma=10.0)
        volatile = compute_mppm([0.024, -0.020], [0.0, 0.0], gamma=10.0)
        self.assertGreater(steady, volatile)
        self.assertGreater(steady, 0.0)
        self.assertLess(compute_mppm([-0.9999999], [0.0], gamma=10.0), -90.0)


class TestRiskAndExecution(unittest.TestCase):
    def test_order_tagging(self) -> None:
        self.assertEqual(make_client_order_id("abcd1234", 7), "mf1.abcd1234.7")
        with self.assertRaises(ValueError):
            make_client_order_id("short", 1)

    def test_instrument_precision(self) -> None:
        spec = InstrumentSpec("BTC-USD", Decimal("0.00006"), Decimal("0.00000001"), Decimal("0.1"))
        self.assertEqual(spec.format_qty(0.123456789), "0.12345678")
        self.assertEqual(spec.format_price(45812.37), "45812.3")

    def test_volume_cap_adaptive_downsizing(self) -> None:
        cfg = StrategyConfig(chunk_notional_usd=1000.0, chunk_spacing_sec=0.0, max_chunks_per_order=10)
        adapter = PredictedGGAdapter("https://api.predicted.gg", "k", "abcd1234", "h", cfg, pathlib.Path("unused.json"))
        adapter._instruments["BTC-USD"] = InstrumentSpec("BTC-USD", Decimal("0.00006"), Decimal("0.00000001"), Decimal("0.1"))

        calls: list[dict[str, object]] = []
        refused_once = {"buy": False, "sell": False}

        def fake_request(method: str, path: str, payload=None, retries: int = 3, auth: bool = True):
            assert payload is not None
            side = str(payload["side"])
            if not refused_once[side]:
                refused_once[side] = True
                raise OrderRefusedError(422, "order_refused", "volume_cap", {"max_qty": "0.01"}, "cap")
            calls.append(dict(payload))
            return {"order": {"status": "accepted"}, "receipt": {"order_id": f"ord_{len(calls)}"}}

        adapter._request = fake_request  # type: ignore[method-assign]
        buy_res = adapter.place_market_order_chunked("BTC-USD", "buy", total_notional=1000.0, ref_price=50000.0, volume_cap_retry_sleep_sec=0.0)
        self.assertGreaterEqual(len(buy_res), 2)
        self.assertLessEqual(float(calls[0]["notional"]), 500.0)  # 0.01 * 0.85 * 50000 = 425

        sell_res = adapter.place_market_order_chunked("BTC-USD", "sell", total_qty=0.02, ref_price=50000.0, volume_cap_retry_sleep_sec=0.0)
        self.assertGreaterEqual(len(sell_res), 2)
        self.assertLessEqual(float(sell_res[0]["request"]["qty"]) if "request" in sell_res[0] else float(calls[-2]["qty"]), 0.01)

    def test_drawdown_guard_and_profit_lock(self) -> None:
        cfg = StrategyConfig(daily_drawdown_limit_pct=0.008, profit_lock_activate_pct=0.002, profit_lock_giveback_frac=0.40)
        g = PortfolioGuardState(100_000.0, 100_000.0)
        self.assertIsNone(g.update_equity(100_500.0, cfg))
        # Locked floor = 100_000 + 500 * 0.6 = 100_300
        self.assertIsNotNone(g.update_equity(100_250.0, cfg))
        self.assertTrue(g.halted)

        g2 = PortfolioGuardState(100_000.0, 100_000.0)
        self.assertIsNotNone(g2.update_equity(99_100.0, cfg))
        self.assertTrue(g2.halted)

    def test_breakeven_ratchet_exit(self) -> None:
        cfg = StrategyConfig(t1h_be_trigger_pct=0.006, t1h_be_lock_pct=0.0024)
        reg = RegimeSnapshot("TRENDING_UP", 0.002, 0.01, False, True, 0.6)
        pos = ManagedPosition("BTC-USD", "trend_1h", 100.0, 1.0, 0, 98.5, 98.5, 100.0, 0.01, 0.025)
        self.assertIsNone(evaluate_exit(pos, 100.8, reg, cfg))
        self.assertTrue(pos.breakeven_armed)
        self.assertAlmostEqual(pos.stop_price, 100.24, places=4)
        dec = evaluate_exit(pos, 100.20, reg, cfg)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.fraction, 1.0)

    def test_position_sizing_respects_caps(self) -> None:
        cfg = StrategyConfig(max_total_exposure_frac=0.20)
        reg = RegimeSnapshot("TRENDING_UP", 0.002, 0.01, True, True, 0.7)
        cand = SignalCandidate("BTC-USD", "trend_1h", 1.0, 45000.0, 0.01, 0.015, 0.12, 0.1, 0.5, 0.025, "t")
        n = compute_position_notional(100_000.0, 15_000.0, cand, reg, cfg, available_cash=85_000.0)
        self.assertAlmostEqual(n, 5_000.0, places=2)


class TestStrategies(unittest.TestCase):
    def test_sleeves_fire_on_textbook_setups(self) -> None:
        cfg = StrategyConfig()
        reg_up = RegimeSnapshot("TRENDING_UP", 0.003, 0.02, True, True, 0.7)

        up_1d = _make_candles([100.0 * (1.01 ** i) for i in range(50)], step=86400)
        self.assertIsNotNone(evaluate_tsmom_daily("BTC-USD", up_1d, reg_up, cfg))

        # Oscillating mild uptrend so close > EMA8 > EMA24 and RSI stays in [50, 68]
        closes_1h = [100.0 + i * 0.15 + (0.6 if i % 3 == 0 else -0.3) for i in range(40)]
        closes_1h[-2] = closes_1h[-3] - 0.1
        closes_1h[-1] = closes_1h[-2] + 0.5
        up_1h = _make_candles(closes_1h, step=3600)
        self.assertIsNotNone(evaluate_trend_1h("BTC-USD", up_1h, reg_up, cfg))

        down_4h = _make_candles([100.0 - i * 0.8 for i in range(30)], step=14400)
        down_4h.append(Candle(down_4h[-1].ts + 14400, 75.5, 77.0, 75.2, 76.8, 76.2, 120.0))
        self.assertIsNotNone(evaluate_rsi_mr_4h("PAXG-USD", down_4h, RegimeSnapshot("RANGING", 0.0, 0.0, False, False, 0.4), cfg))


class TestSandboxEntrypoint(unittest.TestCase):
    def test_main_py_byte_identical(self) -> None:
        root = pathlib.Path(__file__).resolve().parent.parent
        pred = root / "PREDICTED.json"
        if not pred.exists():
            self.skipTest("PREDICTED.json not present")
        expected = pred.read_bytes()
        for _ in range(2):
            with tempfile.TemporaryDirectory() as td:
                env = dict(os.environ)
                env["MAKEFUN_BOT_DIR"] = str(root)
                env["MAKEFUN_OUTPUT_DIR"] = td
                res = subprocess.run([sys.executable, str(root / "main.py")], env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual((pathlib.Path(td) / "PREDICTED.json").read_bytes(), expected)

    def test_bind_nonce_format(self) -> None:
        pre = b"makefun predicted bind v1\npredicted-crypto-race-02\nacc\nagt"
        nonce = "mf1:" + base64.b32encode(hashlib.sha256(pre).digest()).decode("ascii").rstrip("=").lower()[:40]
        self.assertEqual(len(nonce), 44)
        self.assertTrue(nonce.startswith("mf1:"))


if __name__ == "__main__":
    unittest.main()
