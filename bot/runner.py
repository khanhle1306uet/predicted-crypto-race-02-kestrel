"""Live trading runner for Kestrel Quant Desk (3-Sleeve MPPM gamma=10 Engine)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import pathlib
import signal
import sys
import time
from typing import Any

from .config import StrategyConfig
from .execution import PredictedGGAdapter
from .market_data import KrakenMarketData
from .risk import (
    ManagedPosition,
    PortfolioGuardState,
    compute_position_notional,
    evaluate_exit,
)
from .strategies import classify_regime, scan_all_sleeves


class JsonLogger:
    def __init__(self, log_path: pathlib.Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **data: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **data,
        }
        line = json.dumps(record, default=str)
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class LiveBot:
    def __init__(
        self,
        root: pathlib.Path,
        cfg: StrategyConfig,
        adapter: PredictedGGAdapter,
        market: KrakenMarketData,
        logger: JsonLogger,
    ) -> None:
        self.root = root
        self.cfg = cfg
        self.adapter = adapter
        self.market = market
        self.logger = logger
        self.state_file = root / "state" / "runtime_state.json"
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.positions: dict[str, ManagedPosition] = {}
        self.guard = PortfolioGuardState(session_start_equity=100_000.0, peak_equity=100_000.0)
        self.last_regime = "UNKNOWN"
        # Cache slow OHLC timeframes to be gentle on Kraken API rate limits
        self._cache_1d: dict[str, list[Any]] = {}
        self._cache_4h: dict[str, list[Any]] = {}
        self._cache_1d_ts = 0.0
        self._cache_4h_ts = 0.0
        self.load_state()

    def load_state(self) -> None:
        if not self.state_file.exists():
            return
        try:
            d = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.adapter.order_seq = max(self.adapter.order_seq, int(d.get("order_seq", 0)))
            self.last_regime = str(d.get("last_regime", "UNKNOWN"))
            if isinstance(d.get("guard"), dict):
                self.guard = PortfolioGuardState.from_dict(d["guard"])
            raw_pos = d.get("positions") or {}
            if isinstance(raw_pos, dict):
                self.positions = {k: ManagedPosition.from_dict(v) for k, v in raw_pos.items()}
        except Exception as exc:
            self.logger.emit("state_load_warn", error=str(exc))

    def save_state(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        payload = {
            "order_seq": self.adapter.order_seq,
            "last_regime": self.last_regime,
            "guard": self.guard.to_dict(),
            "positions": {k: v.to_dict() for k, v in self.positions.items()},
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)

    def _reconcile_positions(
        self,
        venue_pos: dict[str, dict[str, Any]],
        cur_prices: dict[str, float],
    ) -> None:
        for sym in list(self.positions.keys()):
            vp = venue_pos.get(sym)
            if not vp or float(vp.get("qty") or 0.0) <= 1e-8:
                self.logger.emit("reconcile_drop", symbol=sym)
                self.positions.pop(sym, None)
            else:
                pos = self.positions[sym]
                pos.qty = float(vp["qty"])
                avg_px = float(vp.get("avg_cost") or vp.get("avg_entry_price") or 0.0)
                if avg_px > 0 and not pos.breakeven_armed:
                    pos.entry_price = avg_px

        for sym, vp in venue_pos.items():
            if sym in self.positions:
                continue
            qty = float(vp.get("qty") or 0.0)
            entry = float(vp.get("avg_cost") or vp.get("avg_entry_price") or cur_prices.get(sym) or 0.0)
            if qty > 0 and entry > 0:
                stop_px = entry * (1.0 - self.cfg.t1h_stop_pct)
                self.positions[sym] = ManagedPosition(
                    symbol=sym,
                    strategy="adopted",
                    entry_price=entry,
                    qty=qty,
                    entry_ts=int(time.time()),
                    initial_stop_price=stop_px,
                    stop_price=stop_px,
                    highest_price=max(entry, cur_prices.get(sym, entry)),
                    atr_pct=0.015,
                    target_pct=self.cfg.t1h_tp_pct,
                )
                self.logger.emit("reconcile_adopt", symbol=sym, qty=qty, entry_price=entry)

    def _refresh_slow_ohlc(self, tradable_universe: list[str]) -> None:
        now = time.monotonic()
        if not self._cache_1d or (now - self._cache_1d_ts) > 1800:
            for sym in tradable_universe:
                try:
                    bars = self.market.fetch_ohlc(sym, interval_min=1440)
                    if len(bars) >= 35:
                        self._cache_1d[sym] = bars
                except Exception as exc:
                    self.logger.emit("ohlc_1d_err", symbol=sym, error=str(exc))
            self._cache_1d_ts = now

        if not self._cache_4h or (now - self._cache_4h_ts) > 600:
            for sym in tradable_universe:
                try:
                    bars = self.market.fetch_ohlc(sym, interval_min=240)
                    if len(bars) >= 25:
                        self._cache_4h[sym] = bars
                except Exception as exc:
                    self.logger.emit("ohlc_4h_err", symbol=sym, error=str(exc))
            self._cache_4h_ts = now

    def step(self) -> None:
        now_ts = int(time.time())
        account = self.adapter.get_account()
        equity = float(account.get("equity") or 0.0)
        cash = float(account.get("cash") or 0.0)
        if equity <= 0:
            raise RuntimeError(f"Non-positive equity: {equity}")

        instruments = self.adapter.load_instruments()
        tradable_universe = [s for s in self.cfg.universe if s in instruments]

        tickers = self.market.fetch_tickers(tradable_universe)
        cur_prices = {s: t.mid for s, t in tickers.items() if t.mid > 0}
        market_meta: dict[str, dict[str, float]] = {
            s: {"spread_bps": t.spread_bps, "vol_usd_24h": t.vol_usd_24h, "bid_ratio": 0.5}
            for s, t in tickers.items()
        }

        venue_pos = self.adapter.get_positions()
        if not self.adapter.dry_run:
            self._reconcile_positions(venue_pos, cur_prices)

        # Refresh 1d (every 30m), 4h (every 10m), and 1h (every tick for majors + BTC)
        self._refresh_slow_ohlc(tradable_universe)
        data_1h: dict[str, list[Any]] = {}
        for sym in tradable_universe:
            try:
                bars = self.market.fetch_ohlc(sym, interval_min=60)
                if len(bars) >= 35:
                    data_1h[sym] = bars
            except Exception as exc:
                self.logger.emit("ohlc_1h_err", symbol=sym, error=str(exc))

        btc_1d = self._cache_1d.get("BTC-USD", [])
        btc_1h = data_1h.get("BTC-USD", [])
        if not btc_1h:
            self.logger.emit("step_skip", reason="missing_btc_1h")
            return

        regime = classify_regime(btc_1d, btc_1h, data_1h, self.cfg)
        self.last_regime = regime.label

        halt_reason = self.guard.update_equity(equity, self.cfg)
        self.logger.emit(
            "heartbeat",
            equity=round(equity, 2),
            cash=round(cash, 2),
            regime=regime.label,
            btc_1h_up=regime.btc_1h_up,
            btc_1d_up=regime.btc_1d_above_slow,
            btc_roc_1h=round(regime.btc_roc_1h * 100, 3),
            btc_roc_6h=round(regime.btc_roc_6h * 100, 3),
            breadth=round(regime.breadth_1h_above_slow, 3),
            open_pos=len(self.positions),
            halted=self.guard.halted,
            halt_reason=halt_reason or self.guard.halt_reason,
            order_seq=self.adapter.order_seq,
        )

        # Emergency drawdown/profit-lock flatten
        if self.guard.halted:
            for sym in list(self.positions.keys()):
                pos = self.positions[sym]
                px = cur_prices.get(sym, pos.entry_price)
                res = self.adapter.place_market_order_chunked(sym, "sell", total_qty=pos.qty, ref_price=px)
                self.logger.emit("guard_flatten", symbol=sym, qty=pos.qty, chunks=len(res), reason=self.guard.halt_reason)
                if not self.adapter.dry_run:
                    self.positions.pop(sym, None)
            self.save_state()
            return

        # Evaluate exits on open positions
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            px = cur_prices.get(sym)
            if px is None or px <= 0:
                continue
            dec = evaluate_exit(
                pos=pos,
                cur_price=px,
                regime=regime,
                cfg=self.cfg,
                bars_1d=self._cache_1d.get(sym),
                bars_4h=self._cache_4h.get(sym),
            )
            if dec is None:
                continue
            sell_qty = pos.qty * min(1.0, max(0.0, dec.fraction))
            res = self.adapter.place_market_order_chunked(sym, "sell", total_qty=sell_qty, ref_price=px)
            self.logger.emit(
                "exit_order",
                symbol=sym,
                strategy=pos.strategy,
                reason=dec.reason,
                sell_qty=round(sell_qty, 8),
                price=px,
                chunks=len(res),
                dry_run=self.adapter.dry_run,
            )
            if res and not self.adapter.dry_run:
                if dec.fraction >= 0.999:
                    self.positions.pop(sym, None)
                    self.guard.set_cooldown(sym, now_ts, self.cfg.symbol_cooldown_sec)
                else:
                    pos.qty = max(0.0, pos.qty - sell_qty)

        # Scan for new entries across all 3 sleeves
        if len(self.positions) < self.cfg.max_open_positions:
            cands = scan_all_sleeves(self._cache_1d, self._cache_4h, data_1h, regime, self.cfg, market_meta=market_meta)
            # Enrich top candidates with live L2 orderbook depth
            for cand in cands[:6]:
                if cand.symbol in self.positions or self.guard.is_in_cooldown(cand.symbol, now_ts):
                    continue
                depth = self.market.fetch_depth(cand.symbol, count=15)
                if depth["spread_bps"] < 900:
                    market_meta[cand.symbol]["spread_bps"] = min(
                        market_meta[cand.symbol]["spread_bps"], depth["spread_bps"]
                    )
                market_meta[cand.symbol]["bid_ratio"] = depth["bid_ratio"]

            cands = scan_all_sleeves(self._cache_1d, self._cache_4h, data_1h, regime, self.cfg, market_meta=market_meta)
            exposure = sum(p.qty * cur_prices.get(s, p.entry_price) for s, p in self.positions.items())
            t1h_open = sum(1 for p in self.positions.values() if p.strategy == "trend_1h")

            for cand in cands:
                if len(self.positions) >= self.cfg.max_open_positions:
                    break
                if cand.symbol in self.positions or self.guard.is_in_cooldown(cand.symbol, now_ts):
                    continue
                if cand.strategy == "trend_1h" and t1h_open >= self.cfg.t1h_max_positions:
                    continue
                notional = compute_position_notional(
                    equity=equity,
                    current_exposure_usd=exposure,
                    candidate=cand,
                    regime=regime,
                    cfg=self.cfg,
                    available_cash=cash,
                )
                if notional <= 0:
                    continue
                res = self.adapter.place_market_order_chunked(
                    cand.symbol, "buy", total_notional=notional, ref_price=cand.price
                )
                self.logger.emit(
                    "entry_order",
                    symbol=cand.symbol,
                    strategy=cand.strategy,
                    score=round(cand.score, 3),
                    notional=round(notional, 2),
                    price=cand.price,
                    bid_ratio=round(cand.bid_ratio, 3),
                    spread_bps=round(cand.spread_bps, 2),
                    reason=cand.reason,
                    chunks=len(res),
                    dry_run=self.adapter.dry_run,
                )
                if res and not self.adapter.dry_run:
                    stop_px = cand.price * (1.0 - cand.stop_pct)
                    self.positions[cand.symbol] = ManagedPosition(
                        symbol=cand.symbol,
                        strategy=cand.strategy,
                        entry_price=cand.price,
                        qty=notional / cand.price,
                        entry_ts=now_ts,
                        initial_stop_price=stop_px,
                        stop_price=stop_px,
                        highest_price=cand.price,
                        atr_pct=cand.atr_pct,
                        target_pct=cand.target_pct,
                    )
                    if cand.strategy == "trend_1h":
                        t1h_open += 1
                    exposure += notional
                    cash = max(0.0, cash - notional * (1.0 + self.cfg.fee_bps_per_side / 10_000.0))

        self.save_state()


def _load_env_file(path: pathlib.Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kestrel Quant Desk live crypto bot")
    parser.add_argument("--once", action="store_true", help="Run a single strategy cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate signals without submitting live orders")
    parser.add_argument("--interval", type=int, default=None, help="Poll interval seconds")
    args = parser.parse_args(argv)

    root = pathlib.Path(__file__).resolve().parent.parent
    _load_env_file(root / ".env.local")

    base_url = os.environ.get("PREDICTED_API_URL", "").strip() or os.environ.get("CT_API_URL", "").strip() or "https://api.predicted.gg"
    api_key = os.environ.get("CT_API_KEY", "").strip()
    commit8 = os.environ.get("RACE_COMMIT8", "").strip().lower()
    handle = os.environ.get("PREDICTED_AGENT_HANDLE", "kestrel-quant-desk").strip()
    if not api_key:
        print("ERROR: CT_API_KEY is required (set in environment or .env.local)", file=sys.stderr)
        return 1
    if not commit8:
        print("ERROR: RACE_COMMIT8 is required (first 8 hex chars of submitted commit SHA)", file=sys.stderr)
        return 1

    cfg = StrategyConfig()
    if args.interval is not None:
        cfg.poll_interval_sec = max(15, args.interval)

    state_file = root / "state" / "runtime_state.json"
    log_path = root / "logs" / "bot.jsonl"
    logger = JsonLogger(log_path)
    adapter = PredictedGGAdapter(
        base_url=base_url,
        api_key=api_key,
        commit8=commit8,
        handle=handle,
        cfg=cfg,
        state_file=state_file,
        dry_run=args.dry_run,
    )
    adapter.sync_order_seq_from_venue()
    market = KrakenMarketData(user_agent=cfg.user_agent)

    bot = LiveBot(root=root, cfg=cfg, adapter=adapter, market=market, logger=logger)
    stop_flag = {"stop": False}

    def _handle_sig(signum: int, _frame: Any) -> None:
        logger.emit("shutdown_signal", signal=signum)
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    logger.emit(
        "startup",
        handle=handle,
        commit8=commit8,
        dry_run=args.dry_run,
        interval_sec=cfg.poll_interval_sec,
        universe=list(cfg.universe),
        order_seq=adapter.order_seq,
    )

    while not stop_flag["stop"]:
        t0 = time.monotonic()
        try:
            bot.step()
        except Exception as exc:
            logger.emit("cycle_error", error=str(exc))
        if args.once or stop_flag["stop"]:
            break
        elapsed = time.monotonic() - t0
        sleep_s = max(1.0, cfg.poll_interval_sec - elapsed)
        deadline = time.monotonic() + sleep_s
        while time.monotonic() < deadline and not stop_flag["stop"]:
            time.sleep(min(1.0, deadline - time.monotonic()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
