"""Multi-horizon walk-forward backtester for Kestrel Quant Desk (3-Sleeve Engine).

Simulates exact predicted.gg Kraken spot economics:
  - 10 bps fee per side (20 bps round-trip)
  - 2 bps slippage per side (24 bps total round-trip drag)
  - Annualized Goetzmann-Ingersoll-Spiegel-Welch MPPM(gamma=10) & MPPM(gamma=3)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import pathlib
from typing import Callable

from .config import StrategyConfig
from .indicators import Candle, atr_pct, compute_mppm, ema, roc, rsi
from .market_data import KrakenMarketData


@dataclass
class SleeveBacktestResult:
    sleeve: str
    horizon: str
    start_equity: float
    end_equity: float
    total_return_pct: float
    mppm_gamma10: float
    mppm_gamma3: float
    max_drawdown_pct: float
    profit_factor: float
    win_rate_pct: float
    trades: int
    fees_usd: float


def _run_panel(
    data: dict[str, list[Candle]],
    sleeve: str,
    horizon: str,
    entry_fn: Callable,
    exit_fn: Callable,
    max_pos: int,
    max_sym_frac: float,
    total_cap_frac: float,
    stop_pct: float,
    start_i: int,
    end_i: int | None = None,
    fee_side: float = 0.0010,
    slip_side: float = 0.0002,
    cooldown_bars: int = 0,
    target_vol: float | None = None,
    symbols: tuple[str, ...] | None = None,
    be_trigger_pct: float | None = None,
    be_lock_pct: float = 0.0024,
) -> SleeveBacktestResult:
    btc = data["BTC-USD"]
    ts_list = [c.ts for c in btc]
    idx_map = {s: {c.ts: i for i, c in enumerate(b)} for s, b in data.items()}
    stop_i = min(len(ts_list), end_i) if end_i is not None else len(ts_list)
    active_syms = [s for s in (symbols or tuple(data.keys())) if s in data]

    cash = 100_000.0
    pos: dict[str, dict] = {}
    trades: list[float] = []
    fees = 0.0
    day_op: dict[str, float] = {}
    day_cl: dict[str, float] = {}
    cur_d: str | None = None
    peak, mdd = 100_000.0, 0.0
    cd: dict[str, int] = {}

    def eq_at(ts: int) -> float:
        e = cash
        for s, p in pos.items():
            si = idx_map[s].get(ts)
            e += p["q"] * (data[s][si].close if si is not None else p["e"])
        return e

    for i in range(start_i, stop_i):
        ts = ts_list[i]
        d = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        e0 = eq_at(ts)
        if d != cur_d:
            cur_d = d
            day_op[d] = e0

        for s in list(pos.keys()):
            si = idx_map[s].get(ts)
            if si is None:
                continue
            bars = data[s][max(0, si - 90) : si + 1]
            px = bars[-1].close
            p = pos[s]
            p["hi"] = max(p["hi"], px)
            pk_pct = (p["hi"] - p["e"]) / p["e"]
            if be_trigger_pct is not None and pk_pct >= be_trigger_pct:
                p["stp"] = max(p["stp"], p["e"] * (1.0 + be_lock_pct))
            if px <= p["stp"] or exit_fn(s, bars, p, data, ts, idx_map):
                fpx = px * (1.0 - slip_side)
                proc = p["q"] * fpx
                fee = proc * fee_side
                cash += proc - fee
                fees += fee
                trades.append((fpx - p["e"]) * p["q"] - fee - p["ef"])
                del pos[s]
                if cooldown_bars > 0:
                    cd[s] = i + cooldown_bars

        if len(pos) < max_pos:
            cands = []
            for s in active_syms:
                if s in pos or i < cd.get(s, -1):
                    continue
                si = idx_map[s].get(ts)
                if si is None or si < start_i:
                    continue
                bars = data[s][max(0, si - 90) : si + 1]
                sc = entry_fn(s, bars, data, ts, idx_map)
                if sc is not None and sc > 0:
                    cands.append((sc, s, bars))
            cands.sort(reverse=True, key=lambda x: x[0])
            e0 = eq_at(ts)
            exp = sum(p["q"] * data[s][idx_map[s][ts]].close for s, p in pos.items() if ts in idx_map[s])
            for _, s, bars in cands:
                if len(pos) >= max_pos:
                    break
                sym_cap = max_sym_frac
                if target_vol is not None:
                    a = atr_pct(bars, 14) or 0.02
                    sym_cap = min(max_sym_frac, max(0.04, target_vol / max(0.005, a)))
                notl = min(e0 * sym_cap, e0 * total_cap_frac - exp, cash * 0.96)
                if notl < 250.0:
                    continue
                px = bars[-1].close
                fpx = px * (1.0 + slip_side)
                fee = notl * fee_side
                if cash < notl + fee:
                    continue
                cash -= notl + fee
                fees += fee
                exp += notl
                pos[s] = {"q": notl / fpx, "e": fpx, "hi": fpx, "stp": fpx * (1.0 - stop_pct), "ef": fee}

        e1 = eq_at(ts)
        day_cl[d] = e1
        peak = max(peak, e1)
        mdd = max(mdd, (peak - e1) / peak)

    dr = [(day_cl[d] - day_op[d]) / day_op[d] for d in sorted(day_op) if day_op[d] > 0]
    end_eq = eq_at(ts_list[stop_i - 1])
    gw = sum(x for x in trades if x > 0)
    gl = abs(sum(x for x in trades if x < 0))
    pf = gw / gl if gl > 1e-6 else (99.0 if gw > 0 else 0.0)
    wr = (sum(1 for x in trades if x > 0) / len(trades) * 100.0) if trades else 0.0
    return SleeveBacktestResult(
        sleeve=sleeve,
        horizon=horizon,
        start_equity=100_000.0,
        end_equity=end_eq,
        total_return_pct=(end_eq / 100_000.0 - 1.0) * 100.0,
        mppm_gamma10=compute_mppm(dr, [0.00003] * len(dr), 10.0),
        mppm_gamma3=compute_mppm(dr, [0.00003] * len(dr), 3.0),
        max_drawdown_pct=mdd * 100.0,
        profit_factor=pf,
        win_rate_pct=wr,
        trades=len(trades),
        fees_usd=fees,
    )


def run_all_validations(cfg: StrategyConfig | None = None, cache_dir: pathlib.Path | None = None) -> list[SleeveBacktestResult]:
    cfg = cfg or StrategyConfig()
    root = pathlib.Path(__file__).resolve().parent.parent
    cdir = cache_dir or (root / "data")
    md = KrakenMarketData(user_agent=cfg.user_agent, cache_dir=cdir)

    d1d = {s: md.fetch_ohlc(s, 1440, use_cache=True, cache_ttl_sec=14400) for s in cfg.universe}
    d1d = {s: b for s, b in d1d.items() if len(b) >= 200}
    d4h = {s: md.fetch_ohlc(s, 240, use_cache=True, cache_ttl_sec=14400) for s in cfg.universe}
    d4h = {s: b for s, b in d4h.items() if len(b) >= 300}
    d1h = {s: md.fetch_ohlc(s, 60, use_cache=True, cache_ttl_sec=7200) for s in cfg.majors_universe}
    d1h = {s: b for s, b in d1h.items() if len(b) >= 300}

    fee_s = cfg.fee_bps_per_side / 10_000.0
    slip_s = cfg.slippage_bps_per_side / 10_000.0

    # Sleeve 1: Daily TSMOM + BTC gate
    def tsmom_e(s, bars, data, ts, idx_map):
        bi = idx_map["BTC-USD"].get(ts)
        if bi is None or bi < cfg.tsmom_slow_ema + 5:
            return 0.0
        bcs = [c.close for c in data["BTC-USD"][max(0, bi - 90) : bi + 1]]
        bes = ema(bcs, cfg.tsmom_slow_ema)
        if not (bes and bcs[-1] > bes):
            return 0.0
        cs = [c.close for c in bars]
        ef, es = ema(cs, cfg.tsmom_fast_ema), ema(cs, cfg.tsmom_slow_ema)
        if ef and es and cs[-1] > ef > es and (roc(cs, cfg.tsmom_slow_ema) or 0) > 0:
            return (roc(cs, cfg.tsmom_slow_ema) or 0) / max(0.005, atr_pct(bars, 14) or 0.02)
        return 0.0

    def tsmom_x(s, bars, p, data, ts, idx_map):
        es = ema([c.close for c in bars], cfg.tsmom_slow_ema)
        return es is None or bars[-1].close < es

    # Sleeve 2: 4h Capitulation RSI-MR
    def mr4h_e(s, bars, data, ts, idx_map):
        r = rsi([c.close for c in bars], cfg.mr4h_rsi_period)
        if r is not None and r <= cfg.mr4h_rsi_entry and bars[-1].is_bullish:
            return cfg.mr4h_rsi_entry - r + 1.0
        return 0.0

    def mr4h_x(s, bars, p, data, ts, idx_map):
        r = rsi([c.close for c in bars], cfg.mr4h_rsi_period)
        return r is not None and r >= cfg.mr4h_rsi_exit

    # Sleeve 3: 1h Majors Trend Reclaim
    def t1h_e(s, bars, data, ts, idx_map):
        bi = idx_map["BTC-USD"].get(ts)
        if bi is None or bi < cfg.t1h_ema_slow + 5:
            return 0.0
        bcs = [c.close for c in data["BTC-USD"][max(0, bi - 40) : bi + 1]]
        bef, bes = ema(bcs, cfg.t1h_ema_fast), ema(bcs, cfg.t1h_ema_slow)
        if not (bef and bes and bef > bes and bcs[-1] > bes):
            return 0.0
        cs = [c.close for c in bars]
        ef, es = ema(cs, cfg.t1h_ema_fast), ema(cs, cfg.t1h_ema_slow)
        r = rsi(cs, 14) or 50
        if ef and es and cs[-1] > ef > es and cfg.t1h_rsi_min <= r <= cfg.t1h_rsi_max:
            return (ef / es - 1.0) * 100.0
        return 0.0

    def t1h_x(s, bars, p, data, ts, idx_map):
        return (bars[-1].close - p["e"]) / p["e"] >= cfg.t1h_tp_pct

    def bh_e(s, bars, data, ts, idx_map):
        return 1.0 if s == "BTC-USD" else 0.0

    def bh_x(s, bars, p, data, ts, idx_map):
        return False

    split_4h = int(len(d4h["BTC-USD"]) * 0.65)
    results = [
        _run_panel(d1d, "BTC Buy&Hold", "2Y-1D", bh_e, bh_x, 1, 1.0, 1.0, 0.99, 45, fee_side=fee_s, slip_side=slip_s),
        _run_panel(d1d, "tsmom_daily", "2Y-1D (12% cap)", tsmom_e, tsmom_x, 3, cfg.tsmom_max_sym_frac, 0.30, cfg.tsmom_stop_pct, 45, fee_side=fee_s, slip_side=slip_s, target_vol=0.003),
        _run_panel(d1d, "tsmom_daily", "2Y-1D (25% cap)", tsmom_e, tsmom_x, 3, 0.25, 0.75, cfg.tsmom_stop_pct, 45, fee_side=fee_s, slip_side=slip_s, target_vol=0.006),
        _run_panel(d4h, "BTC Buy&Hold", "120D-4H", bh_e, bh_x, 1, 1.0, 1.0, 0.99, 45, fee_side=fee_s, slip_side=slip_s),
        _run_panel(d4h, "rsi_mr_4h", "120D-4H FULL", mr4h_e, mr4h_x, 3, cfg.mr4h_max_sym_frac, 0.25, cfg.mr4h_stop_pct, 45, fee_side=fee_s, slip_side=slip_s, target_vol=cfg.mr4h_target_vol),
        _run_panel(d4h, "rsi_mr_4h", "78D-4H IS", mr4h_e, mr4h_x, 3, cfg.mr4h_max_sym_frac, 0.25, cfg.mr4h_stop_pct, 45, end_i=split_4h, fee_side=fee_s, slip_side=slip_s, target_vol=cfg.mr4h_target_vol),
        _run_panel(d4h, "rsi_mr_4h", "42D-4H OOS", mr4h_e, mr4h_x, 3, cfg.mr4h_max_sym_frac, 0.25, cfg.mr4h_stop_pct, split_4h, fee_side=fee_s, slip_side=slip_s, target_vol=cfg.mr4h_target_vol),
        _run_panel(d1h, "BTC Buy&Hold", "30D-1H", bh_e, bh_x, 1, 1.0, 1.0, 0.99, 40, fee_side=fee_s, slip_side=slip_s),
        _run_panel(d1h, "trend_1h", "30D-1H Majors", t1h_e, t1h_x, cfg.t1h_max_positions, cfg.t1h_max_sym_frac, 0.16, cfg.t1h_stop_pct, 40, fee_side=fee_s, slip_side=slip_s, cooldown_bars=8, symbols=cfg.majors_universe, be_trigger_pct=cfg.t1h_be_trigger_pct, be_lock_pct=cfg.t1h_be_lock_pct),
    ]
    return results


def main() -> int:
    results = run_all_validations()
    print("=== Kestrel Quant Desk Multi-Horizon Validation (10 bps fee + 2 bps slippage / side) ===")
    for r in results:
        print(
            f"{r.sleeve:14s} | {r.horizon:16s} | ret={r.total_return_pct:+7.2f}% "
            f"| MPPM10={r.mppm_gamma10:+6.3f} | DD={r.max_drawdown_pct:5.2f}% "
            f"| PF={r.profit_factor:5.2f} | WR={r.win_rate_pct:4.1f}% | n={r.trades:3d} | fees=${r.fees_usd:6.0f}"
        )
    root = pathlib.Path(__file__).resolve().parent.parent
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "backtest_summary.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
