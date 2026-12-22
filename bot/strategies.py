"""3-Sleeve Multi-Horizon Signal Engine for Kestrel Quant Desk.

Sleeves:
  1. tsmom_daily:  Core Daily Time-Series Momentum + BTC regime gate (2Y validated)
  2. rsi_mr_4h:    4-Hour Capitulation RSI Mean-Reversion (120d bear-market validated plateau)
  3. trend_1h:     1-Hour Majors Trend Reclaim (30d validated, tight-spread majors only)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .config import StrategyConfig
from .indicators import Candle, atr_pct, ema, roc, rsi


@dataclass
class RegimeSnapshot:
    label: str  # TRENDING_UP | RANGING | WEAK_PULLBACK | BEAR_CRASH
    btc_roc_1h: float
    btc_roc_6h: float
    btc_1d_above_slow: bool
    btc_1h_up: bool
    breadth_1h_above_slow: float
    details: dict[str, float] = field(default_factory=dict)


@dataclass
class SignalCandidate:
    symbol: str
    strategy: str  # "tsmom_daily" | "rsi_mr_4h" | "trend_1h"
    score: float
    price: float
    atr_pct: float
    stop_pct: float
    max_sym_frac: float
    spread_bps: float
    bid_ratio: float
    target_pct: float
    reason: str


def classify_regime(
    btc_1d: Sequence[Candle],
    btc_1h: Sequence[Candle],
    universe_1h: dict[str, Sequence[Candle]],
    cfg: StrategyConfig,
) -> RegimeSnapshot:
    closes_1d = [c.close for c in btc_1d]
    closes_1h = [c.close for c in btc_1h]

    btc_roc_1h = roc(closes_1h, 1) or 0.0
    btc_roc_6h = roc(closes_1h, 6) or 0.0

    d_slow = ema(closes_1d, cfg.tsmom_slow_ema) if len(closes_1d) >= cfg.tsmom_slow_ema else None
    btc_1d_above_slow = bool(d_slow is not None and closes_1d and closes_1d[-1] > d_slow)

    h_fast = ema(closes_1h, cfg.t1h_ema_fast) if len(closes_1h) >= cfg.t1h_ema_fast else None
    h_slow = ema(closes_1h, cfg.t1h_ema_slow) if len(closes_1h) >= cfg.t1h_ema_slow else None
    btc_1h_up = bool(h_fast and h_slow and closes_1h and h_fast > h_slow and closes_1h[-1] > h_slow)

    above = 0
    total = 0
    for bars in universe_1h.values():
        if len(bars) < cfg.t1h_ema_slow + 2:
            continue
        cs = [c.close for c in bars]
        es = ema(cs, cfg.t1h_ema_slow)
        if es is not None:
            total += 1
            if cs[-1] > es:
                above += 1
    breadth = (above / total) if total > 0 else 0.5

    if btc_roc_6h <= cfg.crash_roc_6h or btc_roc_1h <= cfg.crash_roc_1h:
        label = "BEAR_CRASH"
    elif btc_1d_above_slow or (btc_1h_up and breadth >= 0.50):
        label = "TRENDING_UP"
    elif not btc_1h_up and breadth < 0.35:
        label = "WEAK_PULLBACK"
    else:
        label = "RANGING"

    return RegimeSnapshot(
        label=label,
        btc_roc_1h=btc_roc_1h,
        btc_roc_6h=btc_roc_6h,
        btc_1d_above_slow=btc_1d_above_slow,
        btc_1h_up=btc_1h_up,
        breadth_1h_above_slow=breadth,
        details={
            "btc_close": closes_1h[-1] if closes_1h else 0.0,
            "btc_1h_ema_fast": h_fast or 0.0,
            "btc_1h_ema_slow": h_slow or 0.0,
            "btc_1d_ema_slow": d_slow or 0.0,
        },
    )


def evaluate_tsmom_daily(
    symbol: str,
    bars_1d: Sequence[Candle],
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    spread_bps: float = 2.0,
    bid_ratio: float = 0.5,
) -> SignalCandidate | None:
    """Sleeve 1: Core Daily TSMOM + BTC Regime Gate."""
    if not cfg.enable_tsmom_daily or not regime.btc_1d_above_slow:
        return None
    if len(bars_1d) < cfg.tsmom_slow_ema + 5:
        return None
    if spread_bps > cfg.max_spread_bps or bid_ratio < cfg.min_l2_bid_ratio:
        return None

    cs = [c.close for c in bars_1d]
    ef = ema(cs, cfg.tsmom_fast_ema)
    es = ema(cs, cfg.tsmom_slow_ema)
    r_slow = roc(cs, cfg.tsmom_slow_ema) or 0.0
    if not (ef and es and cs[-1] > ef > es and r_slow > 0):
        return None

    a = atr_pct(bars_1d, 14) or 0.03
    score = 1.5 + min(2.0, r_slow / max(0.01, a))
    return SignalCandidate(
        symbol=symbol,
        strategy="tsmom_daily",
        score=score,
        price=cs[-1],
        atr_pct=a,
        stop_pct=cfg.tsmom_stop_pct,
        max_sym_frac=cfg.tsmom_max_sym_frac,
        spread_bps=spread_bps,
        bid_ratio=bid_ratio,
        target_pct=0.25,
        reason=f"tsmom_1d roc30={r_slow*100:+.1f}% e10/30={(ef/es-1)*100:+.2f}% atr={a*100:.2f}%",
    )


def evaluate_rsi_mr_4h(
    symbol: str,
    bars_4h: Sequence[Candle],
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    spread_bps: float = 2.0,
    bid_ratio: float = 0.5,
) -> SignalCandidate | None:
    """Sleeve 2: 4h Capitulation RSI Mean-Reversion (broad IS+OOS profitable plateau)."""
    if not cfg.enable_rsi_mr_4h or regime.label == "BEAR_CRASH":
        return None
    if len(bars_4h) < cfg.mr4h_rsi_period + 6:
        return None
    if spread_bps > cfg.max_spread_bps or bid_ratio < cfg.min_l2_bid_ratio:
        return None

    cs = [c.close for c in bars_4h]
    r = rsi(cs, cfg.mr4h_rsi_period)
    if r is None or r > cfg.mr4h_rsi_entry:
        return None

    last = bars_4h[-1]
    hammer = last.range > 0 and (last.lower_wick / last.range) >= 0.42
    if not (last.is_bullish or hammer):
        return None

    a = atr_pct(bars_4h, 14) or 0.02
    vol_scaled_frac = min(cfg.mr4h_max_sym_frac, max(0.04, cfg.mr4h_target_vol / max(0.005, a)))
    score = 1.0 + (cfg.mr4h_rsi_entry - r) * 0.12
    return SignalCandidate(
        symbol=symbol,
        strategy="rsi_mr_4h",
        score=score,
        price=cs[-1],
        atr_pct=a,
        stop_pct=cfg.mr4h_stop_pct,
        max_sym_frac=vol_scaled_frac,
        spread_bps=spread_bps,
        bid_ratio=bid_ratio,
        target_pct=max(0.015, a * 2.0),
        reason=f"mr_4h rsi14={r:.1f}<={cfg.mr4h_rsi_entry:.0f} rev={'bull' if last.is_bullish else 'hammer'} atr={a*100:.2f}%",
    )


def evaluate_trend_1h(
    symbol: str,
    bars_1h: Sequence[Candle],
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    spread_bps: float = 2.0,
    bid_ratio: float = 0.5,
) -> SignalCandidate | None:
    """Sleeve 3: 1h Tight-Spread Majors Trend Reclaim."""
    if not cfg.enable_trend_1h or not regime.btc_1h_up or regime.label == "BEAR_CRASH":
        return None
    if symbol not in cfg.majors_universe:
        return None
    if len(bars_1h) < cfg.t1h_ema_slow + 8:
        return None
    if spread_bps > cfg.majors_max_spread_bps or bid_ratio < cfg.min_l2_bid_ratio:
        return None

    cs = [c.close for c in bars_1h]
    ef = ema(cs, cfg.t1h_ema_fast)
    es = ema(cs, cfg.t1h_ema_slow)
    r = rsi(cs, 14)
    if not (ef and es and r is not None):
        return None
    if not (cs[-1] > ef > es and cfg.t1h_rsi_min <= r <= cfg.t1h_rsi_max):
        return None

    a = atr_pct(bars_1h, 14) or 0.01
    sep = (ef - es) / es
    # Score rewards clean non-overextended trend with tight spread
    rsi_center_bonus = max(0.0, 1.0 - abs(r - 58.0) / 14.0)
    score = 0.70 + min(0.35, sep * 40.0) + 0.15 * rsi_center_bonus - (spread_bps * 0.015)
    return SignalCandidate(
        symbol=symbol,
        strategy="trend_1h",
        score=score,
        price=cs[-1],
        atr_pct=a,
        stop_pct=cfg.t1h_stop_pct,
        max_sym_frac=cfg.t1h_max_sym_frac,
        spread_bps=spread_bps,
        bid_ratio=bid_ratio,
        target_pct=cfg.t1h_tp_pct,
        reason=f"trend_1h e8/24={sep*100:+.2f}% rsi={r:.1f} sp={spread_bps:.1f}bps",
    )


def scan_all_sleeves(
    data_1d: dict[str, Sequence[Candle]],
    data_4h: dict[str, Sequence[Candle]],
    data_1h: dict[str, Sequence[Candle]],
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    market_meta: dict[str, dict[str, float]] | None = None,
) -> list[SignalCandidate]:
    """Scan all three sleeves across the universe and return best signal per symbol."""
    if regime.label == "BEAR_CRASH":
        return []
    meta = market_meta or {}
    best_by_sym: dict[str, SignalCandidate] = {}

    for sym in cfg.universe:
        m = meta.get(sym, {})
        vol_usd = m.get("vol_usd_24h", 1e9)
        if vol_usd < cfg.min_24h_vol_usd:
            continue
        sp = m.get("spread_bps", 2.0)
        br = m.get("bid_ratio", 0.5)

        cands: list[SignalCandidate] = []
        if sym in data_1d:
            c1 = evaluate_tsmom_daily(sym, data_1d[sym], regime, cfg, spread_bps=sp, bid_ratio=br)
            if c1 is not None:
                cands.append(c1)
        if sym in data_4h:
            c2 = evaluate_rsi_mr_4h(sym, data_4h[sym], regime, cfg, spread_bps=sp, bid_ratio=br)
            if c2 is not None:
                cands.append(c2)
        if sym in data_1h:
            c3 = evaluate_trend_1h(sym, data_1h[sym], regime, cfg, spread_bps=sp, bid_ratio=br)
            if c3 is not None:
                cands.append(c3)

        if cands:
            best_by_sym[sym] = max(cands, key=lambda c: c.score)

    return sorted(best_by_sym.values(), key=lambda c: c.score, reverse=True)
