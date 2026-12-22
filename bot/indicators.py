"""Pure-Python technical indicators and microstructure metrics (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class Candle:
    ts: int  # Unix timestamp in seconds
    open: float
    high: float
    low: float
    close: float
    vwap: float
    volume: float
    count: int = 0

    @property
    def range(self) -> float:
        return max(0.0, self.high - self.low)

    @property
    def body(self) -> float:
        return self.close - self.open

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def lower_wick(self) -> float:
        return max(0.0, min(self.open, self.close) - self.low)

    @property
    def upper_wick(self) -> float:
        return max(0.0, self.high - max(self.open, self.close))


def sma(values: Sequence[float], period: int) -> float | None:
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / float(period)


def sma_series(values: Sequence[float], period: int) -> list[float]:
    if period <= 0 or len(values) < period:
        return []
    out: list[float] = []
    window_sum = sum(values[:period])
    out.append(window_sum / period)
    for i in range(period, len(values)):
        window_sum += values[i] - values[i - period]
        out.append(window_sum / period)
    return out


def ema_series(values: Sequence[float], period: int) -> list[float]:
    if period <= 0 or len(values) < period:
        return []
    k = 2.0 / (period + 1.0)
    seed = sum(values[:period]) / float(period)
    out = [seed]
    cur = seed
    for v in values[period:]:
        cur = (v - cur) * k + cur
        out.append(cur)
    return out


def ema(values: Sequence[float], period: int) -> float | None:
    s = ema_series(values, period)
    return s[-1] if s else None


def stddev(values: Sequence[float], period: int) -> float | None:
    if period <= 1 or len(values) < period:
        return None
    window = values[-period:]
    mu = sum(window) / float(period)
    var = sum((x - mu) ** 2 for x in window) / float(period)
    return math.sqrt(max(0.0, var))


def zscore(values: Sequence[float], period: int) -> float | None:
    mu = sma(values, period)
    sd = stddev(values, period)
    if mu is None or sd is None or sd <= 1e-12:
        return None
    return (values[-1] - mu) / sd


def bollinger_bands(
    values: Sequence[float], period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float] | None:
    """Return (lower, mid, upper)."""
    mu = sma(values, period)
    sd = stddev(values, period)
    if mu is None or sd is None:
        return None
    return (mu - num_std * sd, mu, mu + num_std * sd)


def rsi(values: Sequence[float], period: int = 14) -> float | None:
    if period <= 0 or len(values) <= period:
        return None
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        d = values[i] - values[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    avg_gain = gains / period
    avg_loss = losses / period
    for i in range(period + 1, len(values)):
        d = values[i] - values[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def true_range(prev_close: float, candle: Candle) -> float:
    return max(
        candle.high - candle.low,
        abs(candle.high - prev_close),
        abs(candle.low - prev_close),
    )


def atr(candles: Sequence[Candle], period: int = 14) -> float | None:
    if period <= 0 or len(candles) <= period:
        return None
    trs = [true_range(candles[i - 1].close, candles[i]) for i in range(1, len(candles))]
    val = sum(trs[:period]) / period
    for tr in trs[period:]:
        val = (val * (period - 1) + tr) / period
    return val


def atr_pct(candles: Sequence[Candle], period: int = 14) -> float | None:
    val = atr(candles, period)
    if val is None or not candles or candles[-1].close <= 0:
        return None
    return val / candles[-1].close


def adx(candles: Sequence[Candle], period: int = 14) -> float | None:
    if period <= 0 or len(candles) < period * 2 + 2:
        return None
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    trs: list[float] = []
    for i in range(1, len(candles)):
        up = candles[i].high - candles[i - 1].high
        down = candles[i - 1].low - candles[i].low
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)
        trs.append(true_range(candles[i - 1].close, candles[i]))

    tr_s = sum(trs[:period])
    pdm_s = sum(plus_dm[:period])
    mdm_s = sum(minus_dm[:period])
    dxs: list[float] = []

    for i in range(period, len(trs)):
        tr_s = tr_s - (tr_s / period) + trs[i]
        pdm_s = pdm_s - (pdm_s / period) + plus_dm[i]
        mdm_s = mdm_s - (mdm_s / period) + minus_dm[i]
        if tr_s <= 1e-12:
            dxs.append(0.0)
            continue
        pdi = 100.0 * (pdm_s / tr_s)
        mdi = 100.0 * (mdm_s / tr_s)
        denom = pdi + mdi
        dxs.append(100.0 * abs(pdi - mdi) / denom if denom > 1e-12 else 0.0)

    if len(dxs) < period:
        return None
    val = sum(dxs[:period]) / period
    for dx in dxs[period:]:
        val = (val * (period - 1) + dx) / period
    return val


def donchian(candles: Sequence[Candle], period: int) -> tuple[float, float] | None:
    """Return (lowest_low, highest_high) over the prior `period` closed bars."""
    if period <= 0 or len(candles) < period:
        return None
    window = candles[-period:]
    return (min(c.low for c in window), max(c.high for c in window))


def rolling_vwap(candles: Sequence[Candle], period: int = 24) -> float | None:
    if period <= 0 or len(candles) < period:
        return None
    window = candles[-period:]
    vol_sum = sum(max(0.0, c.volume) for c in window)
    if vol_sum <= 1e-12:
        return sum(c.close for c in window) / float(period)
    pv = sum((c.vwap if c.vwap > 0 else (c.high + c.low + c.close) / 3.0) * max(0.0, c.volume) for c in window)
    return pv / vol_sum


def roc(values: Sequence[float], bars: int) -> float | None:
    if bars <= 0 or len(values) <= bars:
        return None
    prev = values[-bars - 1]
    if prev <= 1e-12:
        return None
    return (values[-1] - prev) / prev


def realized_vol(values: Sequence[float], period: int = 24) -> float | None:
    """Return per-bar standard deviation of log returns."""
    if period <= 1 or len(values) <= period:
        return None
    rets: list[float] = []
    for i in range(len(values) - period, len(values)):
        p0, p1 = values[i - 1], values[i]
        if p0 > 0 and p1 > 0:
            rets.append(math.log(p1 / p0))
    if len(rets) < 2:
        return None
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(max(0.0, var))


def orderbook_metrics(
    bids: Sequence[tuple[float, float]],
    asks: Sequence[tuple[float, float]],
    depth_levels: int = 10,
) -> dict[str, float]:
    """Compute spread_bps, bid_depth_usd, ask_depth_usd, bid_ratio, mid."""
    if not bids or not asks:
        return {"mid": 0.0, "spread_bps": 999.0, "bid_depth_usd": 0.0, "ask_depth_usd": 0.0, "bid_ratio": 0.5}
    best_bid = bids[0][0]
    best_ask = asks[0][0]
    mid = (best_bid + best_ask) / 2.0
    spread_bps = ((best_ask - best_bid) / mid * 10_000.0) if mid > 0 else 999.0
    bid_usd = sum(p * q for p, q in bids[:depth_levels])
    ask_usd = sum(p * q for p, q in asks[:depth_levels])
    tot = bid_usd + ask_usd
    bid_ratio = (bid_usd / tot) if tot > 0 else 0.5
    return {
        "mid": mid,
        "spread_bps": spread_bps,
        "bid_depth_usd": bid_usd,
        "ask_depth_usd": ask_usd,
        "bid_ratio": bid_ratio,
    }


def compute_mppm(daily_returns: Sequence[float], rfs: Sequence[float] | None = None, gamma: float = 10.0) -> float:
    """Compute exact annualized Goetzmann-Ingersoll-Spiegel-Welch MPPM(gamma)."""
    if not daily_returns:
        return 0.0
    t = len(daily_returns)
    if rfs is None:
        rf_list = [0.0] * t
    else:
        rf_list = list(rfs)
    g_sum = 0.0
    exponent = 1.0 - gamma
    for i, r in enumerate(daily_returns):
        rf = rf_list[i] if i < len(rf_list) else 0.0
        ratio = (1.0 + r) / (1.0 + rf)
        if ratio <= 1e-6:
            return -100.0
        g_sum += ratio ** exponent
    avg = g_sum / float(t)
    if avg <= 0.0 or not math.isfinite(avg):
        return -100.0
    return (365.0 / exponent) * math.log(avg)
