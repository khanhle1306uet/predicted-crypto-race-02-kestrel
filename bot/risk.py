"""Risk management, sleeve-aware exit manager, drawdown guard & profit-lock ratchet."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import StrategyConfig
from .indicators import Candle, ema, rsi
from .strategies import RegimeSnapshot, SignalCandidate


@dataclass
class ManagedPosition:
    symbol: str
    strategy: str  # "tsmom_daily" | "rsi_mr_4h" | "trend_1h" | "adopted"
    entry_price: float
    qty: float
    entry_ts: int
    initial_stop_price: float
    stop_price: float
    highest_price: float
    atr_pct: float
    target_pct: float
    breakeven_armed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ManagedPosition:
        return cls(
            symbol=str(d["symbol"]),
            strategy=str(d.get("strategy", "adopted")),
            entry_price=float(d["entry_price"]),
            qty=float(d["qty"]),
            entry_ts=int(d.get("entry_ts", 0)),
            initial_stop_price=float(d["initial_stop_price"]),
            stop_price=float(d["stop_price"]),
            highest_price=float(d.get("highest_price", d["entry_price"])),
            atr_pct=float(d.get("atr_pct", 0.01)),
            target_pct=float(d.get("target_pct", 0.025)),
            breakeven_armed=bool(d.get("breakeven_armed", False)),
        )


@dataclass
class ExitDecision:
    symbol: str
    fraction: float
    reason: str
    urgent: bool = False


@dataclass
class PortfolioGuardState:
    session_start_equity: float
    peak_equity: float
    halted: bool = False
    halt_reason: str = ""
    cooldown_until_ts: dict[str, int] = field(default_factory=dict)

    def update_equity(self, equity: float, cfg: StrategyConfig) -> str | None:
        if self.session_start_equity <= 0:
            self.session_start_equity = equity
            self.peak_equity = equity
            return None
        if equity > self.peak_equity:
            self.peak_equity = equity
        if self.halted:
            return self.halt_reason

        dd_from_start = (equity - self.session_start_equity) / self.session_start_equity
        if dd_from_start <= -cfg.daily_drawdown_limit_pct:
            self.halted = True
            self.halt_reason = f"daily_drawdown_limit ({dd_from_start*100:.2f}%)"
            return self.halt_reason

        peak_gain = (self.peak_equity - self.session_start_equity) / self.session_start_equity
        if peak_gain >= cfg.profit_lock_activate_pct:
            locked = self.session_start_equity * (1.0 + peak_gain * (1.0 - cfg.profit_lock_giveback_frac))
            if equity <= locked:
                self.halted = True
                cur_gain = (equity - self.session_start_equity) / self.session_start_equity
                self.halt_reason = (
                    f"profit_lock_ratchet (peak={peak_gain*100:+.2f}%, locked={cur_gain*100:+.2f}%)"
                )
                return self.halt_reason
        return None

    def is_in_cooldown(self, symbol: str, now_ts: int) -> bool:
        return now_ts < self.cooldown_until_ts.get(symbol, 0)

    def set_cooldown(self, symbol: str, now_ts: int, seconds: int) -> None:
        self.cooldown_until_ts[symbol] = now_ts + seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_start_equity": self.session_start_equity,
            "peak_equity": self.peak_equity,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "cooldown_until_ts": self.cooldown_until_ts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], fallback_equity: float = 100_000.0) -> PortfolioGuardState:
        return cls(
            session_start_equity=float(d.get("session_start_equity") or fallback_equity),
            peak_equity=float(d.get("peak_equity") or fallback_equity),
            halted=bool(d.get("halted", False)),
            halt_reason=str(d.get("halt_reason", "")),
            cooldown_until_ts={str(k): int(v) for k, v in (d.get("cooldown_until_ts") or {}).items()},
        )


def compute_position_notional(
    equity: float,
    current_exposure_usd: float,
    candidate: SignalCandidate,
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    available_cash: float | None = None,
) -> float:
    if equity <= 0:
        return 0.0
    cap_frac = min(cfg.max_total_exposure_frac, cfg.exposure_cap_by_regime.get(regime.label, 0.0))
    if cap_frac <= 0:
        return 0.0
    remaining_usd = max(0.0, equity * cap_frac - current_exposure_usd)
    notional = min(equity * candidate.max_sym_frac, remaining_usd)
    if available_cash is not None:
        notional = min(notional, max(0.0, available_cash * 0.96))
    if notional < cfg.min_order_notional_usd:
        return 0.0
    return notional


def evaluate_exit(
    pos: ManagedPosition,
    cur_price: float,
    regime: RegimeSnapshot,
    cfg: StrategyConfig,
    bars_1d: Sequence[Candle] | None = None,
    bars_4h: Sequence[Candle] | None = None,
) -> ExitDecision | None:
    if cur_price <= 0 or pos.entry_price <= 0:
        return None
    if cur_price > pos.highest_price:
        pos.highest_price = cur_price

    pnl_pct = (cur_price - pos.entry_price) / pos.entry_price
    peak_pct = (pos.highest_price - pos.entry_price) / pos.entry_price

    # Emergency crash protection
    if regime.label == "BEAR_CRASH":
        return ExitDecision(symbol=pos.symbol, fraction=1.0, reason="regime_bear_crash", urgent=True)

    # Sleeve-specific dynamic rules
    if pos.strategy == "tsmom_daily":
        if bars_1d and len(bars_1d) >= cfg.tsmom_slow_ema:
            es = ema([c.close for c in bars_1d], cfg.tsmom_slow_ema)
            if es is not None and cur_price < es:
                return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"tsmom_below_ema30 ({pnl_pct*100:+.2f}%)")
        if cur_price <= pos.stop_price:
            return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"tsmom_stop ({pnl_pct*100:+.2f}%)", urgent=True)
        return None

    if pos.strategy == "rsi_mr_4h":
        if bars_4h and len(bars_4h) >= cfg.mr4h_rsi_period + 2:
            r = rsi([c.close for c in bars_4h], cfg.mr4h_rsi_period)
            if r is not None and r >= cfg.mr4h_rsi_exit:
                return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"mr4h_rsi_exit {r:.1f} ({pnl_pct*100:+.2f}%)")
        if cur_price <= pos.stop_price:
            return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"mr4h_stop ({pnl_pct*100:+.2f}%)", urgent=True)
        return None

    # Tactical trend_1h (or adopted): fee-covering breakeven ratchet + trailing + TP
    if not pos.breakeven_armed and peak_pct >= cfg.t1h_be_trigger_pct:
        be_stop = pos.entry_price * (1.0 + cfg.t1h_be_lock_pct)
        if be_stop > pos.stop_price:
            pos.stop_price = be_stop
        pos.breakeven_armed = True

    if peak_pct >= cfg.t1h_trail_trigger_pct:
        trail_stop = pos.highest_price * (1.0 - cfg.t1h_trail_dist_pct)
        if trail_stop > pos.stop_price:
            pos.stop_price = trail_stop

    if cur_price <= pos.stop_price:
        tag = "breakeven_stop" if pos.breakeven_armed else "stop_loss"
        return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"{tag} ({pnl_pct*100:+.2f}%)", urgent=True)

    if pnl_pct >= pos.target_pct:
        return ExitDecision(symbol=pos.symbol, fraction=1.0, reason=f"take_profit ({pnl_pct*100:+.2f}%)")

    return None
