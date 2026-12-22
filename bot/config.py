"""Configuration models for Kestrel Quant Desk (3-Sleeve MPPM gamma=10 Crypto Engine)."""

from __future__ import annotations

from dataclasses import dataclass, field


# Core liquid crypto universe mapped 1:1 to Kraken REST pair names.
# Stablecoins (SOFID-USD, EURC-USD) are excluded from alpha rotation.
DEFAULT_KRAKEN_MAP: dict[str, str] = {
    "BTC-USD": "XXBTZUSD",
    "ETH-USD": "XETHZUSD",
    "SOL-USD": "SOLUSD",
    "ZEC-USD": "XZECZUSD",
    "XRP-USD": "XXRPZUSD",
    "HYPE-USD": "HYPEUSD",
    "SUI-USD": "SUIUSD",
    "LTC-USD": "XLTCZUSD",
    "TRX-USD": "TRXUSD",
    "XLM-USD": "XXLMZUSD",
    "DOGE-USD": "XDGUSD",
    "LINK-USD": "LINKUSD",
    "AVAX-USD": "AVAXUSD",
    "AAVE-USD": "AAVEUSD",
    "UNI-USD": "UNIUSD",
    "NEAR-USD": "NEARUSD",
    "TAO-USD": "TAOUSD",
    "ADA-USD": "ADAUSD",
    "INJ-USD": "INJUSD",
    "PAXG-USD": "PAXGUSD",
}

STABLECOIN_SYMBOLS: frozenset[str] = frozenset({
    "SOFID-USD",
    "EURC-USD",
    "USDC-USD",
    "USDT-USD",
    "DAI-USD",
})

# Full liquid universe for Daily TSMOM + 4h Capitulation RSI-MR
DEFAULT_UNIVERSE: tuple[str, ...] = (
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "XRP-USD",
    "ZEC-USD",
    "HYPE-USD",
    "SUI-USD",
    "LTC-USD",
    "DOGE-USD",
    "TRX-USD",
    "XLM-USD",
    "LINK-USD",
    "PAXG-USD",
)

# Tight-spread liquid majors for tactical 1h trend reclaim
MAJORS_UNIVERSE: tuple[str, ...] = (
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "XRP-USD",
    "DOGE-USD",
    "LTC-USD",
    "PAXG-USD",
    "TRX-USD",
)


@dataclass
class StrategyConfig:
    """Parameters validated across 2Y daily, 120d 4h, and 30d 1h Kraken OHLC history."""

    # Universe & venue microstructure filters
    universe: tuple[str, ...] = DEFAULT_UNIVERSE
    majors_universe: tuple[str, ...] = MAJORS_UNIVERSE
    max_spread_bps: float = 10.0
    majors_max_spread_bps: float = 5.0
    min_24h_vol_usd: float = 900_000.0
    min_l2_bid_ratio: float = 0.40

    # Transaction cost model (predicted.gg Kraken spot = 10 bps/side)
    fee_bps_per_side: float = 10.0
    slippage_bps_per_side: float = 2.0

    # Global crash gate (BTC 1h / 6h)
    crash_roc_6h: float = -0.045
    crash_roc_1h: float = -0.025

    # Sleeve 1: Core Daily TSMOM + BTC Regime Gate (2Y validated: +126% / PF=4.25 vs BTC -49.4%)
    enable_tsmom_daily: bool = True
    tsmom_fast_ema: int = 10
    tsmom_slow_ema: int = 30
    tsmom_stop_pct: float = 0.065
    tsmom_max_sym_frac: float = 0.12

    # Sleeve 2: 4h Capitulation RSI Mean-Reversion (120d plateau: +0.74..+1.06%, PF=1.10..1.21, IS & OOS +)
    enable_rsi_mr_4h: bool = True
    mr4h_rsi_period: int = 14
    mr4h_rsi_entry: float = 27.0
    mr4h_rsi_exit: float = 52.0
    mr4h_stop_pct: float = 0.045
    mr4h_max_sym_frac: float = 0.10
    mr4h_target_vol: float = 0.0025  # ATR-inverse vol targeting

    # Sleeve 3: 1h Majors Trend Reclaim (30d validated: +0.73%, MPPM10=+0.042, PF=1.39, DD=1.11%)
    enable_trend_1h: bool = True
    t1h_ema_fast: int = 8
    t1h_ema_slow: int = 24
    t1h_rsi_min: float = 50.0
    t1h_rsi_max: float = 68.0
    t1h_stop_pct: float = 0.015
    t1h_be_trigger_pct: float = 0.0060  # +60 bps -> ratchet stop to +24 bps (covers RT fees)
    t1h_be_lock_pct: float = 0.0024
    t1h_tp_pct: float = 0.025
    t1h_trail_trigger_pct: float = 0.012
    t1h_trail_dist_pct: float = 0.006
    t1h_max_sym_frac: float = 0.08
    t1h_max_positions: int = 2

    # Portfolio exposure caps (long-only spot, disciplined for MPPM gamma=10)
    max_open_positions: int = 3
    max_total_exposure_frac: float = 0.28
    exposure_cap_by_regime: dict[str, float] = field(default_factory=lambda: {
        "TRENDING_UP": 0.28,
        "RANGING": 0.20,
        "WEAK_PULLBACK": 0.14,
        "BEAR_CRASH": 0.00,
    })
    min_order_notional_usd: float = 250.0

    # Portfolio drawdown guard & profit-lock ratchet
    daily_drawdown_limit_pct: float = 0.0075  # -0.75% session floor => flatten & halt
    profit_lock_activate_pct: float = 0.0020  # Activate ratchet at +0.20% session gain
    profit_lock_giveback_frac: float = 0.40  # Keep at least 60% of peak session gains
    symbol_cooldown_sec: int = 4 * 3600  # 4h cooldown after exit to prevent whipsaw

    # Live execution & L2-aware chunking
    poll_interval_sec: int = 60
    chunk_notional_usd: float = 1200.0  # Reduces L2 slippage & clears min_fills organically
    chunk_spacing_sec: float = 3.5
    max_chunks_per_order: int = 10
    user_agent: str = "KestrelQuantDesk/1.0 (+https://predicted.gg)"

    @property
    def round_trip_cost_pct(self) -> float:
        return (self.fee_bps_per_side + self.slippage_bps_per_side) * 2.0 / 10_000.0
