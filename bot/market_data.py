"""Kraken public market data client with Coinbase fallback and local JSON cache."""

from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import DEFAULT_KRAKEN_MAP, STABLECOIN_SYMBOLS
from .indicators import Candle, orderbook_metrics


KRAKEN_BASE = "https://api.kraken.com/0/public"
COINBASE_BASE = "https://api.exchange.coinbase.com"


@dataclass
class TickerSnapshot:
    symbol: str
    bid: float
    ask: float
    last: float
    vwap_24h: float
    vol_usd_24h: float
    open_today: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0 if (self.bid > 0 and self.ask > 0) else self.last

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return ((self.ask - self.bid) / m * 10_000.0) if (m > 0 and self.ask >= self.bid) else 999.0


class KrakenMarketData:
    """Fetches real-time & historical OHLC, Ticker, and L2 Depth directly from Kraken."""

    def __init__(
        self,
        user_agent: str = "KestrelQuantDesk/1.0 (+https://predicted.gg)",
        cache_dir: pathlib.Path | None = None,
        min_request_gap_sec: float = 0.25,
    ) -> None:
        self.user_agent = user_agent
        self.cache_dir = cache_dir
        self.min_request_gap_sec = min_request_gap_sec
        self._last_req_ts = 0.0
        self._symbol_map: dict[str, str] = dict(DEFAULT_KRAKEN_MAP)
        self._reverse_map: dict[str, str] = {v: k for k, v in self._symbol_map.items()}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_json(self, url: str, timeout: int = 20, retries: int = 3) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(retries):
            gap = time.monotonic() - self._last_req_ts
            if gap < self.min_request_gap_sec:
                time.sleep(self.min_request_gap_sec - gap)
            req = Request(url, headers={"Accept": "application/json", "User-Agent": self.user_agent})
            try:
                self._last_req_ts = time.monotonic()
                with urlopen(req, timeout=timeout) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
                return doc if isinstance(doc, dict) else {}
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Market data fetch failed for {url}: {last_err}")

    def _kraken_get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        qs = f"?{urlencode(params)}" if params else ""
        doc = self._get_json(f"{KRAKEN_BASE}/{path}{qs}")
        errors = doc.get("error") or []
        if errors:
            raise RuntimeError(f"Kraken API error on {path}: {errors}")
        res = doc.get("result")
        return res if isinstance(res, dict) else {}

    def refresh_asset_pairs(self) -> dict[str, str]:
        """Refresh mapping from predicted.gg symbols (BTC-USD) to Kraken pair keys."""
        res = self._kraken_get("AssetPairs")
        for pair_key, info in res.items():
            ws = str(info.get("wsname") or "")
            if not ws.endswith("/USD"):
                continue
            base = ws.split("/", 1)[0]
            if base == "XBT":
                base = "BTC"
            elif base == "XDG":
                base = "DOGE"
            sym = f"{base}-USD"
            if sym not in STABLECOIN_SYMBOLS:
                self._symbol_map[sym] = pair_key
                self._reverse_map[pair_key] = sym
        return dict(self._symbol_map)

    def kraken_pair(self, symbol: str) -> str:
        return self._symbol_map.get(symbol, symbol.replace("-", ""))

    def fetch_tickers(self, symbols: list[str]) -> dict[str, TickerSnapshot]:
        pairs = [self.kraken_pair(s) for s in symbols if s in self._symbol_map or s not in STABLECOIN_SYMBOLS]
        if not pairs:
            return {}
        out: dict[str, TickerSnapshot] = {}
        try:
            res = self._kraken_get("Ticker", {"pair": ",".join(pairs)})
            for k, info in res.items():
                sym = self._reverse_map.get(k)
                if not sym:
                    continue
                ask = float(info["a"][0])
                bid = float(info["b"][0])
                last = float(info["c"][0])
                vwap = float(info["p"][1])
                vol_base = float(info["v"][1])
                open_px = float(info["o"])
                out[sym] = TickerSnapshot(
                    symbol=sym,
                    bid=bid,
                    ask=ask,
                    last=last,
                    vwap_24h=vwap,
                    vol_usd_24h=vol_base * vwap,
                    open_today=open_px,
                )
        except Exception:
            # Cross-exchange fallback via Coinbase public ticker
            for sym in symbols:
                snap = self._fetch_coinbase_ticker(sym)
                if snap is not None:
                    out[sym] = snap
        return out

    def _fetch_coinbase_ticker(self, symbol: str) -> TickerSnapshot | None:
        try:
            req = Request(
                f"{COINBASE_BASE}/products/{symbol}/ticker",
                headers={"Accept": "application/json", "User-Agent": self.user_agent},
            )
            with urlopen(req, timeout=10) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            bid = float(doc.get("bid") or 0.0)
            ask = float(doc.get("ask") or 0.0)
            last = float(doc.get("price") or 0.0)
            vol = float(doc.get("volume") or 0.0)
            if last <= 0:
                return None
            return TickerSnapshot(
                symbol=symbol,
                bid=bid or last,
                ask=ask or last,
                last=last,
                vwap_24h=last,
                vol_usd_24h=vol * last,
                open_today=last,
            )
        except Exception:
            return None

    def fetch_ohlc(
        self,
        symbol: str,
        interval_min: int = 15,
        since: int | None = None,
        use_cache: bool = False,
        cache_ttl_sec: int = 3600,
    ) -> list[Candle]:
        """Fetch up to ~720 OHLC candles from Kraken for `symbol`."""
        cache_file = (
            self.cache_dir / f"ohlc_{symbol}_{interval_min}.json"
            if (self.cache_dir and use_cache and since is None)
            else None
        )
        if cache_file and cache_file.exists():
            age = time.time() - cache_file.stat().st_mtime
            if age < cache_ttl_sec:
                raw_rows = json.loads(cache_file.read_text(encoding="utf-8"))
                return [Candle(**r) for r in raw_rows]

        pair = self.kraken_pair(symbol)
        params: dict[str, Any] = {"pair": pair, "interval": interval_min}
        if since is not None:
            params["since"] = since
        res = self._kraken_get("OHLC", params)
        rows = None
        for k, v in res.items():
            if k != "last" and isinstance(v, list):
                rows = v
                break
        if not rows:
            return []
        candles: list[Candle] = []
        for r in rows:
            candles.append(
                Candle(
                    ts=int(r[0]),
                    open=float(r[1]),
                    high=float(r[2]),
                    low=float(r[3]),
                    close=float(r[4]),
                    vwap=float(r[5]),
                    volume=float(r[6]),
                    count=int(r[7]),
                )
            )
        candles.sort(key=lambda c: c.ts)
        if cache_file:
            cache_file.write_text(
                json.dumps([c.__dict__ for c in candles]),
                encoding="utf-8",
            )
        return candles

    def fetch_depth(self, symbol: str, count: int = 15) -> dict[str, float]:
        pair = self.kraken_pair(symbol)
        try:
            res = self._kraken_get("Depth", {"pair": pair, "count": count})
            book = None
            for v in res.values():
                if isinstance(v, dict) and "bids" in v and "asks" in v:
                    book = v
                    break
            if not book:
                return {"mid": 0.0, "spread_bps": 999.0, "bid_depth_usd": 0.0, "ask_depth_usd": 0.0, "bid_ratio": 0.5}
            bids = [(float(p), float(q)) for p, q, *_ in book["bids"]]
            asks = [(float(p), float(q)) for p, q, *_ in book["asks"]]
            return orderbook_metrics(bids, asks, depth_levels=min(10, count))
        except Exception:
            return {"mid": 0.0, "spread_bps": 999.0, "bid_depth_usd": 0.0, "ask_depth_usd": 0.0, "bid_ratio": 0.5}
