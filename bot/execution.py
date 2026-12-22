"""Broker adapter for predicted.gg with L2-aware chunking, precision formatting & order tagging."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import json
import math
import pathlib
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import StrategyConfig


COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)


@dataclass
class InstrumentSpec:
    symbol: str
    min_qty: Decimal
    qty_increment: Decimal
    price_increment: Decimal
    tradable: bool = True

    def round_qty(self, qty: float) -> Decimal:
        if qty <= 0 or not math.isfinite(qty):
            return Decimal("0")
        d = Decimal(f"{qty:.12f}")
        inc = self.qty_increment if self.qty_increment > 0 else Decimal("0.00000001")
        return (d // inc) * inc

    def round_price(self, price: float) -> Decimal:
        if price <= 0 or not math.isfinite(price):
            return Decimal("0")
        d = Decimal(f"{price:.12f}")
        inc = self.price_increment if self.price_increment > 0 else Decimal("0.01")
        return (d // inc) * inc

    def format_qty(self, qty: float) -> str:
        val = self.round_qty(qty)
        inc_exp = max(0, -self.qty_increment.normalize().as_tuple().exponent)
        return f"{val.quantize(Decimal(10) ** -inc_exp, rounding=ROUND_DOWN):f}"

    def format_price(self, price: float) -> str:
        val = self.round_price(price)
        inc_exp = max(0, -self.price_increment.normalize().as_tuple().exponent)
        return f"{val.quantize(Decimal(10) ** -inc_exp, rounding=ROUND_DOWN):f}"


def make_client_order_id(commit8: str, seq: int) -> str:
    if not COMMIT8_RE.match(commit8):
        raise ValueError(f"Invalid commit8 tag: {commit8!r}")
    if seq <= 0:
        raise ValueError(f"Order sequence must be positive: {seq}")
    return f"mf1.{commit8.lower()}.{seq}"


class OrderRefusedError(RuntimeError):
    """Structured HTTP refusal returned by predicted.gg (e.g. volume_cap)."""

    def __init__(
        self,
        status_code: int,
        code: str,
        reason: str,
        details: dict[str, Any],
        message: str,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.reason = reason
        self.details = details
        self.message = message
        super().__init__(f"HTTP {status_code} {code} ({reason}): {message}")


class PredictedGGAdapter:
    """REST execution adapter for predicted.gg (crypto spot only)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        commit8: str,
        handle: str,
        cfg: StrategyConfig,
        state_file: pathlib.Path,
        dry_run: bool = False,
    ) -> None:
        if not COMMIT8_RE.match(commit8):
            raise ValueError(f"RACE_COMMIT8 must be 8 hex chars, got {commit8!r}")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.commit8 = commit8.lower()
        self.handle = handle
        self.cfg = cfg
        self.state_file = state_file
        self.dry_run = dry_run
        self._instruments: dict[str, InstrumentSpec] = {}
        self.order_seq: int = 0

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": self.cfg.user_agent,
        }

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retries: int = 3,
        auth: bool = True,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = self._headers() if auth else {"Accept": "application/json", "User-Agent": self.cfg.user_agent}
        last_err: Exception | None = None
        for attempt in range(retries):
            req = Request(url, data=data, headers=headers, method=method)
            try:
                with urlopen(req, timeout=30) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:600]
                parsed_err: dict[str, Any] | None = None
                try:
                    doc = json.loads(body)
                    if isinstance(doc, dict) and (doc.get("code") or doc.get("details")):
                        parsed_err = doc
                except json.JSONDecodeError:
                    pass
                if parsed_err is not None and exc.code == 422:
                    details = parsed_err.get("details") if isinstance(parsed_err.get("details"), dict) else {}
                    raise OrderRefusedError(
                        status_code=exc.code,
                        code=str(parsed_err.get("code") or "order_refused"),
                        reason=str(details.get("reason") or ""),
                        details=details,
                        message=str(parsed_err.get("message") or body[:300]),
                    ) from exc
                last_err = RuntimeError(f"HTTP {exc.code} {method} {path}: {body[:400]}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise last_err from exc
            except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Network error {method} {path}: {exc}") from exc
        raise RuntimeError(f"Request failed {method} {path}: {last_err}")

    def load_instruments(self) -> dict[str, InstrumentSpec]:
        doc = self._request("GET", "/v1/instruments?asset_class=crypto")
        out: dict[str, InstrumentSpec] = {}
        for it in doc.get("items", []):
            sym = str(it.get("symbol") or "")
            if not sym or it.get("status") != "active" or not it.get("tradable"):
                continue
            out[sym] = InstrumentSpec(
                symbol=sym,
                min_qty=Decimal(str(it.get("min_qty") or "0.0001")),
                qty_increment=Decimal(str(it.get("qty_increment") or "0.00000001")),
                price_increment=Decimal(str(it.get("price_increment") or "0.01")),
                tradable=True,
            )
        self._instruments = out
        return out

    def get_instrument(self, symbol: str) -> InstrumentSpec | None:
        if not self._instruments:
            self.load_instruments()
        return self._instruments.get(symbol)

    def get_account(self) -> dict[str, Any]:
        return self._request("GET", "/v1/account")

    def get_positions(self) -> dict[str, dict[str, Any]]:
        doc = self._request("GET", "/v1/positions")
        out: dict[str, dict[str, Any]] = {}
        for it in doc.get("items", []):
            sym = str(it.get("symbol") or "")
            qty = float(it.get("qty") or 0.0)
            if sym and qty > 0:
                out[sym] = it
        return out

    def get_window_snapshot(self, from_iso: str = "2026-12-21T21:15:00Z", to_iso: str = "2026-12-22T21:15:00Z") -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v1/agents/{self.handle}/window?from={from_iso}&to={to_iso}&class=crypto",
            auth=False,
        )

    def get_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        doc = self._request("GET", f"/v1/orders?limit={limit}")
        return list(doc.get("items") or [])

    def sync_order_seq_from_venue(self) -> None:
        """Ensure our monotonic client_order_id counter never collides after restarts."""
        try:
            orders = self.get_orders(limit=200)
            prefix = f"mf1.{self.commit8}."
            for o in orders:
                cid = str(o.get("client_order_id") or "")
                if cid.startswith(prefix):
                    tail = cid[len(prefix):]
                    if tail.isdigit():
                        self.order_seq = max(self.order_seq, int(tail))
        except Exception:
            pass

    def _next_cid(self) -> str:
        self.order_seq += 1
        return make_client_order_id(self.commit8, self.order_seq)

    def place_market_order_chunked(
        self,
        symbol: str,
        side: str,
        total_qty: float | None = None,
        total_notional: float | None = None,
        ref_price: float = 0.0,
        volume_cap_retry_sleep_sec: float = 4.0,
    ) -> list[dict[str, Any]]:
        """Execute a spot crypto market order in L2-friendly chunks with adaptive volume_cap downsizing."""
        if side not in ("buy", "sell"):
            raise ValueError(f"Invalid side: {side}")
        spec = self.get_instrument(symbol)
        if spec is None:
            raise RuntimeError(f"Symbol {symbol} is not tradable on predicted.gg crypto")

        results: list[dict[str, Any]] = []
        base_chunk_usd = max(100.0, self.cfg.chunk_notional_usd)
        max_orders = max(1, self.cfg.max_chunks_per_order)
        orders_placed = 0

        if side == "buy":
            if total_notional is None or total_notional <= 0:
                return results
            remaining_usd = float(total_notional)
            min_usd = max(10.0, float(spec.min_qty) * ref_price) if ref_price > 0 else 10.0

            while remaining_usd >= min_usd and orders_placed < max_orders:
                chunk_usd = min(remaining_usd, base_chunk_usd)
                retries_left = 3
                filled_this_slice = False
                while retries_left > 0 and chunk_usd >= min_usd:
                    cid = self._next_cid()
                    payload: dict[str, Any] = {
                        "client_order_id": cid,
                        "symbol": symbol,
                        "asset_class": "crypto",
                        "side": "buy",
                        "type": "market",
                        "notional": f"{chunk_usd:.2f}",
                        "time_in_force": "gtc",
                    }
                    if self.dry_run:
                        results.append({"dry_run": True, "request": payload})
                        filled_this_slice = True
                        break
                    try:
                        resp = self._request("POST", "/v1/orders", payload=payload)
                        results.append(resp)
                        filled_this_slice = True
                        break
                    except OrderRefusedError as exc:
                        if exc.reason != "volume_cap":
                            if results:
                                return results
                            raise
                        raw_max = exc.details.get("max_qty")
                        max_qty = float(raw_max) if raw_max is not None else 0.0
                        if max_qty <= 0 or ref_price <= 0:
                            return results
                        capped_usd = max_qty * 0.85 * ref_price
                        if capped_usd < min_usd or Decimal(f"{(max_qty * 0.85):.12f}") < spec.min_qty:
                            return results
                        chunk_usd = min(chunk_usd, capped_usd)
                        retries_left -= 1
                        if volume_cap_retry_sleep_sec > 0:
                            time.sleep(volume_cap_retry_sleep_sec)

                if not filled_this_slice:
                    break
                orders_placed += 1
                remaining_usd -= chunk_usd
                if not self.dry_run and remaining_usd >= min_usd and orders_placed < max_orders and self.cfg.chunk_spacing_sec > 0:
                    time.sleep(self.cfg.chunk_spacing_sec)
        else:
            if total_qty is None or total_qty <= 0:
                return results
            remaining = spec.round_qty(total_qty)
            if remaining < spec.min_qty:
                return results
            chunk_qty_cap = (
                spec.round_qty(base_chunk_usd / ref_price)
                if ref_price > 0
                else remaining
            )
            if chunk_qty_cap < spec.min_qty:
                chunk_qty_cap = remaining

            while remaining >= spec.min_qty and orders_placed < max_orders:
                qty_chunk = remaining if remaining <= chunk_qty_cap else chunk_qty_cap
                if qty_chunk < spec.min_qty:
                    break
                retries_left = 3
                filled_this_slice = False
                while retries_left > 0 and qty_chunk >= spec.min_qty:
                    cid = self._next_cid()
                    payload = {
                        "client_order_id": cid,
                        "symbol": symbol,
                        "asset_class": "crypto",
                        "side": "sell",
                        "type": "market",
                        "qty": spec.format_qty(float(qty_chunk)),
                        "time_in_force": "gtc",
                    }
                    if self.dry_run:
                        results.append({"dry_run": True, "request": payload})
                        filled_this_slice = True
                        break
                    try:
                        resp = self._request("POST", "/v1/orders", payload=payload)
                        results.append(resp)
                        filled_this_slice = True
                        break
                    except OrderRefusedError as exc:
                        if exc.reason != "volume_cap":
                            if results:
                                return results
                            raise
                        raw_max = exc.details.get("max_qty")
                        max_qty = float(raw_max) if raw_max is not None else 0.0
                        if max_qty <= 0:
                            return results
                        capped_qty = spec.round_qty(max_qty * 0.85)
                        if capped_qty < spec.min_qty:
                            return results
                        qty_chunk = min(qty_chunk, capped_qty)
                        retries_left -= 1
                        if volume_cap_retry_sleep_sec > 0:
                            time.sleep(volume_cap_retry_sleep_sec)

                if not filled_this_slice:
                    break
                orders_placed += 1
                remaining -= qty_chunk
                if not self.dry_run and remaining >= spec.min_qty and orders_placed < max_orders and self.cfg.chunk_spacing_sec > 0:
                    time.sleep(self.cfg.chunk_spacing_sec)

        return results
