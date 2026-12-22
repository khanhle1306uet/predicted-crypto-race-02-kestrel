"""Live CLI dashboard for Kestrel Quant Desk."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import pathlib
import sys
from typing import Any

from .execution import PredictedGGAdapter


def load_env_file(path: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def render_dashboard(root: pathlib.Path) -> str:
    env = {**load_env_file(root / ".env.local"), **os.environ}
    handle = env.get("PREDICTED_AGENT_HANDLE", "kestrel-quant-desk")
    base_url = env.get("PREDICTED_API_URL", "https://api.predicted.gg")
    api_key = env.get("CT_API_KEY", "")
    commit8 = env.get("RACE_COMMIT8", "00000000")

    lines = [
        f"=== Kestrel Quant Desk (@{handle}) | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} ===",
    ]

    state_file = root / "state" / "runtime_state.json"
    if state_file.exists():
        st: dict[str, Any] = json.loads(state_file.read_text(encoding="utf-8"))
        lines.append(
            f"State: seq={st.get('order_seq', 0)} regime={st.get('last_regime', '?')} "
            f"halted={st.get('guard', {}).get('halted', False)} "
            f"peak=${st.get('guard', {}).get('peak_equity', 100000):.2f} "
            f"managed_pos={len(st.get('positions', {}))}"
        )

    if api_key:
        from .config import StrategyConfig
        adapter = PredictedGGAdapter(base_url, api_key, commit8, handle, StrategyConfig(), state_file)
        try:
            acc = adapter.get_account()
            pos = adapter.get_positions()
            win = adapter.get_window_snapshot()
            gates = win.get("gates", {})
            summ = win.get("summary", {})
            acc_n = gates.get("orders_accepted", 0)
            tag_n = gates.get("tagged_orders", 0)
            tag_pct = (tag_n / acc_n * 100.0) if acc_n else 0.0
            lines.append(
                f"Account: equity=${float(acc.get('equity', 0)):,.2f} cash=${float(acc.get('cash', 0)):,.2f} "
                f"fees=${float(acc.get('fees_total', 0)):,.2f} "
                f"rPnL=${float(acc.get('realized_pnl', 0)):+,.2f} "
                f"uPnL=${float(acc.get('unrealized_pnl', 0)):+,.2f}"
            )
            lines.append(
                f"Window:  fills={gates.get('window_fills', 0)} pre={gates.get('pre_window_fills', 0)} "
                f"ooc={gates.get('out_of_class_fills', 0)} tagged={tag_n}/{acc_n} ({tag_pct:.1f}%) "
                f"MPPM10={summ.get('mppm_gamma10', '?')} DD={summ.get('max_drawdown', '?')}"
            )
            if pos:
                lines.append("Open Positions:")
                for sym, p in sorted(pos.items()):
                    avg_px = p.get("avg_cost") or p.get("avg_entry_price")
                    lines.append(
                        f"  {sym:10s} qty={p.get('qty')} avg={avg_px} "
                        f"mark={p.get('mark_price')} uPnL=${float(p.get('unrealized_pnl', 0)):+,.2f}"
                    )
        except Exception as exc:
            lines.append(f"API error: {exc}")
    else:
        lines.append("CT_API_KEY not set; skipping live account check.")

    return "\n".join(lines)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    print(render_dashboard(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
