"""Offline sandbox entrypoint for Kestrel Quant Desk (predicted-crypto-race-02).

Validates and deterministically copies /bot/PREDICTED.json to /output/PREDICTED.json
using Python 3.13 standard library modules only (no network, env_secrets: false).
Live multi-sleeve trading executes outside the sandbox via `python -m bot.runner`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

MAX_BIND_BYTES = 16_384


def verify_bind_payload(raw_bytes: bytes) -> dict[str, object]:
    """Ensure PREDICTED.json satisfies competition size and structural invariants."""
    if not raw_bytes:
        raise ValueError("PREDICTED.json is empty")
    if len(raw_bytes) > MAX_BIND_BYTES:
        raise ValueError(f"PREDICTED.json exceeds {MAX_BIND_BYTES} bytes ({len(raw_bytes)})")
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("PREDICTED.json root must be a JSON object")
    order = doc.get("order")
    receipt = doc.get("receipt")
    if not isinstance(order, dict) or not isinstance(receipt, dict):
        raise ValueError("PREDICTED.json must include object fields 'order' and 'receipt'")
    if not receipt.get("signature"):
        raise ValueError("PREDICTED.json receipt is missing 'signature'")
    if not doc.get("handle") and not receipt.get("agent_id"):
        raise ValueError("PREDICTED.json must include 'handle' or 'receipt.agent_id'")
    return doc


def copy_bind_receipt(bot_dir: Path, output_dir: Path) -> str:
    """Validate source receipt and write byte-identical copy into output directory."""
    src_path = bot_dir / "PREDICTED.json"
    raw = src_path.read_bytes()
    doc = verify_bind_payload(raw)

    output_dir.mkdir(parents=True, exist_ok=True)
    dst_path = output_dir / "PREDICTED.json"
    tmp_path = output_dir / ".PREDICTED.json.tmp"
    tmp_path.write_bytes(raw)
    tmp_path.replace(dst_path)

    digest = hashlib.sha256(raw).hexdigest()
    handle = doc.get("handle") or doc["receipt"].get("agent_id")
    print(f"Copied verified PREDICTED.json for @{handle} ({len(raw)} bytes, sha256={digest[:16]})", file=sys.stderr)
    return digest


def main() -> int:
    bot_dir = Path(os.environ.get("MAKEFUN_BOT_DIR", "/bot"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    try:
        copy_bind_receipt(bot_dir, output_dir)
    except Exception as exc:
        print(f"Bind receipt copy failed from {bot_dir}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
