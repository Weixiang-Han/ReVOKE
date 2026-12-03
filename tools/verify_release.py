"""Verify all delivered files using Python's standard library (no GPU needed)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    inventory = json.loads((root / "FILE_SHA256.json").read_text(encoding="utf-8"))
    for relative, expected in inventory["files"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or non-portable file: {relative}")
        if path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        result = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                result.update(chunk)
        if result.hexdigest() != expected["sha256"]:
            raise ValueError(f"SHA256 mismatch: {relative}")
        if path.stat().st_size > 1024 ** 3:
            print(f"[verified] {relative}", flush=True)
    print(f"[verified] {len(inventory['files'])} files; all SHA256 checks passed", flush=True)


if __name__ == "__main__":
    main()
