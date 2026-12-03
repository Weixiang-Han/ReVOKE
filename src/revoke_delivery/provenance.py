"""Content-based identity of the actual local backbone, checked before use."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .model_package import sha256_file
from .runtime import load_json
from .settings import model_key, model_name, model_path, DELIVERY_ROOT


def verify_model(expected: dict | None = None) -> dict:
    root = model_path()
    config = load_json(root / "config.json")
    index = load_json(root / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    if not shards:
        raise ValueError("Empty model weight index")
    names = set(shards)
    names.update(p.relative_to(root).as_posix() for p in root.rglob("*")
                 if p.is_file() and p.suffix in {".json", ".py", ".txt", ".model", ".jinja"})
    files = {}
    for name in sorted(names):
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing/invalid model file: {name}")
        print(f"[model verification] SHA256 {name}", flush=True)
        files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    official_status = "not_provided"
    reference = DELIVERY_ROOT / "config" / "intern_download_manifest.json"
    if model_key() == "intern" and reference.is_file():
        official = {row["Path"]: row for row in load_json(reference) if row.get("Sha256")}
        for name, actual in files.items():
            if name in official and actual["sha256"] != official[name]["Sha256"]:
                raise ValueError(f"Model differs from download manifest: {name}")
        if not all(name in official for name in shards):
            raise ValueError("Download manifest does not cover every weight shard")
        official_status = "download_manifest_matched"
    if expected and identity != expected["content_sha256"]:
        raise ValueError("Base model content differs from the training-time model")
    expected_type = "intern_s2_preview" if model_key() == "intern" else "qwen3_vl"
    if config.get("model_type") != expected_type:
        raise ValueError(f"Unexpected model architecture: {config.get('model_type')}")
    return {"status": "verified", "model_key": model_key(), "model": model_name(),
            "reference_verification": official_status,
            "model_type": config["model_type"], "content_sha256": identity,
            "method": "SHA256 of weight shards, index, configuration, processor and local model code",
            "files": files}
