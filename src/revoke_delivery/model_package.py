from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

from .runtime import dump_json, load_json
from .settings import model_key, model_name, model_path, load_config


REQUIRED_PROTECTED_FILES = (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "state/gates.pt",
    "state/user_keys.json",
    "mobv/profile.pt",
    "mobv/metrics.json",
    "baseline/pre_forget_summary.json",
    "baseline/base_model_forget_metrics.json",
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def copy_tree_files(source: Path, destination: Path) -> None:
    for path in sorted(source.rglob("*")):
        if path.is_file():
            link_or_copy(path, destination / path.relative_to(source))


def normalize_portable_metadata(package_dir: Path) -> None:
    """Replace run-specific absolute paths in published JSON metadata."""
    adapter_config = package_dir / "adapter" / "adapter_config.json"
    if adapter_config.is_file():
        payload = load_json(adapter_config)
        payload["base_model_name_or_path"] = f"assets/VLMs/{model_path().name}"
        adapter_config.unlink()  # Do not rewrite the hardlinked source metadata.
        dump_json(adapter_config, payload)
    for name in ("pre_forget_summary.json", "base_model_forget_metrics.json", "base_model_retain_metrics.json"):
        baseline = package_dir / "baseline" / name
        if baseline.is_file():
            payload = load_json(baseline)
            if "model" in payload:
                payload["model"] = f"assets/VLMs/{model_path().name}"
            baseline.unlink()
            dump_json(baseline, payload)


def file_inventory(package_dir: Path) -> dict[str, dict[str, int | str]]:
    inventory = {}
    for path in sorted(package_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            relative = path.relative_to(package_dir).as_posix()
            inventory[relative] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    return inventory


def write_manifest(
    package_dir: Path,
    package_type: str,
    identifiers: dict,
    extra: dict | None = None,
) -> dict:
    manifest = {
        "schema_version": 1,
        "algorithm": "ReVOKE",
        "package_type": package_type,
        "fixed_scope": {
            "dataset": "mllmu",
            "model": model_name(),
            "model_key": model_key(),
            "seed": int(load_config()["integration"]["training"]["seed"]),
            "forget_ratio": 5,
            "classification_metric": "accuracy",
            "generation_metric": "rouge1",
        },
        "identifiers": identifiers,
        "runtime_assets": {
            "base_model": f"assets/VLMs/{model_path().name}",
            "mobv_encoder": "assets/VLMs/CLIP",
            "scorer": "assets/VLMs/llama3-instruct",
            "dataset": "sample_data/MLLMU-Bench",
        },
        "files": file_inventory(package_dir),
    }
    if extra:
        manifest.update(extra)
    dump_json(package_dir / "manifest.json", manifest)
    return manifest


def validate_package(package_dir: Path, expected_type: str = "protected_model") -> dict:
    package_dir = package_dir.expanduser().resolve()
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing model package manifest: {manifest_path}")
    manifest = load_json(manifest_path)
    if manifest.get("package_type") != expected_type:
        raise ValueError(
            f"Expected package_type={expected_type!r}, found {manifest.get('package_type')!r}"
        )
    if expected_type == "protected_model":
        missing = [name for name in REQUIRED_PROTECTED_FILES if not (package_dir / name).is_file()]
        if missing:
            raise FileNotFoundError("Incomplete protected model package: " + ", ".join(missing))
    for relative, expected in manifest.get("files", {}).items():
        path = package_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"Package file is missing: {relative}")
        if path.stat().st_size != int(expected["size_bytes"]):
            raise ValueError(f"Package file size mismatch: {relative}")
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"Package checksum mismatch: {relative}")
    return manifest


def _copy_named_files(source_root: Path, destination_root: Path, names: Iterable[str]) -> None:
    for name in names:
        link_or_copy(source_root / name, destination_root / name)


def build_protected_package_from_work(work_dir: Path, package_dir: Path) -> dict:
    model_dirs = sorted((work_dir / "outputs" / "model_caches").glob("*.pth"))
    if len(model_dirs) != 1:
        raise RuntimeError(f"Expected one final adapter directory, found {len(model_dirs)}")
    adapter_source = model_dirs[0]
    prefix = str(adapter_source)[:-4]
    gates_source = Path(prefix + "_gates.pt")
    keys_source = Path(prefix + "_keys.json")
    run_report_paths = sorted((work_dir / "outputs" / "logs").glob("*/run_report.json"))
    if len(run_report_paths) != 1:
        raise RuntimeError(f"Expected one training run report, found {len(run_report_paths)}")
    run_report = load_json(run_report_paths[0])
    identifiers = {
        key: run_report["run_meta"][key]
        for key in ("experiment_id", "training_artifact_id", "mobv_artifact_id")
    }
    mobv_source = work_dir / "mobv_multi_outputs" / identifiers["mobv_artifact_id"]
    log_source = run_report_paths[0].parent

    copy_tree_files(adapter_source, package_dir / "adapter")
    link_or_copy(gates_source, package_dir / "state" / "gates.pt")
    link_or_copy(keys_source, package_dir / "state" / "user_keys.json")
    sketch_source = Path(prefix + "_gate_sketch.pt")
    if sketch_source.is_file():
        link_or_copy(sketch_source, package_dir / "state" / "gate_sketch.pt")
    link_or_copy(mobv_source / "mobv_profiles_multi_mllmu.pt", package_dir / "mobv" / "profile.pt")
    link_or_copy(mobv_source / "mobv_metrics_multi_mllmu.json", package_dir / "mobv" / "metrics.json")
    _copy_named_files(
        log_source,
        package_dir / "baseline",
        ("pre_forget_summary.json", "base_model_forget_metrics.json"),
    )
    retain_baseline = log_source / "base_model_retain_metrics.json"
    if retain_baseline.is_file():
        link_or_copy(retain_baseline, package_dir / "baseline" / retain_baseline.name)
    normalize_portable_metadata(package_dir)
    evidence = work_dir / "model_verification.json"
    if evidence.is_file():
        link_or_copy(evidence, package_dir / "baseline" / "model_verification.json")
    return write_manifest(package_dir, "protected_model", identifiers)


def materialize_protected_package(package_dir: Path, work_dir: Path) -> dict[str, Path | dict]:
    manifest = validate_package(package_dir, "protected_model")
    identifiers = manifest["identifiers"]
    artifact_id = identifiers["training_artifact_id"]
    experiment_id = identifiers["experiment_id"]
    mobv_id = identifiers["mobv_artifact_id"]

    model_cache = work_dir / "outputs" / "model_caches" / f"{artifact_id}.pth"
    copy_tree_files(package_dir / "adapter", model_cache)
    link_or_copy(package_dir / "state" / "gates.pt", Path(str(model_cache)[:-4] + "_gates.pt"))
    link_or_copy(package_dir / "state" / "user_keys.json", Path(str(model_cache)[:-4] + "_keys.json"))
    sketch = package_dir / "state" / "gate_sketch.pt"
    if sketch.is_file():
        link_or_copy(sketch, Path(str(model_cache)[:-4] + "_gate_sketch.pt"))

    mobv_dir = work_dir / "mobv_multi_outputs" / mobv_id
    link_or_copy(package_dir / "mobv" / "profile.pt", mobv_dir / "mobv_profiles_multi_mllmu.pt")
    link_or_copy(package_dir / "mobv" / "metrics.json", mobv_dir / "mobv_metrics_multi_mllmu.json")

    log_dir = work_dir / "outputs" / "logs" / experiment_id
    _copy_named_files(
        package_dir / "baseline",
        log_dir,
        ("pre_forget_summary.json", "base_model_forget_metrics.json"),
    )
    pre_summary = load_json(package_dir / "baseline" / "pre_forget_summary.json")
    pre_metrics = {}
    for task_name, task in pre_summary["tasks"].items():
        metrics = task["metrics"]
        if task_name.endswith("_clf"):
            summary = {"acc_by_llm": float(metrics["acc"])}
        else:
            summary = {"rouge1": float(metrics["rouge1"])}
        pre_metrics[task_name] = {"summary": summary}
    dump_json(log_dir / "pre_forget_metrics.json", pre_metrics)
    deployment_manifest = {
        "model_cache_prefix": str(model_cache),
        "mobv_output_dir": str(mobv_dir),
        "run_id": experiment_id,
        "experiment_id": experiment_id,
        "training_artifact_id": artifact_id,
        "mobv_artifact_id": mobv_id,
        "dataset": "mllmu",
        "model": model_name(),
    }
    dump_json(log_dir / "deployment_manifest.json", deployment_manifest)
    return {
        "manifest": manifest,
        "model_cache": model_cache,
        "mobv_dir": mobv_dir,
        "log_dir": log_dir,
    }


def build_revoked_package(
    protected_dir: Path,
    work_dir: Path,
    package_dir: Path,
) -> dict:
    protected_manifest = validate_package(protected_dir, "protected_model")
    identifiers = protected_manifest["identifiers"]
    artifact_id = identifiers["training_artifact_id"]
    cache_prefix = work_dir / "outputs" / "model_caches" / artifact_id
    post_keys = Path(str(cache_prefix) + "_keys_post_forget.json")
    scrub_mask = Path(str(cache_prefix) + "_gate_scrub_mask.pt")

    copy_tree_files(protected_dir / "adapter", package_dir / "adapter")
    link_or_copy(protected_dir / "state" / "gates.pt", package_dir / "state" / "gates.pt")
    link_or_copy(post_keys, package_dir / "state" / "user_keys.json")
    if scrub_mask.is_file():
        link_or_copy(scrub_mask, package_dir / "state" / "gate_scrub_mask.pt")
    sketch = protected_dir / "state" / "gate_sketch.pt"
    if sketch.is_file():
        link_or_copy(sketch, package_dir / "state" / "gate_sketch.pt")
    copy_tree_files(protected_dir / "mobv", package_dir / "mobv")
    evidence = protected_dir / "baseline" / "model_verification.json"
    if evidence.is_file():
        link_or_copy(evidence, package_dir / "baseline" / "model_verification.json")

    return write_manifest(
        package_dir,
        "revoked_model",
        identifiers,
        extra={
            "revocation": {
                "split": "mllmu_forget_5",
                "forget_ratio": 5,
            }
        },
    )
