from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from .settings import (
    CLIP_PATH,
    CONFIG_PATH,
    CORE_ROOT,
    DATA_ROOT,
    DELIVERY_ROOT,
    MODEL_PATH,
    SCORER_PATH,
    load_config,
    model_path,
    model_name,
)


def require_runtime_assets() -> None:
    required = [
        CONFIG_PATH,
        model_path() / "config.json",
        model_path() / "model.safetensors.index.json",
        CLIP_PATH / "config.json",
        CLIP_PATH / "pytorch_model.bin",
        SCORER_PATH / "config.json",
        SCORER_PATH / "model.safetensors.index.json",
        DATA_ROOT / "ft_Data" / "train-00000-of-00001.parquet",
        DATA_ROOT / "Full_Set" / "train-00000-of-00001.parquet",
        DATA_ROOT / "forget_5" / "train-00000-of-00001.parquet",
        DATA_ROOT / "retain_95" / "train-00000-of-00001.parquet",
    ]
    missing = [str(path.relative_to(DELIVERY_ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fixed delivery assets: " + ", ".join(missing))


def require_free_disk(path: Path) -> None:
    minimum_gb = float(load_config()["integration"]["minimum_free_disk_gb"])
    free_bytes = shutil.disk_usage(path).free
    if free_bytes < minimum_gb * 1024 ** 3:
        raise OSError(
            f"Insufficient free disk at {path}: {free_bytes / 1024 ** 3:.1f} GiB available, "
            f"{minimum_gb:.1f} GiB required"
        )


def core_environment(work_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "MIP_EDITOR_ROOT",
        "DATA_ROOT",
        "VLM_ROOT",
        "SCORE_MODEL",
        "REVOKE_MOBV_ENCODER",
    ):
        env.pop(name, None)
    cache_root = DELIVERY_ROOT / ".runtime_cache"
    temp_root = work_dir / "tmp"
    cache_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["models"]["default_model"] = f"assets/VLMs/{model_path().name}"
    config["models"]["default_cache_dir"] = f"assets/VLMs/{model_path().name}"
    config["delivery_scope"]["model"] = model_name()
    # project_root is interpreted relative to core/, not the config location.
    runtime_config = work_dir / "runtime_config.json"
    dump_json(runtime_config, config)
    env.update({
        "REVOKE_CONFIG": str(runtime_config),
        "OUTPUT_ROOT": str(work_dir / "outputs"),
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(CORE_ROOT), str(DELIVERY_ROOT / "src"), env.get("PYTHONPATH")))
        ),
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": str(config["integration"]["training"]["seed"]),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "REVOKE_MOBV_ENCODER": str(CLIP_PATH),
        "HF_HOME": str(cache_root / "huggingface"),
        "XDG_CACHE_HOME": str(cache_root),
        "TORCH_HOME": str(cache_root / "torch"),
        "TMPDIR": str(temp_root),
    })
    return env


def run_core(script: Path, arguments: Sequence[str], work_dir: Path) -> None:
    command = [sys.executable, str(script), *arguments]
    print(f"[delivery] running {script.name}", flush=True)
    subprocess.run(
        command,
        cwd=str(CORE_ROOT),
        env=core_environment(work_dir),
        check=True,
    )


def resolve_new_output(value: str, required_names: Sequence[str]) -> tuple[Path, bool]:
    output = Path(value).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.is_dir() and all((output / name).exists() for name in required_names):
            return output, True
        raise FileExistsError(f"Output already exists but is incomplete: {output}")
    require_free_disk(output.parent)
    return output, False


@contextmanager
def staged_output(output: Path) -> Iterator[Path]:
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.stage-", dir=str(output.parent)))
    try:
        yield stage
        os.replace(stage, output)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


@contextmanager
def temporary_work(output_parent: Path, label: str) -> Iterator[Path]:
    runtime_root = output_parent / ".runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{label}-", dir=str(runtime_root)))
    print(f"[delivery] runtime evidence: {work}", flush=True)
    try:
        yield work
    except BaseException:
        print(f"[delivery] failed run retained: {work}", flush=True)
        raise
    else:
        shutil.rmtree(work)
    try:
        runtime_root.rmdir()
    except OSError:
        pass


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement also prevents writes through hardlinked package inputs.
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def find_exactly_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern!r} below {root}, found {len(matches)}")
    return matches[0]
