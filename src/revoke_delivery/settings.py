from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


DELIVERY_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = DELIVERY_ROOT / "core"
CONFIG_PATH = DELIVERY_ROOT / "config" / "revoke_qwen3_mllmu.json"
MODEL_PATH = DELIVERY_ROOT / "assets" / "VLMs" / "qwen3"
CLIP_PATH = DELIVERY_ROOT / "assets" / "VLMs" / "CLIP"
SCORER_PATH = DELIVERY_ROOT / "assets" / "VLMs" / "llama3-instruct"
DATA_ROOT = DELIVERY_ROOT / "sample_data" / "MLLMU-Bench"

MODEL_PROFILES = {
    "qwen": ("qwen3", "Qwen3-VL-8B-Instruct"),
    "intern": ("Intern-S2-Preview", "Intern-S2-Preview-35B-A3B"),
}


def select_model(key: str) -> None:
    if key not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile: {key}")
    os.environ["REVOKE_DELIVERY_MODEL"] = key


def model_key() -> str:
    key = os.environ.get("REVOKE_DELIVERY_MODEL", "qwen")
    if key not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile: {key}")
    return key


def model_path() -> Path:
    return DELIVERY_ROOT / "assets" / "VLMs" / MODEL_PROFILES[model_key()][0]


def model_name() -> str:
    return MODEL_PROFILES[model_key()][1]


def select_seed(seed: int) -> None:
    if not 0 <= seed < 2 ** 32:
        raise ValueError('seed must be between 0 and 4294967295')
    os.environ['REVOKE_DELIVERY_SEED'] = str(seed)


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if 'REVOKE_DELIVERY_SEED' in os.environ:
        config['integration']['training']['seed'] = int(os.environ['REVOKE_DELIVERY_SEED'])
    return config


def shared_core_arguments(work_dir: Path) -> list[str]:
    config = load_config()["integration"]["training"]
    return [
        "--dataset", "mllmu",
        "--model", str(model_path()),
        "--forget_ratio", "5",
        "--epochs", str(config["epochs"]),
        "--batch_size", str(config["batch_size"]),
        "--image_resize", str(config["image_resize"]),
        "--seed", str(config["seed"]),
        "--local_files_only", "True",
        "--mobv_encoder_model", str(CLIP_PATH),
        "--score_llm", str(SCORER_PATH),
        "--mobv_output_dir", str(work_dir / "mobv_multi_outputs"),
    ]
