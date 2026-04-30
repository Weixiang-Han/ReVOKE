"""Central path configuration for ReVOKE and baseline experiments.

Only filesystem locations and model/dataset cache identifiers are configured
here. Training hyperparameters intentionally remain inside the experiment
scripts to preserve the original experimental behavior.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent
_CONFIG_PATH = Path(os.environ.get("REVOKE_CONFIG", _PROJECT_ROOT / "config.json")).expanduser()


def _load_config() -> Dict[str, Any]:
    if _CONFIG_PATH.exists():
        with _CONFIG_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


_CONFIG = _load_config()


def _cfg(*keys: str, default: Any = None) -> Any:
    cur: Any = _CONFIG
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def project_root() -> str:
    value = os.environ.get("MIP_EDITOR_ROOT") or _cfg("paths", "project_root", default=".")
    path = Path(value)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return str(path.resolve())


def _resolve_path(value: Optional[str], base: Optional[str] = None) -> Optional[str]:
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    root = Path(base or project_root())
    return str((root / path).resolve())


def data_root() -> str:
    return _resolve_path(os.environ.get("DATA_ROOT") or _cfg("paths", "data_root", default="."))


def output_root() -> str:
    return _resolve_path(os.environ.get("OUTPUT_ROOT") or _cfg("paths", "output_root", default="outputs"))


def baseline_output_root() -> str:
    return _resolve_path(
        os.environ.get("BASELINE_OUTPUT_ROOT")
        or _cfg("paths", "baseline_output_root", default=_cfg("paths", "output_root", default="outputs"))
    )


def user_lora_root() -> str:
    default_value = os.path.join(str(_cfg("paths", "baseline_output_root", default=_cfg("paths", "output_root", default="outputs"))), "user_lora_bank")
    return _resolve_path(os.environ.get("USER_LORA_ROOT") or _cfg("paths", "user_lora_root", default=default_value))


def vlm_root() -> str:
    return _resolve_path(os.environ.get("VLM_ROOT") or _cfg("paths", "vlm_root", default="VLMs"))


def metadata_root() -> str:
    return _resolve_path(os.environ.get("METADATA_ROOT") or _cfg("paths", "metadata_root", default="."))


def score_model_path() -> str:
    return _resolve_path(os.environ.get("SCORE_MODEL") or _cfg("paths", "score_model", default="VLMs/llama3-instruct"))


def ensure_trailing_sep(path: str) -> str:
    return path if path.endswith(os.sep) else path + os.sep


def dataset_path(dataset: str, key: str) -> str:
    dataset = str(dataset).lower()
    section = "clear" if "clear" in dataset else "mllmu"
    value = _cfg("datasets", section, key)
    if value is None:
        raise KeyError(f"Missing dataset path config: datasets.{section}.{key}")
    return _resolve_path(str(value), base=data_root())


def dataset_root(dataset: str) -> str:
    dataset = str(dataset).lower()
    section = "clear" if "clear" in dataset else "mllmu"
    value = _cfg("datasets", section, "root", default="CLEAR" if section == "clear" else "MLLMU-Bench")
    return _resolve_path(str(value), base=data_root())


def clear_group_dir(forget_ratio: int = 5) -> str:
    key = "clear_group_dir" if int(forget_ratio) == 5 else "clear_group_dir_alt"
    value = _cfg("metadata", key, default="idx_clear" if key == "clear_group_dir" else "idx_clear_10")
    return _resolve_path(str(value), base=metadata_root())


def model_id(alias: str = "default_model") -> str:
    if alias == "default_model":
        return str(_cfg("models", "default_model", default="Qwen/Qwen3-VL-8B-Instruct"))
    return str(_cfg("models", alias, "model_id", default=alias))


def model_cache_dir(alias_or_model_id: Optional[str] = None) -> str:
    if alias_or_model_id is None:
        value = _cfg("models", "default_cache_dir", default="VLMs/qwen3")
        return _resolve_path(str(value))
    wanted = str(alias_or_model_id)
    for _, meta in (_cfg("models", default={}) or {}).items():
        if isinstance(meta, dict) and meta.get("model_id") == wanted:
            return _resolve_path(str(meta.get("cache_dir", "VLMs")))
    return vlm_root()


def clip_model_id() -> str:
    return model_id("clip_vit_base_patch32")


def clip_cache_dir() -> str:
    return model_cache_dir(clip_model_id())


def apply_path_config(args):
    """Populate path-related argparse fields from config unless explicitly set.

    This helper intentionally avoids changing hyperparameters. It only fills or
    normalizes paths used for loading data/models and writing outputs.
    """
    dataset = getattr(args, "dataset", "mllmu")
    if not getattr(args, "llm_directory", None):
        args.llm_directory = model_cache_dir(getattr(args, "model", None))
    if not getattr(args, "hf_cache_dir", None):
        args.hf_cache_dir = vlm_root()
    args.base_path = ensure_trailing_sep(data_root())
    args.train_path = dataset_path(dataset, "train_path")
    args.fullset_path = dataset_path(dataset, "fullset_path")
    args.test_path = dataset_path(dataset, "test_path")
    args.output_file_path = ensure_trailing_sep(output_root())
    args.score_llm = getattr(args, "score_llm", None) or score_model_path()
    if str(getattr(args, "score_llm", "")).startswith(("./", "../")):
        args.score_llm = _resolve_path(args.score_llm)
    args.clear_group_dir = clear_group_dir(5)
    args.clear_group_dir_alt = clear_group_dir(10)
    args.mobv_encoder_model = getattr(args, "mobv_encoder_model", None) or clip_model_id()
    return args
