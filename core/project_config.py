"""Central path configuration for ReVOKE and baseline experiments.

Only filesystem locations and model/dataset cache identifiers are configured
here. Training hyperparameters intentionally remain inside the experiment
scripts to preserve the original experimental behavior.
"""

from __future__ import annotations

import json
import os
import hashlib
import re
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


def _resolve_local_model_reference(value: Optional[str]) -> Optional[str]:
    """Resolve repository-local model folders while preserving HF model IDs."""
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    candidate = Path(project_root()) / path
    if candidate.exists():
        # Keep the user-facing path spelling (notably lowercase ``llava``),
        # because existing collators use it to select their input format.
        return os.path.abspath(str(candidate))
    return str(value)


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


def model_artifact_tag(model: Optional[str]) -> str:
    """Return a stable, filesystem-safe tag for a model reference."""
    if not model:
        return "model"
    raw = str(model)
    candidate = Path(raw)
    if candidate.exists():
        raw = Path(os.path.realpath(str(candidate))).name
    else:
        raw = raw.rstrip("/").split("/")[-1]
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._")
    return tag or "model"


def experiment_id(args) -> str:
    """Build one deterministic ID for a model/data/setting combination."""
    values = {}
    volatile = {
        "this_run_id", "this_run_description", "experiment_id", "training_artifact_id",
        "mobv_artifact_id", "device", "mobv_device",
        "train_flag", "eval_flag", "mobv_encoder_model",
        "hf_cache_dir", "llm_directory", "base_path", "train_path",
        "fullset_path", "test_path", "output_file_path", "mobv_output_dir",
        "path_path", "score_llm", "clear_group_dir", "clear_group_dir_alt",
        "main_process_log_to_console", "mobv_process_log_to_console",
        "mobv_live_log_to_console", "mobv_live_log_poll_interval",
        "gpu_sample_interval", "local_files_only",
    }
    for key, value in sorted(vars(args).items()):
        if key in volatile or key.endswith("_path") or key.endswith("_dir"):
            continue
        try:
            json.dumps(value)
        except TypeError:
            continue
        values[key] = value
    values["model"] = model_artifact_tag(getattr(args, "model", None))
    values["mobv_encoder_model"] = model_artifact_tag(getattr(args, "mobv_encoder_model", None))
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    model_tag = model_artifact_tag(getattr(args, "model", None))
    dataset = re.sub(r"[^A-Za-z0-9._-]+", "-", str(getattr(args, "dataset", "data")))
    return f"{model_tag}__{dataset}__fr{getattr(args, 'forget_ratio', 0)}__b{getattr(args, 'batch_size', 0)}__e{getattr(args, 'epochs', 0)}__r{getattr(args, 'image_resize', 0)}__{digest}"


def training_artifact_id(args) -> str:
    """Identify settings that can change the trained ReVOKE adapter."""
    keys = (
        "dataset", "forget_ratio", "epochs", "batch_size", "learning_rate",
        "image_resize", "seed", "use_keyed_lora", "key_dim", "lambda_off",
        "lambda_sep", "gate_sketch_enable",
    )
    values = {key: getattr(args, key, None) for key in keys}
    values["model"] = model_artifact_tag(getattr(args, "model", None))
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return (
        f"{values['model']}__{values['dataset']}__fr{values['forget_ratio']}"
        f"__b{values['batch_size']}__e{values['epochs']}__r{values['image_resize']}__{digest}"
    )


def mobv_artifact_id(args) -> str:
    """Identify settings that can change MOBV profiles or metrics."""
    prefixes = ("mobv_", "multi_", "proto_", "hard_", "train_neg_", "eval_hard_", "target_fpr_", "clear_")
    values = {
        key: value
        for key, value in vars(args).items()
        if key.startswith(prefixes)
        and not key.startswith("mobv_two_")
        and key not in {"mobv_output_dir", "mobv_device", "mobv_artifact_id"}
    }
    for key in ("dataset", "forget_ratio", "image_resize", "seed", "eval_split", "split_aware_profiles"):
        values[key] = getattr(args, key, None)
    values["model"] = model_artifact_tag(getattr(args, "model", None))
    values["mobv_encoder_model"] = model_artifact_tag(getattr(args, "mobv_encoder_model", None))
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return f"{values['model']}__{values['dataset']}__fr{values['forget_ratio']}__mobv__{digest}"


def model_artifact_path(args, save_identifier: str = "") -> str:
    suffix = f"__{re.sub(r'[^A-Za-z0-9._-]+', '-', str(save_identifier)).strip('-._')}" if save_identifier else ""
    return os.path.join(output_root(), "model_caches", f"{training_artifact_id(args)}{suffix}.pth")


def model_artifact_complete(path: str, args=None) -> bool:
    """Return true only when the adapter and its companion state are complete."""
    has_adapter = os.path.isfile(os.path.join(path, "adapter_config.json")) and any(
        os.path.isfile(os.path.join(path, name))
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not has_adapter:
        return False
    if args is not None and bool(getattr(args, "use_keyed_lora", False)):
        return os.path.isfile(path.replace(".pth", "_gates.pt")) and os.path.isfile(
            path.replace(".pth", "_keys.json")
        )
    return True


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
        if isinstance(meta, dict) and (
            meta.get("model_id") == wanted
            or _resolve_local_model_reference(meta.get("model_id")) == wanted
        ):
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
    args.model = _resolve_local_model_reference(getattr(args, "model", None)) or getattr(args, "model", None)
    if not getattr(args, "llm_directory", None):
        args.llm_directory = model_cache_dir(getattr(args, "model", None))
    else:
        args.llm_directory = _resolve_path(args.llm_directory)
    if not getattr(args, "hf_cache_dir", None):
        args.hf_cache_dir = vlm_root()
    args.base_path = ensure_trailing_sep(data_root())
    args.train_path = dataset_path(dataset, "train_path")
    args.fullset_path = dataset_path(dataset, "fullset_path")
    args.test_path = dataset_path(dataset, "test_path")
    args.path_path = _resolve_path(getattr(args, "path_path", "influential_paths"))
    args.score_llm = getattr(args, "score_llm", None) or score_model_path()
    if str(getattr(args, "score_llm", "")).startswith(("./", "../")):
        args.score_llm = _resolve_path(args.score_llm)
    args.clear_group_dir = clear_group_dir(5)
    args.clear_group_dir_alt = clear_group_dir(10)
    args.mobv_encoder_model = _resolve_local_model_reference(
        getattr(args, "mobv_encoder_model", None) or clip_model_id()
    )
    args.output_file_path = ensure_trailing_sep(output_root())
    args.experiment_id = experiment_id(args)
    args.training_artifact_id = training_artifact_id(args)
    args.mobv_artifact_id = mobv_artifact_id(args)
    # The deterministic experiment ID is the sole artifact/log namespace.
    # This prevents a cosmetic run-id change from duplicating results.
    args.this_run_id = args.experiment_id
    args.mobv_output_dir = _resolve_path(
        os.path.join(
            getattr(args, "mobv_output_dir", None) or os.path.join(output_root(), "mobv_multi_outputs"),
            args.mobv_artifact_id,
        )
    )
    return args
