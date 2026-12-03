# -*- coding: utf-8 -*-
"""Model loading utilities for ReVOKE.

This module removes environment-specific absolute paths and relies on standard
HuggingFace model identifiers or user-provided local paths. It preserves the
public functions used by the ReVOKE training and evaluation pipeline:
``resolve_peft_path``, ``load_base_model``, ``load_model`` and
``load_peft_model``.
"""

import json
import os
from typing import Optional

import torch
from model_compat import is_intern, load_intern, place_model
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    LlavaForConditionalGeneration,
    LlavaNextForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)
from project_config import model_artifact_path, model_artifact_complete


try:
    from transformers import Gemma3ForConditionalGeneration
except Exception:  # pragma: no cover - optional transformers version
    Gemma3ForConditionalGeneration = None


DEFAULT_LORA_TARGETS_WITH_VISION = [
    "qkv", "proj", "fc2", "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "gate_proj", "down_proj",
]

DEFAULT_LORA_TARGETS_TEXT_ONLY = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "gate_proj", "down_proj",
]


HF_MODEL_ALIASES = {
    "Qwen3-VL-8B-Instruct": "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen3-VL-4B-Instruct": "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen2.5-VL-7B-Instruct": "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen2.5-VL-3B-Instruct": "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen2-VL-2B-Instruct": "Qwen/Qwen2-VL-2B-Instruct",
    "llava-v1.6-vicuna-7b-hf": "llava-hf/llava-v1.6-vicuna-7b-hf",
    "llava-1.5-7b-hf": "llava-hf/llava-1.5-7b-hf",
}


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "t"}
    return bool(value)


def resolve_hf_model_id(args) -> str:
    """Resolve a HuggingFace model identifier or a user-provided local path."""
    model_id = getattr(args, "model_id", None) or getattr(args, "model", None)
    if model_id is None:
        raise ValueError("Either args.model or args.model_id must be provided.")
    model_id = str(model_id).rstrip("/")
    return HF_MODEL_ALIASES.get(model_id, model_id)


def resolve_cache_dir(args) -> Optional[str]:
    """Return the HuggingFace cache directory, if explicitly provided."""
    return (
        getattr(args, "hf_cache_dir", None)
        or getattr(args, "llm_directory", None)
        or os.environ.get("HF_HOME")
        or None
    )


def resolve_peft_path(args, identifier: str = "") -> str:
    """Resolve the PEFT adapter directory used by ReVOKE.

    Priority:
    1. Explicit ``model_cache_path`` or ``trained_model_path``.
    2. Deployment manifest in the current run directory.
    3. Deterministic cache path under ``output_file_path``.
    """
    explicit_path = getattr(args, "model_cache_path", None) or getattr(args, "trained_model_path", None)
    if explicit_path:
        return str(explicit_path).rstrip("/")

    deterministic_path = model_artifact_path(args, identifier)
    if model_artifact_complete(deterministic_path, args):
        return deterministic_path.rstrip("/")

    run_id = getattr(args, "this_run_id", None)
    output_dir = getattr(args, "output_file_path", "./outputs/")
    if run_id:
        manifest_path = os.path.join(output_dir, f"logs/{run_id}/deployment_manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            for key in ("model_save_path", "model_cache_path", "model_cache_prefix"):
                path = manifest.get(key)
                if path:
                    return str(path).rstrip("/")

    suffix = f"_{identifier}" if identifier else ""
    model_id = resolve_hf_model_id(args)
    safe_model_tag = model_id.replace("/", "__")
    dataset_tag = str(getattr(args, "dataset", "data"))[:5]
    batch_size = getattr(args, "batch_size", 4)
    epochs = getattr(args, "epochs", 2)
    image_resize = getattr(args, "image_resize", 224)

    filename = f"{model_id}{suffix}_{dataset_tag}_batch{batch_size}_epochs{epochs}_img_resize{image_resize}.pth"
    legacy_path = os.path.join(output_dir, "model_caches", filename)

    safe_filename = f"{safe_model_tag}{suffix}_{dataset_tag}_batch{batch_size}_epochs{epochs}_img_resize{image_resize}.pth"
    safe_path = os.path.join(output_dir, "model_caches", safe_filename)

    # Prefer the original artifact layout used by the training script.
    if os.path.exists(os.path.join(legacy_path, "adapter_config.json")):
        return legacy_path.rstrip("/")

    # Fallback for artifacts produced by the sanitized path rule.
    if os.path.exists(os.path.join(safe_path, "adapter_config.json")):
        return safe_path.rstrip("/")

    # New experiments always use the deterministic, filesystem-safe layout.
    return deterministic_path.rstrip("/")


def _model_kwargs(args) -> dict:
    kwargs = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "device_map": getattr(args, "device", "auto"),
    }
    cache_dir = resolve_cache_dir(args)
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if _as_bool(getattr(args, "local_files_only", False), default=False):
        kwargs["local_files_only"] = True
    return kwargs


def load_base_model(args):
    """Load the frozen VLM backbone used by ReVOKE."""
    model_id = resolve_hf_model_id(args)
    model_id_lower = model_id.lower()
    kwargs = _model_kwargs(args)

    if is_intern(model_id):
        return load_intern(model_id, args)
    if "qwen3" in model_id_lower and ("vl" in model_id_lower or os.path.basename(model_id) == 'qwen3'):
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    
    elif "llava-v1.6" in model_id_lower or "llava-next" in model_id_lower:
        model = LlavaNextForConditionalGeneration.from_pretrained(model_id, **kwargs)
    elif "llava" in model_id_lower:
        model = LlavaForConditionalGeneration.from_pretrained(model_id, **kwargs)
    elif "gemma" in model_id_lower:
        if Gemma3ForConditionalGeneration is None:
            raise ImportError("Gemma3ForConditionalGeneration is not available in this transformers version.")
        model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **kwargs)
    else:
        raise ValueError(
            f"Unsupported VLM identifier '{model_id}'. Provide a supported HuggingFace VLM ID "
            "or extend load_base_model with the corresponding model class."
        )
    return model


def _num_transformer_layers(model) -> int:
    if hasattr(model.config, "num_hidden_layers"):
        return int(model.config.num_hidden_layers)
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None and hasattr(text_config, "num_hidden_layers"):
        return int(text_config.num_hidden_layers)
    raise ValueError("Unable to infer the number of language-model layers for LoRA placement.")


def build_lora_config(model, visual_trainable: bool = True) -> LoraConfig:
    """Build the LoRA configuration used by the UCRA adapter."""
    if getattr(model.config, 'model_type', '') == 'intern_s2_preview':
        targets = [name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and 'language_model' in name
                   and name.rsplit('.', 1)[-1] in DEFAULT_LORA_TARGETS_TEXT_ONLY]
        if not targets:
            raise ValueError('No compatible Intern language LoRA targets')
        return LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8,
                          lora_alpha=16, lora_dropout=0.1, target_modules=targets)
    if visual_trainable:
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=DEFAULT_LORA_TARGETS_WITH_VISION,
        )

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=DEFAULT_LORA_TARGETS_TEXT_ONLY,
        layers_pattern="layers",
        layers_to_transform=list(range(_num_transformer_layers(model))),
    )


def load_model(args, visual_trainable: bool = True):
    """Load a base VLM and attach the trainable UCRA LoRA adapter."""
    model = load_base_model(args)
    model = get_peft_model(model, build_lora_config(model, visual_trainable=visual_trainable))
    model.print_trainable_parameters()
    place_model(model, getattr(args, "device", "cuda"))
    if getattr(model, '_revoke_sharded', False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.config.use_cache = False
    return model


def load_peft_model(args, trainable: bool = False, identifier: str = ""):
    """Load a base VLM and restore a trained ReVOKE/UCRA PEFT adapter."""
    model = load_base_model(args)
    peft_path = resolve_peft_path(args, identifier=identifier)
    print(f"[ReVOKE] Loading PEFT adapter from: {peft_path}")
    model = PeftModel.from_pretrained(model, peft_path, is_trainable=trainable)
    place_model(model, getattr(args, "device", "cuda"))
    return model
