"""
MIP runtime v3: current-model compatible and no dependency on train_eval.adaptive_rmu_finetune.

Why this version
----------------
Current project `train_eval.adaptive_rmu_finetune` crashes on Qwen3-VL because it
uses module-path assumptions such as `.layers` that do not hold for
`Qwen3VLModel`. This file replaces that stage with a local generic fine-tuning
routine while keeping the current MIP flow runnable.

Exports:
- our
- MIP
"""

from __future__ import annotations

# Baselines subfolder import/path configuration.
import os
import sys

_BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BASELINE_DIR, ".."))
for _path in (_PROJECT_ROOT, _BASELINE_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import gc
from copy import deepcopy
from typing import Any, Dict, Tuple, Optional, Iterable, Set

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import get_scheduler


def _cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


def _safe_zero_grad(model: nn.Module):
    try:
        model.zero_grad(set_to_none=True)
    except TypeError:
        model.zero_grad()


def _resolve_device(args) -> str:
    device = getattr(args, "device", "cuda")
    if isinstance(device, int):
        return f"cuda:{device}"
    s = str(device)
    if s.isdigit():
        return f"cuda:{s}"
    return s


def _get_model_name(model: nn.Module) -> str:
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "base_model"):
        config = getattr(model.base_model, "config", None)
    if config is None and hasattr(model, "model"):
        config = getattr(model.model, "config", None)
    if config is None and hasattr(model, "text_config"):
        config = model.text_config
    return str(getattr(config, "_name_or_path", "") if config is not None else "")


def infer_model_family(model: nn.Module, args=None) -> str:
    model_name = str(getattr(args, "model", "") or "") if args is not None else ""
    if not model_name:
        model_name = _get_model_name(model)
    lower = model_name.lower()
    cls_name = model.__class__.__name__.lower()

    if "qwen3" in lower or "qwen3" in cls_name:
        return "qwen3"
    if "qwen" in lower or "qwen" in cls_name:
        return "qwen"
    if "llava" in lower or "llava" in cls_name:
        return "llava"
    if "gemma" in lower or "gemma" in cls_name:
        return "gemma"
    raise ValueError(f"Unsupported model family for MIP: model={model_name}, cls={model.__class__.__name__}")


def batch_to_inputs(
    batch: Any,
    model: nn.Module,
    device: str,
    modality: str = "multi",
    args=None,
) -> Dict[str, Any]:
    family = infer_model_family(model, args=args)

    if isinstance(batch, tuple) and len(batch) == 2 and hasattr(batch[0], "items"):
        maybe_inputs, _ = batch
        out = {}
        for k, v in maybe_inputs.items():
            out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        if modality == "text":
            out.pop("pixel_values", None)
            out.pop("image_grid_thw", None)
            out.pop("image_sizes", None)
        return out

    if not isinstance(batch, (list, tuple)):
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    if family in {"qwen", "qwen3"}:
        if modality == "text":
            if len(batch) == 4:
                input_ids, attention_mask, labels, _ = batch
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "labels": labels.to(device),
                }
            elif len(batch) >= 6:
                input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch[:6]
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "labels": labels.to(device),
                }
            else:
                raise ValueError(f"Unexpected Qwen text batch length: {len(batch)}")

        if len(batch) < 6:
            raise ValueError(f"Unexpected Qwen multi batch length: {len(batch)}")
        input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch[:6]
        out = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "labels": labels.to(device),
        }
        if pixel_values is not None:
            out["pixel_values"] = pixel_values.to(device)
        if grid_thw is not None:
            out["image_grid_thw"] = grid_thw.to(device)
        return out

    if family in {"llava", "gemma"}:
        if modality == "text":
            if len(batch) == 4:
                input_ids, attention_mask, labels, _ = batch
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "labels": labels.to(device),
                }
            elif len(batch) == 5:
                input_ids, attention_mask, pixel_values, labels, _ = batch
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "labels": labels.to(device),
                }
            elif len(batch) == 6:
                input_ids, attention_mask, pixel_values, image_sizes, labels, _ = batch
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "labels": labels.to(device),
                }
            else:
                raise ValueError(f"Unexpected {family} text batch length: {len(batch)}")

        if len(batch) == 6:
            input_ids, attention_mask, pixel_values, image_sizes, labels, _ = batch
        elif len(batch) == 5:
            input_ids, attention_mask, pixel_values, labels, _ = batch
            image_sizes = None
        else:
            raise ValueError(f"Unexpected {family} multi batch length: {len(batch)}")

        out = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "labels": labels.to(device),
        }
        if pixel_values is not None:
            out["pixel_values"] = pixel_values.to(device)
        if image_sizes is not None:
            out["image_sizes"] = image_sizes.to(device) if isinstance(image_sizes, torch.Tensor) else image_sizes
        return out

    raise ValueError(f"Unsupported family: {family}")


def _resolve_lengths(model: nn.Module, args) -> Tuple[int, int]:
    lower = str(args.model).lower()

    if "qwen" in lower:
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            t_length = len(model.model.language_model.layers)
        elif hasattr(model, "language_model"):
            t_length = len(model.language_model.layers)
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            t_length = len(model.model.layers)
        else:
            raise AttributeError("Cannot resolve Qwen language layers")

        if hasattr(model, "model") and hasattr(model.model, "visual"):
            v_length = len(model.model.visual.blocks)
        elif hasattr(model, "visual"):
            v_length = len(model.visual.blocks)
        else:
            raise AttributeError("Cannot resolve Qwen visual blocks")
        return t_length, v_length

    if "llava" in lower:
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            t_length = len(model.language_model.model.layers)
        elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            t_length = len(model.language_model.layers)
        else:
            raise AttributeError("Cannot resolve LLaVA language layers")

        if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "vision_model"):
            v_length = len(model.vision_tower.vision_model.encoder.layers)
        else:
            raise AttributeError("Cannot resolve LLaVA vision layers")
        return t_length, v_length

    if "gemma" in lower:
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            t_length = len(model.language_model.model.layers)
        elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            t_length = len(model.language_model.layers)
        else:
            raise AttributeError("Cannot resolve Gemma language layers")

        if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "vision_model"):
            v_length = len(model.vision_tower.vision_model.encoder.layers)
        else:
            raise AttributeError("Cannot resolve Gemma vision layers")
        return t_length, v_length

    raise ValueError(f"Unsupported model for MIP length resolution: {args.model}")


def _get_text_layers(model: nn.Module, args) -> Iterable[nn.Module]:
    lower = str(args.model).lower()
    if "qwen" in lower:
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            return model.model.language_model.layers
        if hasattr(model, "language_model"):
            return model.language_model.layers
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
    elif "llava" in lower:
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            return model.language_model.model.layers
        if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            return model.language_model.layers
    elif "gemma" in lower:
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            return model.language_model.model.layers
        if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            return model.language_model.layers
    raise AttributeError(f"Cannot resolve text layers for model: {args.model}")


def _get_visual_blocks(model: nn.Module, args) -> Iterable[nn.Module]:
    lower = str(args.model).lower()
    if "qwen" in lower:
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            return model.model.visual.blocks
        if hasattr(model, "visual"):
            return model.visual.blocks
    elif "llava" in lower:
        if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "vision_model"):
            return model.vision_tower.vision_model.encoder.layers
    elif "gemma" in lower:
        if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "vision_model"):
            return model.vision_tower.vision_model.encoder.layers
    raise AttributeError(f"Cannot resolve visual blocks for model: {args.model}")


def _get_unique_idxs(layer_indices: torch.Tensor, layer_scores: torch.Tensor, max_layer_count: int):
    flat_idx = layer_indices.reshape(-1)
    flat_scores = layer_scores.reshape(-1)
    accum = {}
    for idx, score in zip(flat_idx.tolist(), flat_scores.tolist()):
        idx = int(idx)
        if 0 <= idx < max_layer_count:
            accum[idx] = accum.get(idx, 0.0) + float(score)
    ranked = sorted(accum.items(), key=lambda x: x[1], reverse=True)
    unique_idxs = [i for i, _ in ranked]
    unique_scores = [s for _, s in ranked]
    return unique_idxs, unique_scores


def _score_blocks_via_grad_norm(
    model: nn.Module,
    loader,
    args,
    modality: str,
    family: str,
    max_steps: Optional[int] = None,
):
    device = _resolve_device(args)
    model.train()

    t_length, v_length = _resolve_lengths(model, args)
    text_scores = torch.zeros(t_length, dtype=torch.float32)
    visual_scores = torch.zeros(v_length, dtype=torch.float32)

    t_layers = list(_get_text_layers(model, args))
    v_blocks = list(_get_visual_blocks(model, args))

    step = 0
    for batch in tqdm(loader, desc=f"[MIP score][{modality}]"):
        if max_steps is not None and step >= max_steps:
            break
        _safe_zero_grad(model)
        inputs = batch_to_inputs(batch, model, device, modality=modality, args=args)
        outputs = model(**inputs)
        loss = outputs.loss
        loss.backward()

        for i, layer in enumerate(t_layers):
            s = 0.0
            for p in layer.parameters():
                if p.grad is not None:
                    s += float(p.grad.detach().float().pow(2).sum().cpu())
            text_scores[i] += s

        for i, block in enumerate(v_blocks):
            s = 0.0
            for p in block.parameters():
                if p.grad is not None:
                    s += float(p.grad.detach().float().pow(2).sum().cpu())
            visual_scores[i] += s

        step += 1

    denom = max(step, 1)
    text_scores /= denom
    visual_scores /= denom
    return visual_scores, text_scores


def _compute_current_model_scores(model, forget_loader, forget_text_loader, args):
    family = infer_model_family(model, args=args)
    max_steps_multi = getattr(args, "num_fisher_integrate_step", None)
    max_steps_text = getattr(args, "ig_total_step", None)

    multi_visual_scores, multi_text_scores = _score_blocks_via_grad_norm(
        model=model,
        loader=forget_loader,
        args=args,
        modality="multi",
        family=family,
        max_steps=max_steps_multi,
    )
    _cleanup_cuda()

    if forget_text_loader is not None:
        _, text_only_scores = _score_blocks_via_grad_norm(
            model=model,
            loader=forget_text_loader,
            args=args,
            modality="text",
            family=family,
            max_steps=max_steps_text,
        )
    else:
        text_only_scores = multi_text_scores.clone()

    _cleanup_cuda()
    return multi_visual_scores, text_only_scores


def _try_structural_zero_prune(model, multi_idxs_forget_visual, text_idxs_forget_model):
    from utils import model_layer_prune_to_zero, visual_block_prune_to_zero

    try:
        visual_block_prune_to_zero(model, multi_idxs_forget_visual)
        print("[MIP/OUR] visual_block_prune_to_zero applied.")
    except Exception as e:
        print(f"[MIP/OUR] Skip visual zero-prune due to incompatibility: {e}")

    try:
        model_layer_prune_to_zero(model, text_idxs_forget_model)
        print("[MIP/OUR] model_layer_prune_to_zero applied.")
    except Exception as e:
        print(f"[MIP/OUR] Skip text zero-prune due to incompatibility: {e}")


def _generic_freeze_parameters(model, visual_indices_to_update, text_indices_to_update, args):
    visual_keep: Set[int] = set(int(x) for x in visual_indices_to_update)
    text_keep: Set[int] = set(int(x) for x in text_indices_to_update)

    for p in model.parameters():
        p.requires_grad = False

    text_layers = list(_get_text_layers(model, args))
    visual_blocks = list(_get_visual_blocks(model, args))

    for i, layer in enumerate(text_layers):
        req = i in text_keep
        for p in layer.parameters():
            p.requires_grad = req

    for i, block in enumerate(visual_blocks):
        req = i in visual_keep
        for p in block.parameters():
            p.requires_grad = req

    if not any(p.requires_grad for p in model.parameters()):
        if len(text_layers) > 0:
            fallback_idx = max(text_keep) if len(text_keep) > 0 else len(text_layers) - 1
            fallback_idx = max(0, min(fallback_idx, len(text_layers) - 1))
            for p in text_layers[fallback_idx].parameters():
                p.requires_grad = True
            print(f"[MIP/OUR] Fallback unfreezing text layer {fallback_idx} to ensure trainability.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[MIP/OUR] generic freeze applied. trainable={trainable} / total={total}")
    return model


def _local_adaptive_mip_finetune(model, model_frozen, retain_loader, sampled_forget_loader, args):
    """
    Generic replacement for train_eval.adaptive_rmu_finetune.

    Keeps the essence of the stage:
    - preserve retain behavior
    - push away from forget-sampled behavior using the frozen reference
    without relying on fragile module-name eval strings.
    """
    device = _resolve_device(args)
    model.to(device)
    model_frozen.to(device)
    model.train()
    model_frozen.eval()

    # configurable but safe defaults
    epochs = int(getattr(args, "finetune_epochs", 1))
    lr = 5e-5
    forget_weight = float(getattr(args, "rmu_alpha", 5.0))
    retain_weight = float(getattr(args, "rmu_beta", 0.2))
    kl_weight = float(getattr(args, "rmu_steering_coeff", 1))
    print(f"[MIP/OUR] local adaptive finetune config: epochs={epochs}, lr={lr}, forget_weight={forget_weight}, retain_weight={retain_weight}, kl_weight={kl_weight}")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters remain for local MIP finetune.")

    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    total_steps = max(1, epochs * min(len(retain_loader), len(sampled_forget_loader)))
    scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )

    for epoch in range(epochs):
        retain_iter = iter(retain_loader)
        forget_iter = iter(sampled_forget_loader)
        steps = min(len(retain_loader), len(sampled_forget_loader))

        epoch_total = 0.0
        epoch_retain = 0.0
        epoch_forget = 0.0
        epoch_kl = 0.0

        for _ in tqdm(range(steps), desc=f"[MIP local finetune] {epoch+1}/{epochs}"):
            retain_batch = next(retain_iter)
            forget_batch = next(forget_iter)

            retain_inputs = batch_to_inputs(retain_batch, model, device, modality="multi", args=args)
            forget_inputs = batch_to_inputs(forget_batch, model, device, modality="multi", args=args)

            _safe_zero_grad(model)

            retain_outputs = model(**retain_inputs)
            retain_loss = retain_outputs.loss

            forget_outputs = model(**forget_inputs)
            forget_loss = forget_outputs.loss

            with torch.no_grad():
                frozen_forget_outputs = model_frozen(**forget_inputs)

            kl_loss = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(forget_outputs.logits.float(), dim=-1),
                torch.nn.functional.softmax(frozen_forget_outputs.logits.float(), dim=-1),
                reduction="batchmean",
            )

            # preserve retain + move away from forget
            total_loss = retain_weight * retain_loss - forget_weight * forget_loss + kl_weight * kl_loss
            total_loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_total += float(total_loss.item())
            epoch_retain += float(retain_loss.item())
            epoch_forget += float(forget_loss.item())
            epoch_kl += float(kl_loss.item())

        denom = max(steps, 1)
        print(
            f"[MIP local finetune] epoch={epoch+1} "
            f"total={epoch_total/denom:.6f} "
            f"retain={epoch_retain/denom:.6f} "
            f"forget={epoch_forget/denom:.6f} "
            f"kl={epoch_kl/denom:.6f}"
        )

    return model


def our(
    model,
    forget_loader,
    forget_text_loader,
    forget_indices,
    retain_loader,
    retain_text_loader,
    retain_indices,
    sampled_forget_loader,
    args,
):
    device = _resolve_device(args)
    t_length, v_length = _resolve_lengths(model, args)

    print("[MIP/OUR] Computing compatible layer scores directly from current model...")
    multi_scores, text_scores = _compute_current_model_scores(
        model=model,
        forget_loader=forget_loader,
        forget_text_loader=forget_text_loader,
        args=args,
    )

    k_visual = min(int(getattr(args, "topk", 5)), max(v_length, 1))
    k_text = min(int(getattr(args, "topk", 5)), max(t_length, 1))

    multi_forget_values, multi_forget_indices = torch.topk(multi_scores, k=min(k_visual, v_length), dim=-1)
    text_forget_values, text_forget_indices = torch.topk(text_scores, k=min(k_text, t_length), dim=-1)

    multi_idxs_forget_visual, _ = _get_unique_idxs(
        multi_forget_indices.view(1, -1),
        multi_forget_values.view(1, -1),
        v_length,
    )
    text_idxs_forget_model, _ = _get_unique_idxs(
        text_forget_indices.view(1, -1),
        text_forget_values.view(1, -1),
        t_length,
    )

    print(f"[MIP/OUR] selected visual blocks: {multi_idxs_forget_visual}")
    print(f"[MIP/OUR] selected language layers: {text_idxs_forget_model}")

    model_frozen = deepcopy(model).eval().to(device)
    for p in model_frozen.parameters():
        p.requires_grad = False

    _try_structural_zero_prune(model, multi_idxs_forget_visual, text_idxs_forget_model)
    model = _generic_freeze_parameters(model, multi_idxs_forget_visual, text_idxs_forget_model, args)

    # Replace broken project-specific adaptive_rmu_finetune with local generic version
    model = _local_adaptive_mip_finetune(model, model_frozen, retain_loader, sampled_forget_loader, args)
    return model


def MIP(
    model,
    forgetloader,
    forget_text_loader,
    forget_indices,
    retainloader,
    retain_text_loader,
    retain_indices,
    forgetset_train,
    collate,
    args,
):
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()

    model.requires_grad_(True)

    sampler = WeightedRandomSampler(
        weights=[1.0] * len(forget_indices),
        num_samples=max(len(retain_indices), 1),
        replacement=True,
    )
    sampled_forget_loader = DataLoader(
        forgetset_train,
        sampler=sampler,
        # batch_size=args.batch_size,
        batch_size=1,#llava
        
        collate_fn=collate,
    )

    return our(
        model=model,
        forget_loader=forgetloader,
        forget_text_loader=forget_text_loader,
        forget_indices=forget_indices,
        retain_loader=retainloader,
        retain_text_loader=retain_text_loader,
        retain_indices=retain_indices,
        sampled_forget_loader=sampled_forget_loader,
        args=args,
    )


__all__ = ["our", "MIP"]
