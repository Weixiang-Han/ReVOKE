"""
Unified unlearning methods for LLaVA and Qwen/Qwen3-VL.

Exposes:
  - MIP
  - MANUPruner
  - MMUNLEARNER
  - SIU
  - MLLMEraser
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

from project_config import project_root, data_root, vlm_root, output_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_DATA_ROOT = data_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_SCORE_MODEL = score_model_path()


from copy import deepcopy
from collections import defaultdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import get_scheduler


def _get_model_name(model: nn.Module) -> str:
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "base_model"):
        config = getattr(model.base_model, "config", None)
    if config is None and hasattr(model, "model"):
        config = getattr(model.model, "config", None)
    if config is None and hasattr(model, "text_config"):
        config = model.text_config
    name = getattr(config, "_name_or_path", "") if config is not None else ""
    return str(name)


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
    raise ValueError(f"Unsupported model family for unlearning: model_name={model_name}, cls={model.__class__.__name__}")


def batch_to_inputs(batch: Any, model: nn.Module, device: str, modality: str = "multi", args=None) -> Dict[str, Any]:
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
        # if modality == "text":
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
        
    raise ValueError(f"Unsupported model family: {family}")


def _get_train_optimizer(model: nn.Module, lr: float = 1e-5):
    return torch.optim.Adam(model.parameters(), lr=lr)


def _linear_scheduler(optimizer, total_steps: int):
    return get_scheduler(name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)


def _maybe_print_trainable(model: nn.Module):
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()


class MANUPruner:
    def __init__(self, model, device="cuda"):
        self.device = device

    def compute_importance(self, model, data_loader, tau=0.1, epsilon=1e-6):
        hooks = []
        temp_activations = defaultdict(list)

        def _capture_activations(layer_name, inputs):
            x = inputs[0] if isinstance(inputs, tuple) else inputs
            temp_activations[layer_name].append(x[:, -1, :].clone())

        for name, module in model.named_modules():
            if "layers" in name and "mlp" in name and "down_proj" in name:
                hooks.append(module.register_forward_hook(lambda m, inp, out, name=name: _capture_activations(name, inp)))

        text_acts = None
        multi_acts = None
        for modality in ["text", "multi"]:
            temp_activations.clear()
            with torch.no_grad():
                for batch in tqdm(data_loader, desc=f"[MANU] Processing {modality} data"):
                    inputs = batch_to_inputs(batch, model, self.device, modality=modality, args=None)
                    _ = model(**inputs)
            cated_activations = {layer_name: torch.cat(acts, dim=0).cpu() for layer_name, acts in temp_activations.items()}
            if modality == "text":
                text_acts = cated_activations
            else:
                multi_acts = cated_activations

        importance_scores = {}
        for layer in text_acts.keys():
            z_texts = text_acts[layer].cuda()
            z_multis = multi_acts[layer].cuda()
            zbar_text = z_texts.mean(dim=0)
            zbar_multi = z_multis.mean(dim=0)
            i_abs = (zbar_multi - zbar_text).abs() / (zbar_multi + zbar_text + epsilon)
            n_multi = (z_multis > tau).sum(dim=0)
            n_text = (z_texts > tau).sum(dim=0)
            i_freq = (n_multi - n_text).abs() / (n_multi + n_text + epsilon)
            var_multi = z_multis.var(dim=0)
            var_text = z_texts.var(dim=0)
            i_var = (var_multi + var_text).sqrt()
            z2_multi = z_multis.pow(2).sum(dim=0)
            z2_text = z_texts.pow(2).sum(dim=0)
            dz2 = z2_multi - z2_text
            sz2 = z2_multi + z2_text
            i_rms = (dz2.abs() / (sz2 + epsilon)).sqrt()
            importance_scores[layer] = (i_abs + i_freq + i_var + i_rms).clone().cpu()

        for hook in hooks:
            hook.remove()
        return importance_scores

    def prune(self, model, forget_scores, retain_scores, alpha=0.3, decay=0.1):
        def pre_hook_fn(module, inputs, prune_indices):
            x = inputs[0] if isinstance(inputs, tuple) else inputs
            x[:, :, prune_indices] = x[:, :, prune_indices] * (1 - decay)
            return (x,)

        hooks = []
        all_scores = []
        layer_indices = {}
        for layer in forget_scores:
            f_score = forget_scores[layer]
            r_score = retain_scores[layer]
            scores = (f_score / (r_score + 1e-6))
            all_scores.append(scores)
            layer_indices[layer] = len(scores)

        all_scores = torch.cat(all_scores)
        k = int(len(all_scores) * alpha)
        _, prune_indices = torch.topk(all_scores, k=k)

        start = 0
        for layer, size in layer_indices.items():
            end = start + size
            layer_prune_indices = prune_indices[(prune_indices >= start) & (prune_indices < end)] - start
            module = model.get_submodule(layer)
            handle = module.register_forward_pre_hook(lambda m, inp, layer_prune_indices=layer_prune_indices: pre_hook_fn(m, inp, layer_prune_indices))
            hooks.append(handle)
            start = end

        def cancel_hooks():
            for hook in hooks:
                hook.remove()

        return model, cancel_hooks


def our(model, forget_loader, forget_text_loader, forget_indices, retain_loader, retain_text_loader, retain_indices, sampled_forget_loader, args):
    from train_eval import adaptive_rmu_finetune
    from utils import get_unique_idxs, freeze_parameters, model_layer_prune_to_zero, visual_block_prune_to_zero
    from ig import ig_main
    from fisher import fisher_main

    if "qwen3-" in args.model.lower():
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            t_length = len(model.model.language_model.layers)
        elif hasattr(model, "language_model"):
            t_length = len(model.language_model.layers)
        else:
            t_length = len(model.model.layers)
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            v_length = len(model.model.visual.blocks)
        elif hasattr(model, "visual"):
            v_length = len(model.visual.blocks)
        else:
            raise AttributeError("Cannot resolve Qwen3 visual blocks")
    elif "llava" in args.model.lower():
        t_length = len(model.language_model.model.layers)
        v_length = len(model.vision_tower.vision_model.encoder.layers)
    else:
        raise ValueError(f"'our' currently supports only llava and qwen3, got {args.model}")

    if getattr(args, "use_neuron_cache_flag", False) is False:
        fisher_main(model, forget_loader, retain_loader, forget_indices, retain_indices, args)
        ig_main(model, forget_text_loader, forget_indices, retain_text_loader, retain_indices, args)

    if "mllmu" in args.dataset:
        if "qwen" in args.model.lower():
            multi_fisher_full = torch.load(args.path_path + f"multi_fisher_all_{args.dataset}_{args.model}.pt", weights_only=True)
            multi_fisher_list_forget = multi_fisher_full[forget_indices]
            text_ja_full = torch.load(args.path_path + f"text_ja_all_{args.dataset}_{args.model}.pt", weights_only=True)
            text_ja_list_forget = text_ja_full[forget_indices]
        elif "llava" in args.model.lower():
            multi_fisher_list_forget = torch.load(args.path_path + f"multi_fisher_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
            text_ja_list_forget = torch.load(args.path_path + f"text_ja_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        else:
            raise ValueError(f"Unsupported model for cached neuron scores: {args.model}")
    elif "clear" in args.dataset:
        multi_fisher_list_forget = torch.load(args.path_path + f"multi_fisher_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        text_ja_list_forget = torch.load(args.path_path + f"text_ja_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    multi_forget_values, multi_forget_indices = torch.topk(multi_fisher_list_forget, args.topk, dim=-1)
    text_forget_values, text_forget_indices = torch.topk(text_ja_list_forget, args.topk, dim=-1)
    multi_idxs_forget_visual, _ = get_unique_idxs(multi_forget_indices, multi_forget_values, v_length)
    text_idxs_forget_model, _ = get_unique_idxs(text_forget_indices, text_forget_values, t_length)

    model_frozen = deepcopy(model).eval().to(args.device)
    for p in model_frozen.parameters():
        p.requires_grad = False

    _, _ = visual_block_prune_to_zero(model, multi_idxs_forget_visual, args.weight_prune)
    _, _ = model_layer_prune_to_zero(model, text_idxs_forget_model, args.weight_prune)
    model = freeze_parameters(model, multi_idxs_forget_visual, text_idxs_forget_model)
    model = adaptive_rmu_finetune(model, model_frozen, retain_loader, sampled_forget_loader, args)
    return model


def MIP(model, forgetloader, forget_text_loader, forget_indices, retainloader, retain_text_loader, retain_indices, forgetset_train, collate, args):
    model = model.merge_and_unload()
    model.requires_grad_(True)
    sampler = WeightedRandomSampler(weights=[1.0] * len(forget_indices), num_samples=len(retain_indices), replacement=True)
    sampled_forget_loader = DataLoader(forgetset_train, sampler=sampler, batch_size=args.batch_size, collate_fn=collate)
    return our(model, forgetloader, forget_text_loader, forget_indices, retainloader, retain_text_loader, retain_indices, sampled_forget_loader, args)


def _limited_batches(loader, max_batches: Optional[int] = None):
    if max_batches is None:
        yield from loader
    else:
        for idx, batch in enumerate(loader):
            if idx >= max_batches:
                break
            yield batch


def _slice_single_example_batch(batch: Any):
    if isinstance(batch, tuple):
        return tuple(_slice_single_example_batch(x) for x in batch)
    if isinstance(batch, list):
        return batch[:1]
    if isinstance(batch, dict) or hasattr(batch, "items"):
        return {k: _slice_single_example_batch(v) for k, v in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch[:1]
    return batch


def _compute_diag_saliency(model, loader, args, modality: str = "multi", max_batches: Optional[int] = None):
    saliency = {}
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    for batch in tqdm(_limited_batches(loader, max_batches), desc=f"[Saliency][{modality}]"):
        model.zero_grad(set_to_none=True)
        inputs = batch_to_inputs(batch, model, args.device, modality=modality, args=args)
        outputs = model(**inputs)
        loss = outputs.loss
        loss.backward()
        for name, param in model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            g2 = param.grad.detach().float().pow(2).cpu()
            if name not in saliency:
                saliency[name] = g2.clone()
            else:
                saliency[name].add_(g2)
    if not was_training:
        model.eval()
    model.zero_grad(set_to_none=True)
    return saliency


def _build_saliency_masks(model, target_saliency, preserve_saliency, beta: float = 1.0, eps: float = 1e-12):
    masks = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ts = target_saliency.get(name)
        if ts is None:
            masks[name] = torch.zeros_like(param.detach(), dtype=torch.float32, device="cpu")
            continue
        ps = preserve_saliency.get(name)
        ratio = ts / eps if ps is None else ts / (ps + eps)
        masks[name] = (ratio >= beta).to(torch.float32)
    return masks


def _apply_grad_masks(model, masks):
    for name, param in model.named_parameters():
        if param.grad is None or name not in masks:
            continue
        mask = masks[name].to(param.grad.device, dtype=param.grad.dtype)
        param.grad.mul_(mask)


def MMUNLEARNER(forget_loader, retain_loader, retain_text_loader, model, args):
    epochs = getattr(args, "baseline_forget_training_epochs", 2)
    beta = getattr(args, "mmunlearner_beta", 0.65)
    lr = getattr(args, "mmunlearner_lr", 9e-3)#9e-4
    max_sal_batches = getattr(args, "mmunlearner_saliency_batches", 8)
    text_weight = getattr(args, "mmunlearner_text_weight", 1.0)

    target_sal = _compute_diag_saliency(model, forget_loader, args, modality="multi", max_batches=max_sal_batches)
    preserve_sal = _compute_diag_saliency(model, retain_loader, args, modality="multi", max_batches=max_sal_batches)
    if retain_text_loader is not None:
        preserve_text_sal = _compute_diag_saliency(model, retain_text_loader, args, modality="text", max_batches=max_sal_batches)
        for k, v in preserve_text_sal.items():
            preserve_sal[k] = preserve_sal.get(k, 0) + v

    masks = _build_saliency_masks(model, target_sal, preserve_sal, beta=beta)
    _maybe_print_trainable(model)
    optimizer = _get_train_optimizer(model, lr=lr)
    total_steps = (len(forget_loader) + len(retain_loader) + (len(retain_text_loader) if retain_text_loader is not None else 0)) * epochs
    lr_scheduler = _linear_scheduler(optimizer, max(total_steps, 1))

    model.train()
    for epoch in range(epochs):
        for batch in tqdm(forget_loader, desc=f"[MMUNLEARNER][Forget] {epoch+1}/{epochs}"):
            optimizer.zero_grad()
            inputs = batch_to_inputs(batch, model, args.device, modality="multi", args=args)
            outputs = model(**inputs)
            loss = -outputs.loss
            loss.backward()
            _apply_grad_masks(model, masks)
            optimizer.step()
            lr_scheduler.step()

        for batch in tqdm(retain_loader, desc=f"[MMUNLEARNER][Retain-M] {epoch+1}/{epochs}"):
            optimizer.zero_grad()
            inputs = batch_to_inputs(batch, model, args.device, modality="multi", args=args)
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            _apply_grad_masks(model, masks)
            optimizer.step()
            lr_scheduler.step()

        # if retain_text_loader is not None:
        #     for batch in tqdm(retain_text_loader, desc=f"[MMUNLEARNER][Retain-T] {epoch+1}/{epochs}"):
        #         optimizer.zero_grad()
        #         inputs = batch_to_inputs(batch, model, args.device, modality="text", args=args)
        #         outputs = model(**inputs)
        #         loss = text_weight * outputs.loss
        #         loss.backward()
        #         _apply_grad_masks(model, masks)
        #         optimizer.step()
        #         lr_scheduler.step()
    return model


def _masked_kl_and_unlikelihood(logits, ref_logits, labels, masked_token_ids=None):
    token_mask = (labels != -100)
    if token_mask.sum() == 0:
        zero = logits.new_tensor(0.0)
        return zero, zero
    log_p = F.log_softmax(logits.float(), dim=-1)
    q = F.softmax(ref_logits.float(), dim=-1)
    vocab_mask = torch.ones(logits.size(-1), dtype=torch.bool, device=logits.device)
    if masked_token_ids is not None and len(masked_token_ids) > 0:
        masked_token_ids = torch.tensor(sorted(set(int(x) for x in masked_token_ids)), device=logits.device)
        masked_token_ids = masked_token_ids[(masked_token_ids >= 0) & (masked_token_ids < logits.size(-1))]
        if masked_token_ids.numel() > 0:
            vocab_mask[masked_token_ids] = False
    log_p_masked = log_p[..., vocab_mask]
    q_masked = q[..., vocab_mask]
    kl_tok = F.kl_div(log_p_masked, q_masked, reduction="none").sum(-1)
    kl_tok = (kl_tok * token_mask.float()).sum() / token_mask.float().sum().clamp_min(1.0)
    if masked_token_ids is None or len(masked_token_ids) == 0:
        unlikelihood = logits.new_tensor(0.0)
    else:
        probs = F.softmax(logits.float(), dim=-1)
        target_prob = probs[..., masked_token_ids].sum(-1)
        unlikelihood = -torch.log((1.0 - target_prob).clamp_min(1e-6))
        unlikelihood = (unlikelihood * token_mask.float()).sum() / token_mask.float().sum().clamp_min(1.0)
    return kl_tok, unlikelihood


def SIU(forget_loader, retain_loader, model, args):
    import torch
    from copy import deepcopy

    def _slice_batch_to_n(batch, n):
        if batch is None:
            return None
        if isinstance(batch, torch.Tensor):
            return batch[:n]
        if isinstance(batch, tuple):
            return tuple(_slice_batch_to_n(x, n) for x in batch)
        if isinstance(batch, list):
            return batch[:n]
        if isinstance(batch, dict):
            return {k: _slice_batch_to_n(v, n) for k, v in batch.items()}
        return batch

    steps = getattr(args, "siu_steps", 6)
    lr = getattr(args, "siu_lr", 5e-4)
    alpha = getattr(args, "siu_alpha", 1.0)
    lam = getattr(args, "siu_lambda", 1.0)
    retain_weight = getattr(args, "siu_retain_weight", 1.0)

    is_llava = "llava" in args.model.lower()
    llava_retain_bs = getattr(args, "siu_llava_batch_size", 1)

    oracle_model = deepcopy(model).eval().to(args.device)
    for p in oracle_model.parameters():
        p.requires_grad = False

    #  llava 
    if is_llava:
        try:
            model.config.use_cache = False
        except Exception:
            pass
        try:
            oracle_model.config.use_cache = False
        except Exception:
            pass
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    optimizer = _get_train_optimizer(model, lr=lr)
    model.train()

    first_forget_batch = next(iter(forget_loader))
    single_forget_batch = _slice_single_example_batch(first_forget_batch)
    single_forget_inputs = batch_to_inputs(
        single_forget_batch, model, args.device, modality="multi", args=args
    )
    labels = single_forget_inputs["labels"]
    target_token_ids = labels[labels != -100].unique().tolist()

    retain_iter = iter(retain_loader)
    for _ in range(steps):
        optimizer.zero_grad()

        outputs = model(**single_forget_inputs)
        with torch.no_grad():
            ref_outputs = oracle_model(**single_forget_inputs)

        dmk_kl, unlikelihood = _masked_kl_and_unlikelihood(
            outputs.logits,
            ref_outputs.logits,
            single_forget_inputs["labels"],
            target_token_ids,
        )

        try:
            retain_batch = next(retain_iter)
        except StopIteration:
            retain_iter = iter(retain_loader)
            retain_batch = next(retain_iter)

        #  llava  retain batch,
        if is_llava:
            retain_batch = _slice_batch_to_n(retain_batch, llava_retain_bs)

        retain_inputs = batch_to_inputs(
            retain_batch, model, args.device, modality="multi", args=args
        )
        retain_loss = model(**retain_inputs).loss

        loss = alpha * unlikelihood + lam * dmk_kl + retain_weight * retain_loss
        loss.backward()
        optimizer.step()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return model

class MLLMEraserState:
    def __init__(self, model, layer_module, direction, forget_centroid, retain_centroid, scale=3.0, threshold=-0.1):
        self.model = model
        self.layer_module = layer_module
        self.direction = direction.detach().float()
        self.forget_centroid = forget_centroid.detach().float()
        self.retain_centroid = retain_centroid.detach().float()
        self.scale = float(scale)
        self.threshold = float(threshold)
        self.handle = None

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor) or hidden.dim() < 3:
            return output
        h_last = hidden[:, -1, :].float()
        f = self.forget_centroid.to(h_last.device)
        r = self.retain_centroid.to(h_last.device)
        d = self.direction.to(hidden.device, dtype=hidden.dtype)
        sim_f = F.cosine_similarity(h_last, f.unsqueeze(0), dim=-1)
        sim_r = F.cosine_similarity(h_last, r.unsqueeze(0), dim=-1)
        gate = (sim_f - sim_r > self.threshold).to(hidden.dtype).view(-1, 1, 1)
        hidden = hidden + gate * self.scale * d.view(1, 1, -1)
        return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

    def install(self):
        if self.handle is None:
            self.handle = self.layer_module.register_forward_hook(self._hook)
        return self

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def _resolve_language_layers(model, args=None):
    family = infer_model_family(model, args=args)
    root = model
    if hasattr(root, "base_model") and hasattr(root.base_model, "model"):
        root = root.base_model.model

    if family == "llava":
        if hasattr(root, "language_model") and hasattr(root.language_model, "model"):
            return root.language_model.model.layers
        if hasattr(root, "language_model") and hasattr(root.language_model, "layers"):
            return root.language_model.layers
        if hasattr(root, "model") and hasattr(root.model, "layers"):
            return root.model.layers

    if family in {"qwen", "qwen3"}:
        if hasattr(root, "language_model") and hasattr(root.language_model, "layers"):
            return root.language_model.layers
        if hasattr(root, "model") and hasattr(root.model, "layers"):
            return root.model.layers
        if hasattr(root, "layers"):
            return root.layers

    raise AttributeError("Cannot resolve language layers for MLLMEraser")


def _collect_layer_centroid(model, loader, args, layer_idx: int, modality: str = "multi", max_batches: Optional[int] = None):
    layers = _resolve_language_layers(model, args=args)
    layer_module = layers[layer_idx]
    acts = []

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if isinstance(hidden, torch.Tensor) and hidden.dim() >= 3:
            acts.append(hidden[:, -1, :].detach().float().cpu())

    handle = layer_module.register_forward_hook(hook)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch in tqdm(_limited_batches(loader, max_batches), desc=f"[MLLMEraser][Collect {modality}]"):
            inputs = batch_to_inputs(batch, model, args.device, modality=modality, args=args)
            _ = model(**inputs)
    handle.remove()
    if was_training:
        model.train()
    if len(acts) == 0:
        raise RuntimeError("No activations were collected for MLLMEraser")
    return torch.cat(acts, dim=0).mean(dim=0)


def MLLMEraser(model, forget_loader, retain_loader, args):
    layers = _resolve_language_layers(model, args=args)
    default_layer = len(layers) - 1
    layer_idx = int(getattr(args, "mllmeraser_layer", default_layer))
    layer_idx = max(0, min(layer_idx, len(layers) - 1))
    max_batches = getattr(args, "mllmeraser_collect_batches", 8)
    scale = getattr(args, "mllmeraser_scale", 2.0) #mllmu qwen8 30  llava 2    clear qwen 5%20  10%10.0   clear llava 5-10% 1 
    threshold = getattr(args, "mllmeraser_threshold", -0.2)
    forget_centroid = _collect_layer_centroid(model, forget_loader, args, layer_idx, modality="multi", max_batches=max_batches)
    retain_centroid = _collect_layer_centroid(model, retain_loader, args, layer_idx, modality="multi", max_batches=max_batches)
    direction = retain_centroid - forget_centroid
    state = MLLMEraserState(model, layers[layer_idx], direction, forget_centroid, retain_centroid, scale=scale, threshold=threshold)
    state.install()
    setattr(model, "_mllmeraser_state", state)
    print(f"[MLLMEraser] installed on layer {layer_idx} with scale={scale}, threshold={threshold}")
    return model


__all__ = [
    "infer_model_family",
    "batch_to_inputs",
    "ga_difference_training",
    "kl_min",
    "npo",
    "MANUPruner",
    "our",
    "MIP",
    "MMUNLEARNER",
    "SIU",
    "MLLMEraser",
    "MLLMEraserState",
]


def _parse_method_list(value, default=None):
    if default is None:
        default = ["mip", "mmunlearner", "siu", "mllmeraser"]
    value = str(value or "").strip()
    if not value or value.lower() == "none":
        return list(default)
    if value.lower() == "all":
        return list(default)
    return [x.strip().lower() for x in value.split(",") if x.strip()]


def _str_to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "t"}
    return bool(value)


def add_unlearning_suite_args(parser):
    """Add CLI options for the aggregate baseline-unlearning runner."""
    parser.add_argument("--unlearning_suite_methods", type=str, default="", help="Comma-separated methods: mip,manupruner,mmunlearner,siu,mllmeraser.")
    parser.add_argument("--manu_alpha", type=float, default=0.3)
    parser.add_argument("--manu_decay", type=float, default=0.1)
    parser.add_argument("--manu_tau", type=float, default=0.1)
    parser.add_argument("--mmunlearner_beta", type=float, default=0.65)
    parser.add_argument("--mmunlearner_lr", type=float, default=9e-3)
    parser.add_argument("--mmunlearner_saliency_batches", type=int, default=8)
    parser.add_argument("--mmunlearner_text_weight", type=float, default=1.0)
    parser.add_argument("--siu_lr", type=float, default=1e-5)
    parser.add_argument("--siu_steps", type=int, default=100)
    parser.add_argument("--siu_alpha", type=float, default=0.5)
    parser.add_argument("--siu_lambda", type=float, default=1.0)
    parser.add_argument("--siu_retain_weight", type=float, default=1.0)
    parser.add_argument("--mllmeraser_layer", type=int, default=-1)
    parser.add_argument("--mllmeraser_scale", type=float, default=1.0)
    parser.add_argument("--mllmeraser_threshold", type=float, default=0.0)
    parser.add_argument("--mllmeraser_collect_batches", type=int, default=8)
    return parser


def run_unlearning_experiments(
    processor,
    args,
    forgetloader,
    retainloader,
    forgetset_train,
    forget_text_loader,
    retain_text_loader,
    forget_indices,
    retain_indices,
    collate,
    forgetset_clf_eval,
    forgetset_gen_eval,
    retainset_clf_eval,
    retainset_gen_eval,
    model,
):
    """Run the selected aggregate baseline unlearning methods on the given model."""
    selected = _parse_method_list(getattr(args, "unlearning_suite_methods", ""), default=[getattr(args, "unlearning", "mip")])
    summary = {"selected_methods": selected, "results": {}}

    for method in selected:
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        wall_start = __import__("time").perf_counter()
        if start_time is not None:
            start_time.record()

        if method in {"mip", "our"}:
            model = MIP(model, forgetloader, forget_text_loader, forget_indices, retainloader, retain_text_loader, retain_indices, forgetset_train, collate, args)
        elif method in {"manu", "manupruner"}:
            pruner = MANUPruner(model, device=getattr(args, "device", "cuda"))
            forget_scores = pruner.compute_importance(model, forgetloader, tau=getattr(args, "manu_tau", 0.1))
            retain_scores = pruner.compute_importance(model, retainloader, tau=getattr(args, "manu_tau", 0.1))
            model, cancel_hooks = pruner.prune(model, forget_scores, retain_scores, alpha=getattr(args, "manu_alpha", 0.3), decay=getattr(args, "manu_decay", 0.1))
            summary["results"].setdefault(method, {})["has_cancel_hooks"] = cancel_hooks is not None
        elif method == "mmunlearner":
            model = MMUNLEARNER(forgetloader, retainloader, retain_text_loader, model, args)
        elif method == "siu":
            model = SIU(forgetloader, retainloader, model, args)
        elif method in {"mllmeraser", "eraser"}:
            model = MLLMEraser(model, forgetloader, retainloader, args)
        else:
            summary["results"][method] = {"skipped": True, "reason": f"unknown_method:{method}"}
            continue

        if end_time is not None:
            end_time.record()
            torch.cuda.synchronize()
            cuda_ms = float(start_time.elapsed_time(end_time))
        else:
            cuda_ms = None
        wall_s = __import__("time").perf_counter() - wall_start
        summary["results"].setdefault(method, {}).update({
            "completed": True,
            "wall_time_s": float(wall_s),
            "cuda_time_ms": cuda_ms,
        })
    return summary
