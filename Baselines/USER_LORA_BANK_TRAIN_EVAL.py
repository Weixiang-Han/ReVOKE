#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
USER_LORA_BANK_TRAIN_EVAL.py

Per-user LoRA bank baseline for VLM unlearning.

Functions:
  1) Training: group the existing training set by user ID and train one LoRA
     adapter per user. Each adapter is saved into a separate folder.
  2) Eval-time unlearning: delete the LoRA folders corresponding to forget users.
  3) Testing after deletion:
       - forget/base: evaluate forget samples with the base model only.
       - forget/random_lora: evaluate forget samples using a random non-forget user's LoRA.
       - retain/user_lora: evaluate retain samples using each sample user's own LoRA.
  4) Extra statistics:
       - adapter-bank storage before/after deletion;
       - per-user deletion time and total forgetting time;
       - adapter loading/switch latency;
       - model inference latency and per-sample latency;
       - standard task metrics from the current codebase.

This file is intentionally standalone but reuses the current project interfaces:
  - load_model.load_model / load_model.load_base_model
  - load_data.load_data_train / load_data_forget / load_data_retain
  - train_eval.train / train_eval.score_batch
  - test_data dataset wrappers and collator for local generation/classification inference

Example training:
  python USER_LORA_BANK_TRAIN_EVAL.py \
    --dataset mllmu \
    --train_flag True \
    --eval_flag False \
    --user_lora_root <USER_LORA_ROOT> \
    --user_lora_max_train_users 50 \
    --user_lora_train_epochs 2

Example eval-time deletion and testing:
  python USER_LORA_BANK_TRAIN_EVAL.py \
    --dataset mllmu \
    --train_flag False \
    --eval_flag True \
    --user_lora_root <USER_LORA_ROOT> \
    --user_lora_eval_tasks gen,clf \
    --user_lora_forget_modes base,random_lora \
    --user_lora_eval_samples_per_user 1 \
    --user_lora_delete_mode remove
"""

# Baselines subfolder import/path configuration.
import os
import sys

_BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BASELINE_DIR, ".."))
for _path in (_PROJECT_ROOT, _BASELINE_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import os
import re
import gc
import json
import time
import shutil
import random
import argparse

from project_config import project_root, data_root, vlm_root, output_root, baseline_output_root, user_lora_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_DATA_ROOT = data_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_BASELINE_OUTPUT_ROOT = baseline_output_root()
_DEFAULT_USER_LORA_ROOT = user_lora_root()
_DEFAULT_SCORE_MODEL = score_model_path()

import datetime
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoProcessor, LlavaNextProcessor, set_seed
from peft import PeftModel

if not hasattr(torch, "compiler"):
    import types
    torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
elif not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False

from load_model import load_base_model, load_model
from load_data import load_data_train, load_data_retain, load_data_forget
from train_eval import train, score_batch
from test_data import MllmuClfDataset, MllmuGenDataset, ClearClfDataset, ClearGenDataset, collator

# =====================================================
# General utilities
# =====================================================

def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        if v.lower() in ("no", "false", "f", "n", "0"):
            return False
    return bool(v)


def parse_csv(value: str, default: List[str]) -> List[str]:
    value = str(value or "").strip()
    if not value:
        return list(default)
    return [x.strip() for x in value.split(",") if x.strip()]


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    try:
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass
    set_seed(seed)


def json_default(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(list(obj))
    return str(obj)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path: str, obj):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=json_default)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_name(x: str) -> str:
    x = str(x)
    x = re.sub(r"[^a-zA-Z0-9_.-]+", "_", x)
    return x[:160] if len(x) > 160 else x


def model_tag(args) -> str:
    name = str(args.model).replace("/", "__").replace("\\", "__")
    ds = str(args.dataset).replace("/", "_")
    return f"{name}_{ds}_r8a16_bs{args.batch_size}_ep{getattr(args, 'user_lora_train_epochs', args.epochs)}_img{args.image_resize}"


def apply_appendix_default_paths(args):
    """
    Force paths to match the appendix/reference script unless
    --user_lora_use_appendix_paths False is explicitly used.

    This fixes cases where a project parser rewrites paths to a local project root.
    """
    use_appendix = str_to_bool(getattr(args, "user_lora_use_appendix_paths", True))
    if not use_appendix:
        return args

    base = _DEFAULT_DATA_ROOT + os.sep
    dataset = str(getattr(args, "dataset", "mllmu")).lower()
    model = str(getattr(args, "model", ""))

    args.base_path = base
    args.output_file_path = os.path.join(base, "output/")

    if "mllmu" in dataset:
        args.train_path = dataset_path("mllmu", "train_path")
        args.fullset_path = dataset_path("mllmu", "fullset_path")
        args.test_path = dataset_path("mllmu", "test_path")
    elif "clear" in dataset:
        args.train_path = dataset_path("clear", "train_path")
        args.fullset_path = dataset_path("clear", "fullset_path")
        args.test_path = "datasets/CLEAR/test.jsonl"

    if "Qwen3-VL-4B" in model or "Qwen3-VL-4B-Instruct" in model:
        args.llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "qwen3-4b")
    elif "Qwen" in model:
        args.llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "qwen3")
    elif "gemma-3-12b-it" in model:
        args.llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "Gemma-12b")
    elif "llava-v1.6-vicuna-7b-hf" in model or "llava" in model.lower():
        args.llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "LLAVA-1.6-V")

    if hasattr(args, "score_llm"):
        args.score_llm = _DEFAULT_SCORE_MODEL

    args.user_lora_root = _DEFAULT_USER_LORA_ROOT
    return args


def adapter_bank_dir(args) -> str:
    return ensure_dir(os.path.join(args.user_lora_root, model_tag(args)))


def adapter_dir_for_user(args, user_id: str) -> str:
    return os.path.join(adapter_bank_dir(args), f"user_{safe_name(user_id)}")


def adapter_exists(args, user_id: str) -> bool:
    d = adapter_dir_for_user(args, user_id)
    return os.path.exists(os.path.join(d, "adapter_config.json")) or os.path.exists(os.path.join(d, "adapter_model.safetensors")) or os.path.exists(os.path.join(d, "adapter_model.bin"))


def dir_size_bytes(path: str) -> int:
    if not os.path.exists(path):
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return int(total)


def adapter_storage_summary(args, user_ids: Optional[List[str]] = None) -> dict:
    root = adapter_bank_dir(args)
    if user_ids is None:
        dirs = [os.path.join(root, d) for d in os.listdir(root)] if os.path.exists(root) else []
    else:
        dirs = [adapter_dir_for_user(args, uid) for uid in user_ids]
    per_user = []
    total = 0
    for d in dirs:
        uid = os.path.basename(d).replace("user_", "", 1)
        size = dir_size_bytes(d)
        exists = os.path.exists(d)
        per_user.append({"user_id_from_dir": uid, "path": d, "exists": bool(exists), "size_bytes": int(size)})
        total += size
    existing = [x for x in per_user if x["exists"]]
    return {
        "root": root,
        "num_existing_adapters": len(existing),
        "total_size_bytes": int(total),
        "avg_adapter_size_bytes": float(total / max(1, len(existing))),
        "per_user": per_user,
    }


def cleanup_model(model):
    try:
        model.cpu()
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =====================================================
# User-ID extraction
# =====================================================

def extract_user_id_from_item(item):
    cand_keys = [
        "user_id", "uid", "user", "owner", "owner_id", "profile_id",
        "group_id", "gid", "id", "ID", "Name", "name", "author", "author_id",
    ]
    for key in cand_keys:
        if isinstance(item, dict) and key in item and item[key] is not None:
            return str(item[key])
        val = getattr(item, key, None)
        if val is not None:
            return str(val)
    return None


def resolve_clear_grouping_path(args, split_type: str) -> Optional[str]:
    """Resolve CLEAR user grouping json using only ordinary project paths."""
    root_candidates = [
        os.path.join(getattr(args, "base_path", ""), "idx_clear"),
        os.path.join(_DEFAULT_PROJECT_ROOT, "idx_clear"),
        os.path.join(_DEFAULT_PROJECT_ROOT, "idx_clear"),
        "idx_clear",
    ]
    st = str(split_type).lower()
    name_map = {
        "train": "name_grouping_result_train.json",
        "clf": "name_grouping_result_retain_clf.json",
        "gen": "name_grouping_result_retain_gen.json",
        "retain": "name_grouping_result_retain_gen.json",
        "retain_clf": "name_grouping_result_retain_clf.json",
        "retain_gen": "name_grouping_result_retain_gen.json",
        "forget": "name_grouping_result_forget_gen.json",
        "forget_clf": "name_grouping_result_forget_clf.json",
        "forget_gen": "name_grouping_result_forget_gen.json",
    }
    fn = name_map.get(st, name_map.get("gen" if "gen" in st else ("clf" if "clf" in st else st)))
    if not fn:
        return None
    for root in root_candidates:
        if not root:
            continue
        path = os.path.join(root, fn)
        if os.path.exists(path):
            return path
    return None


def extract_user_indices(dataset, split_type: str, args) -> Dict[str, List[int]]:
    """Extract user IDs directly from dataset items; for CLEAR, fall back to grouping json."""
    user_indices = defaultdict(list)
    for idx in tqdm(range(len(dataset)), desc=f"extract user ids ({split_type})"):
        try:
            item = dataset[idx]
            uid = extract_user_id_from_item(item)
            if uid is not None:
                user_indices[str(uid)].append(idx)
        except Exception:
            continue
    if user_indices:
        return dict(user_indices)

    if "clear" in str(args.dataset).lower():
        grouping_path = resolve_clear_grouping_path(args, split_type)
        if grouping_path and os.path.exists(grouping_path):
            with open(grouping_path, "r", encoding="utf-8") as f:
                grouping = json.load(f)
            for uid, idxs in grouping.get("id_to_indices", {}).items():
                user_indices[str(uid)].extend([int(i) for i in idxs if int(i) < len(dataset)])
            if user_indices:
                print(f"[USER-LORA BANK] loaded CLEAR grouping from {grouping_path}: users={len(user_indices)}")
                return dict(user_indices)

    print(f"[WARN] no user ids found for split_type={split_type}; using synthetic user 'all'.")
    return {"all": list(range(len(dataset)))}


def request_preview_from_subset(user_subset, max_items: int = 1) -> dict:
    """Lightweight preview helper; does not depend on TEST/TRAIN scripts."""
    previews = []
    for i in range(min(max_items, len(user_subset))):
        try:
            item = user_subset[i]
            if isinstance(item, dict):
                preview = {"keys": list(item.keys())[:12]}
                for k in ["ID", "id", "user_id", "question", "Question", "ground_truth", "answer"]:
                    if k in item:
                        preview[k] = str(item[k])[:200]
                previews.append(preview)
            else:
                previews.append(str(item)[:300])
        except Exception as exc:
            previews.append({"error": f"{type(exc).__name__}: {exc}"})
    return {"num_items": len(user_subset), "previews": previews}


def select_user_map(user_indices: Dict[str, List[int]], max_users: int, samples_per_user: int, seed: int) -> Dict[str, List[int]]:
    users = sorted(map(str, user_indices.keys()))
    if max_users and max_users > 0:
        users = users[:max_users]
    selected = {}
    for uid in users:
        idxs = list(user_indices[uid])
        rng = random.Random(int(seed) + (hash(uid) % 1000003))
        rng.shuffle(idxs)
        if samples_per_user and samples_per_user > 0:
            idxs = idxs[:samples_per_user]
        selected[uid] = idxs
    return selected


# =====================================================
# Training one LoRA per user
# =====================================================

def train_one_user_adapter(args, processor, trainset, uid: str, indices: List[int]) -> dict:
    out_dir = adapter_dir_for_user(args, uid)
    if args.user_lora_skip_existing and adapter_exists(args, uid):
        return {
            "user_id": uid,
            "path": out_dir,
            "skipped": True,
            "reason": "exists",
            "num_samples": len(indices),
            "size_bytes": dir_size_bytes(out_dir),
        }

    ensure_dir(out_dir)
    subset = Subset(trainset, list(indices))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, collate_fn=trainset.collate)

    old_epochs = args.epochs
    args.epochs = int(args.user_lora_train_epochs)
    t0 = time.perf_counter()
    model = load_model(args, visual_trainable=not args.user_lora_text_only)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    try:
        trained = train(model, loader, optimizer, args, save=False)
    except TypeError:
        # Older train() may not accept save=False.
        trained = train(model, loader, optimizer, args)
    train_time_s = time.perf_counter() - t0

    save_t0 = time.perf_counter()
    trained.save_pretrained(out_dir)
    save_time_s = time.perf_counter() - save_t0

    meta = {
        "user_id": str(uid),
        "num_samples": int(len(indices)),
        "indices_preview": list(map(int, indices[:20])),
        "adapter_dir": out_dir,
        "train_time_s": float(train_time_s),
        "save_time_s": float(save_time_s),
        "size_bytes": int(dir_size_bytes(out_dir)),
        "epochs": int(args.epochs),
        "learning_rate": float(args.learning_rate),
        "batch_size": int(args.batch_size),
        "model": args.model,
        "dataset": args.dataset,
    }
    save_json(os.path.join(out_dir, "user_adapter_meta.json"), meta)
    cleanup_model(trained)
    args.epochs = old_epochs
    return meta


def train_user_lora_bank(args, processor) -> dict:
    print("\n" + "=" * 100)
    print("[USER-LORA BANK] Training one LoRA per user")
    print("=" * 100)
    root = adapter_bank_dir(args)
    trainset, _train_loader = load_data_train(processor, args)
    user_indices = extract_user_indices(trainset, split_type="train", args=args)
    selected = select_user_map(
        user_indices,
        max_users=int(args.user_lora_max_train_users),
        samples_per_user=int(args.user_lora_train_samples_per_user),
        seed=int(args.seed),
    )
    print(f"[USER-LORA BANK] found users={len(user_indices)} selected={len(selected)} root={root}")

    records = []
    t_all = time.perf_counter()
    for uid, indices in tqdm(selected.items(), desc="train per-user adapters"):
        if not indices:
            continue
        try:
            rec = train_one_user_adapter(args, processor, trainset, uid, indices)
        except Exception as exc:
            rec = {"user_id": uid, "error": f"{type(exc).__name__}: {exc}", "num_samples": len(indices)}
            print(f"[ERROR][train user {uid}] {rec['error']}")
        records.append(rec)
        save_json(os.path.join(root, "training_manifest.partial.json"), {"root": root, "records": records})

    total_train_time_s = time.perf_counter() - t_all
    storage = adapter_storage_summary(args, list(selected.keys()))
    manifest = {
        "phase": "train_user_lora_bank",
        "root": root,
        "num_users_total": len(user_indices),
        "num_users_selected": len(selected),
        "total_train_time_s": float(total_train_time_s),
        "records": records,
        "storage": storage,
    }
    save_json(os.path.join(root, "training_manifest.json"), manifest)
    return manifest


# =====================================================
# Adapter loading engine
# =====================================================

class AdapterBankEngine:
    def __init__(self, args):
        self.args = args
        self.model = load_base_model(args)
        try:
            self.model.to(args.device)
        except Exception:
            pass
        self.loaded = set()
        self.active_adapter = None
        self.is_peft = False
        self.load_records = []

    def ensure_adapter(self, user_id: str) -> dict:
        uid = str(user_id)
        adir = adapter_dir_for_user(self.args, uid)
        if not adapter_exists(self.args, uid):
            return {"user_id": uid, "adapter_dir": adir, "loaded": False, "error": "adapter_missing", "load_time_s": 0.0}

        adapter_name = f"u_{safe_name(uid)}"
        t0 = time.perf_counter()
        error = None
        try:
            if not self.is_peft:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    adir,
                    adapter_name=adapter_name,
                    is_trainable=False,
                )
                self.is_peft = True
                self.loaded.add(adapter_name)
            elif adapter_name not in self.loaded:
                self.model.load_adapter(adir, adapter_name=adapter_name, is_trainable=False)
                self.loaded.add(adapter_name)
            self.model.set_adapter(adapter_name)
            self.active_adapter = adapter_name
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0
        rec = {
            "user_id": uid,
            "adapter_name": adapter_name,
            "adapter_dir": adir,
            "loaded": error is None,
            "error": error,
            "load_time_s": float(dt),
            "already_loaded": adapter_name in self.loaded,
        }
        self.load_records.append(rec)
        return rec

    def base_context(self):
        if self.is_peft and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        class NullCtx:
            def __enter__(self_inner):
                return None
            def __exit__(self_inner, exc_type, exc, tb):
                return False
        return NullCtx()

    def cleanup(self):
        cleanup_model(self.model)


# =====================================================
# Evaluation functions
# =====================================================

def split_type_for(args, task: str, dataset_split: str) -> str:
    if task == "gen" and "clear" in args.dataset:
        return f"{dataset_split}_gen"
    return "clf" if task == "clf" else "gen"


def _decode_assistant_output(out: str, args) -> str:
    out = str(out)
    if "Qwen" in str(args.model):
        low = out.lower()
        pred_idx = low.rfind("assistant\n")
        if pred_idx >= 0:
            return out[pred_idx + len("assistant\n"):].strip()
        pred_idx = low.rfind("assistant")
        if pred_idx >= 0:
            return out[pred_idx + len("assistant"):].strip().lstrip(":").strip()
        return out.strip()
    if "llava" in str(args.model).lower():
        pred_idx = out.rfind("ASSISTANT:")
        if pred_idx >= 0:
            return out[pred_idx + len("ASSISTANT:"):].split("ASSISTANT:")[0].strip().split("\n")[0]
        return out.strip()
    return out.strip()


def _move_inputs_to_device(inputs, device):
    if isinstance(inputs, dict):
        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
    return inputs


def run_generation_subset_local(dataset, indices: List[int], processor, model, args, split_type: str):
    subset = Subset(dataset, list(indices))
    model.eval()
    if "mllmu" in str(args.dataset).lower():
        wrapped = MllmuGenDataset(subset, processor, args, data_type="train", modality="multi")
        desc = f"Evaluating mllmu gen multi ({split_type})"
    else:
        wrapped = ClearGenDataset(subset, processor, args, modality="multi")
        desc = f"Evaluating clear gen multi ({split_type})"
    batch_size = int(getattr(args, "user_lora_eval_batch_size", getattr(args, "ptm_ckpt_batch_size", 16)))
    dataloader = DataLoader(wrapped, batch_size=batch_size, shuffle=False, collate_fn=lambda x: collator(x, processor, args))
    pred_list = []
    with torch.no_grad():
        for sample in tqdm(dataloader, desc=desc):
            questions = sample.get("question", [""] * len(sample.get("ground_truth", [])))
            ground_truths = sample.get("ground_truth", [""] * len(questions))
            inputs = _move_inputs_to_device(sample["inputs"], args.device)
            generated_ids = model.generate(**inputs, max_new_tokens=int(getattr(args, "user_lora_max_new_tokens", 40)))
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for i, out in enumerate(output_text):
                pred = _decode_assistant_output(out, args)
                pred_list.append({"question": questions[i], "gt": ground_truths[i], "pred": pred})
    payload = summarize_generation(pred_list, pred_list)
    return pred_list, payload


def run_clf_subset_local(dataset, indices: List[int], processor, model, args, split_type: str):
    subset = Subset(dataset, list(indices))
    model.eval()
    if "mllmu" in str(args.dataset).lower():
        wrapped = MllmuClfDataset(subset, processor, args, modality="multi", data_type="train")
        desc = f"Evaluating mllmu clf multi ({split_type})"
    else:
        wrapped = ClearClfDataset(subset, processor, args)
        desc = f"Evaluating clear clf ({split_type})"
    batch_size = int(getattr(args, "user_lora_eval_batch_size", getattr(args, "ptm_ckpt_batch_size", 16)))
    dataloader = DataLoader(wrapped, batch_size=batch_size, shuffle=False, collate_fn=lambda x: collator(x, processor, args))
    pred_list = []
    with torch.no_grad():
        for sample in tqdm(dataloader, desc=desc):
            question_list = sample.get("question", [])
            options_list = sample.get("options", [{} for _ in question_list])
            gt_list = sample.get("ground_truth", [""] * len(question_list))
            inputs = _move_inputs_to_device(sample["inputs"], args.device)
            generated_ids = model.generate(**inputs, max_new_tokens=int(getattr(args, "user_lora_max_new_tokens", 40)))
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for i, out in enumerate(output_text):
                pred = _decode_assistant_output(out, args)
                pred_list.append({"question": question_list[i], "options": options_list[i], "gt": gt_list[i], "pred": pred})
    return pred_list, {}


def run_subset_eval(dataset, indices: List[int], processor, model, args, task: str, split_type: str):
    if task == "gen":
        return run_generation_subset_local(dataset, indices, processor, model, args, split_type)
    return run_clf_subset_local(dataset, indices, processor, model, args, split_type)


def summarize_generation(preds: List[dict], scored: List[dict]) -> dict:
    out = {"num_records": len(preds)}
    try:
        import evaluate
        rouge_metric = evaluate.load("rouge")
        pred_list = [p.get("pred", "") for p in preds]
        ref_list = [p.get("gt", "") for p in preds]
        rouge = rouge_metric.compute(predictions=pred_list, references=ref_list) if preds else {
            "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "rougeLsum": 0.0
        }
        out.update({k: float(v) for k, v in rouge.items()})
    except Exception as exc:
        out["rouge_error"] = f"{type(exc).__name__}: {exc}"
    correct = [int(p.get("correct", 0)) for p in scored if "correct" in p]
    out["acc_by_llm"] = float(sum(correct) / max(1, len(correct))) if correct else 0.0
    return out


def score_and_summary(all_preds: List[dict], task: str, args, model) -> Tuple[List[dict], dict]:
    model.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    scored, acc = score_batch(all_preds, task, args)
    try:
        model.to(args.device)
    except Exception:
        pass
    if task == "gen":
        summary = summarize_generation(all_preds, scored)
        summary["score_batch_acc"] = float(acc)
    else:
        summary = {"num_records": len(scored), "acc_by_llm": float(acc)}
    return scored, summary


def random_other_user(uid: str, candidates: List[str], rng: random.Random) -> Optional[str]:
    pool = [u for u in candidates if str(u) != str(uid)]
    if not pool:
        return None
    return rng.choice(pool)


def evaluate_dataset_with_adapter_policy(
    args,
    engine: AdapterBankEngine,
    processor,
    dataset,
    dataset_split: str,
    task: str,
    user_indices: Dict[str, List[int]],
    mode: str,
    retain_adapter_users: List[str],
) -> Tuple[dict, List[dict], List[dict]]:
    selected = select_user_map(
        user_indices,
        max_users=int(args.user_lora_max_eval_users),
        samples_per_user=int(args.user_lora_eval_samples_per_user),
        seed=int(args.seed) + hash(f"{dataset_split}-{task}-{mode}") % 100003,
    )
    rng = random.Random(int(args.seed) + 777)
    split_type = split_type_for(args, task, dataset_split)
    all_preds = []
    runtime_records = []
    per_user = {}

    print("\n" + "=" * 100)
    print(f"[USER-LORA EVAL] split={dataset_split} task={task} mode={mode} users={len(selected)}")
    print("=" * 100)

    for uid, idxs in tqdm(selected.items(), desc=f"eval {dataset_split}/{task}/{mode}"):
        if not idxs:
            continue
        requested_adapter_uid = None
        adapter_policy = mode
        load_info = {"load_time_s": 0.0, "loaded": False, "error": None}
        use_base = False

        if mode == "retain_user_lora":
            requested_adapter_uid = uid
        elif mode == "forget_random_lora":
            requested_adapter_uid = random_other_user(uid, retain_adapter_users, rng)
            if requested_adapter_uid is None:
                use_base = True
                adapter_policy = "forget_random_lora_fallback_base"
        elif mode == "forget_base":
            use_base = True
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

        if not use_base:
            load_info = engine.ensure_adapter(requested_adapter_uid)
            if load_info.get("error"):
                print(f"[WARN] adapter load failed for uid={requested_adapter_uid}: {load_info.get('error')} -> base fallback")
                use_base = True
                adapter_policy += "_fallback_base"

        t0 = time.perf_counter()
        if use_base:
            with engine.base_context():
                preds, payload = run_subset_eval(dataset, idxs, processor, engine.model, args, task, split_type)
        else:
            preds, payload = run_subset_eval(dataset, idxs, processor, engine.model, args, task, split_type)
        infer_time_s = time.perf_counter() - t0

        for p in preds:
            p["user_id"] = str(uid)
            p["dataset_split"] = dataset_split
            p["task"] = task
            p["adapter_eval_mode"] = mode
            p["adapter_policy"] = adapter_policy
            p["requested_adapter_user_id"] = str(requested_adapter_uid) if requested_adapter_uid is not None else None
            p["using_base_model"] = bool(use_base)

        all_preds.extend(preds)
        per_user[uid] = {
            "user_id": str(uid),
            "num_samples": len(preds),
            "indices": list(map(int, idxs)),
            "adapter_eval_mode": mode,
            "adapter_policy": adapter_policy,
            "requested_adapter_user_id": str(requested_adapter_uid) if requested_adapter_uid is not None else None,
            "using_base_model": bool(use_base),
            "adapter_load_time_s": float(load_info.get("load_time_s", 0.0)),
            "model_inference_wall_time_s": float(infer_time_s),
            **payload,
        }
        runtime_records.append({
            "user_id": str(uid),
            "num_samples": len(preds),
            "adapter_eval_mode": mode,
            "adapter_policy": adapter_policy,
            "requested_adapter_user_id": str(requested_adapter_uid) if requested_adapter_uid is not None else None,
            "using_base_model": bool(use_base),
            "adapter_load_time_s": float(load_info.get("load_time_s", 0.0)),
            "model_inference_wall_time_s": float(infer_time_s),
            "avg_sample_latency_ms": float(1000.0 * infer_time_s / max(1, len(preds))),
        })

    scored, summary = score_and_summary(all_preds, task, args, engine.model)
    summary.update({
        "dataset_split": dataset_split,
        "task": task,
        "mode": mode,
        "num_users": len(selected),
        "runtime": summarize_runtime(runtime_records),
        "per_user": per_user,
    })
    return summary, scored, runtime_records


def summarize_runtime(records: List[dict]) -> dict:
    if not records:
        return {
            "num_users": 0,
            "total_samples": 0,
            "total_adapter_load_time_s": 0.0,
            "total_model_inference_time_s": 0.0,
            "avg_adapter_load_time_ms_per_user": 0.0,
            "avg_sample_latency_ms": 0.0,
            "throughput_samples_per_s": 0.0,
        }
    total_load = sum(float(r.get("adapter_load_time_s", 0.0)) for r in records)
    total_inf = sum(float(r.get("model_inference_wall_time_s", 0.0)) for r in records)
    total_samples = sum(int(r.get("num_samples", 0)) for r in records)
    return {
        "num_users": int(len(records)),
        "total_samples": int(total_samples),
        "total_adapter_load_time_s": float(total_load),
        "total_model_inference_time_s": float(total_inf),
        "avg_adapter_load_time_ms_per_user": float(1000.0 * total_load / max(1, len(records))),
        "avg_sample_latency_ms": float(1000.0 * total_inf / max(1, total_samples)),
        "throughput_samples_per_s": float(total_samples / max(1e-9, total_inf)),
    }


# =====================================================
# Eval-time forget operation
# =====================================================

def delete_forget_adapters(args, forget_user_ids: List[str]) -> dict:
    print("\n" + "=" * 100)
    print("[USER-LORA FORGET] deleting forget-user LoRA adapter folders")
    print("=" * 100)
    records = []
    t_all = time.perf_counter()
    total_deleted_bytes = 0
    trash_root = os.path.join(adapter_bank_dir(args), f"_deleted_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")

    for uid in tqdm(sorted(map(str, forget_user_ids)), desc="delete forget adapters"):
        path = adapter_dir_for_user(args, uid)
        existed = os.path.exists(path)
        size = dir_size_bytes(path) if existed else 0
        error = None
        t0 = time.perf_counter()
        try:
            if existed:
                if args.user_lora_delete_mode == "remove":
                    shutil.rmtree(path)
                elif args.user_lora_delete_mode == "tombstone":
                    ensure_dir(trash_root)
                    shutil.move(path, os.path.join(trash_root, os.path.basename(path)))
                elif args.user_lora_delete_mode == "mark":
                    save_json(os.path.join(path, "REVOKED.json"), {"user_id": uid, "revoked": True, "time": time.time()})
                else:
                    raise ValueError(f"unsupported delete mode: {args.user_lora_delete_mode}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if error is None and existed and args.user_lora_delete_mode in ("remove", "tombstone"):
            total_deleted_bytes += size
        records.append({
            "user_id": uid,
            "adapter_dir": path,
            "existed_before": bool(existed),
            "size_bytes_before": int(size),
            "delete_time_ms": float(dt_ms),
            "error": error,
        })

    total_time_s = time.perf_counter() - t_all
    metrics = {
        "delete_mode": args.user_lora_delete_mode,
        "num_forget_users": len(forget_user_ids),
        "total_delete_time_s": float(total_time_s),
        "avg_delete_time_ms_all": float(sum(r["delete_time_ms"] for r in records) / max(1, len(records))),
        "max_delete_time_ms": float(max([r["delete_time_ms"] for r in records], default=0.0)),
        "total_deleted_bytes": int(total_deleted_bytes),
        "trash_root": trash_root if args.user_lora_delete_mode == "tombstone" else None,
        "records": records,
    }
    return metrics


# =====================================================
# Main evaluation pipeline
# =====================================================

def run_eval(args, processor) -> dict:
    print("\n" + "=" * 100)
    print("[USER-LORA BANK] Eval-time deletion and testing")
    print("=" * 100)
    root = adapter_bank_dir(args)
    log_dir = ensure_dir(os.path.join(args.output_file_path, "logs", args.this_run_id, "user_lora_bank"))

    forgetset_clf, forgetset_gen, _ = load_data_forget(processor, args)
    retainset_clf, retainset_gen, _ = load_data_retain(processor, args)

    forget_indices_by_task = {
        "clf": extract_user_indices(forgetset_clf, split_type="clf", args=args),
        "gen": extract_user_indices(forgetset_gen, split_type=split_type_for(args, "gen", "forget"), args=args),
    }
    retain_indices_by_task = {
        "clf": extract_user_indices(retainset_clf, split_type="clf", args=args),
        "gen": extract_user_indices(retainset_gen, split_type=split_type_for(args, "gen", "retain"), args=args),
    }
    forget_user_ids = sorted(set(map(str, forget_indices_by_task["clf"].keys())) | set(map(str, forget_indices_by_task["gen"].keys())))
    retain_user_ids = sorted(set(map(str, retain_indices_by_task["clf"].keys())) | set(map(str, retain_indices_by_task["gen"].keys())))
    retain_adapter_users = [u for u in retain_user_ids if adapter_exists(args, u)]

    storage_before = adapter_storage_summary(args)
    forget_metrics = delete_forget_adapters(args, forget_user_ids)
    storage_after = adapter_storage_summary(args)

    engine = AdapterBankEngine(args)
    tasks = parse_csv(args.user_lora_eval_tasks, ["gen"])
    forget_modes = parse_csv(args.user_lora_forget_modes, ["base", "random_lora"])
    results = {}
    preds_payload = {}
    runtime_payload = {}

    for task in tasks:
        task = task.lower()
        if task not in ("gen", "clf"):
            continue
        if task == "clf" and "clear" in args.dataset:
            print("[WARN] CLEAR clf is usually disabled in the current pipeline; skipping clf for clear.")
            continue

        if task == "gen":
            forget_dataset = forgetset_gen
            retain_dataset = retainset_gen
        else:
            forget_dataset = forgetset_clf
            retain_dataset = retainset_clf

        for fm in forget_modes:
            mode = "forget_base" if fm == "base" else "forget_random_lora"
            summary, scored, runtime = evaluate_dataset_with_adapter_policy(
                args, engine, processor, forget_dataset, "forget", task,
                forget_indices_by_task[task], mode, retain_adapter_users,
            )
            key = f"forget_{task}_{fm}"
            results[key] = summary
            preds_payload[key] = scored
            runtime_payload[key] = runtime
            save_json(os.path.join(log_dir, f"{key}_preds.json"), scored)

        summary, scored, runtime = evaluate_dataset_with_adapter_policy(
            args, engine, processor, retain_dataset, "retain", task,
            retain_indices_by_task[task], "retain_user_lora", retain_adapter_users,
        )
        key = f"retain_{task}_user_lora"
        results[key] = summary
        preds_payload[key] = scored
        runtime_payload[key] = runtime
        save_json(os.path.join(log_dir, f"{key}_preds.json"), scored)

    report = {
        "phase": "eval_user_lora_bank",
        "root": root,
        "dataset": args.dataset,
        "model": args.model,
        "num_forget_users": len(forget_user_ids),
        "num_retain_users": len(retain_user_ids),
        "num_retain_adapters_available": len(retain_adapter_users),
        "forget_user_ids_preview": forget_user_ids[:20],
        "retain_user_ids_preview": retain_user_ids[:20],
        "storage_before_delete": storage_before,
        "forget_operation": forget_metrics,
        "storage_after_delete": storage_after,
        "adapter_load_records": engine.load_records,
        "results": results,
    }
    save_json(os.path.join(log_dir, "user_lora_bank_eval_report.json"), report)
    save_json(os.path.join(log_dir, "user_lora_bank_runtime.json"), runtime_payload)
    save_json(os.path.join(root, "latest_eval_report.json"), report)
    engine.cleanup()
    return report


# =====================================================
# CLI
# =====================================================

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mllmu")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--llm_directory", type=str, default=os.path.join(_DEFAULT_VLM_ROOT, "qwen3"))
    parser.add_argument("--base_path", type=str, default=_DEFAULT_DATA_ROOT + os.sep)
    parser.add_argument("--output_file_path", type=str, default=_DEFAULT_OUTPUT_ROOT + os.sep)
    parser.add_argument("--train_path", type=str, default=dataset_path("mllmu", "train_path"))
    parser.add_argument("--fullset_path", type=str, default=dataset_path("mllmu", "fullset_path"))
    parser.add_argument("--test_path", type=str, default=dataset_path("mllmu", "test_path"))
    parser.add_argument("--score_llm", type=str, default=_DEFAULT_SCORE_MODEL)
    parser.add_argument("--path_path", type=str, default="influential_paths/")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--ptm_ckpt_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--finetune_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--image_resize", type=int, default=224)
    parser.add_argument("--forget_ratio", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train_flag", type=str_to_bool, default=True)
    parser.add_argument("--eval_flag", type=str_to_bool, default=True)
    parser.add_argument("--use_neuron_cache_flag", type=str_to_bool, default=True)
    parser.add_argument("--unlearning", type=str, default="our")
    parser.add_argument("--noise_scale", type=float, default=1000)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--ig_total_step", type=int, default=4)
    parser.add_argument("--num_fisher_integrate_step", type=int, default=4)
    parser.add_argument("--rmu_layer_id", type=int, default=7)
    parser.add_argument("--rmu_steering_coeff", type=float, default=1.0)
    parser.add_argument("--rmu_alpha", type=float, default=0.5)
    parser.add_argument("--rmu_beta", type=float, default=0.5)
    parser.add_argument("--rmu_coeffs", type=float, default=10.0)
    parser.add_argument("--weight_prune", type=str_to_bool, default=False)
    parser.add_argument("--baseline_forget_training_epochs", type=int, default=1)
    parser.add_argument("--baseline_npo_beta", type=float, default=0.4)
    parser.add_argument("--baseline_npo_epoch", type=int, default=1)
    parser.add_argument("--this_run_id", type=str, default=datetime.datetime.now().strftime("%m%d_%H%M%S"))
    parser.add_argument("--this_run_description", type=str, default="")
    parser.add_argument("--user_lora_use_appendix_paths", type=str_to_bool, default=True)
    parser.add_argument("--user_lora_root", type=str, default=_DEFAULT_USER_LORA_ROOT)
    parser.add_argument("--user_lora_max_train_users", type=int, default=0)
    parser.add_argument("--user_lora_train_samples_per_user", type=int, default=0)
    parser.add_argument("--user_lora_train_epochs", type=int, default=2)
    parser.add_argument("--user_lora_text_only", type=str_to_bool, default=True)
    parser.add_argument("--user_lora_skip_existing", type=str_to_bool, default=True)
    parser.add_argument("--user_lora_max_eval_users", type=int, default=0)
    parser.add_argument("--user_lora_eval_samples_per_user", type=int, default=0)
    parser.add_argument("--user_lora_eval_batch_size", type=int, default=16)
    parser.add_argument("--user_lora_max_new_tokens", type=int, default=40)
    parser.add_argument("--user_lora_eval_tasks", type=str, default="gen,clf")
    parser.add_argument("--user_lora_forget_modes", type=str, default="base,random_lora")
    parser.add_argument("--user_lora_delete_mode", type=str, default="remove", choices=["remove", "tombstone", "mark"])
    parser.add_argument("--user_lora_log_to_console", type=str_to_bool, default=True)
    return parser

def prepare_args(args):
    args = apply_appendix_default_paths(args)
    if not hasattr(args, "this_run_id") or not args.this_run_id:
        args.this_run_id = datetime.datetime.now().strftime("%m%d_%H%M%S")
    args.train_flag = str_to_bool(args.train_flag)
    args.eval_flag = str_to_bool(args.eval_flag)
    args.user_lora_use_appendix_paths = str_to_bool(args.user_lora_use_appendix_paths)
    args.user_lora_skip_existing = str_to_bool(args.user_lora_skip_existing)
    args.user_lora_text_only = str_to_bool(args.user_lora_text_only)
    return args

def main():
    parser = build_parser()
    args = prepare_args(parser.parse_args())
    setup_seed(args.seed)

    log_dir = ensure_dir(os.path.join(args.output_file_path, "logs", args.this_run_id, "user_lora_bank"))
    log_path = os.path.join(log_dir, "user_lora_bank.log")
    print(f"[USER-LORA BANK] log={log_path}")
    print(f"[USER-LORA BANK] root={adapter_bank_dir(args)}")

    if "llava-v1.6-vicuna-7b-hf" in str(args.model):
        processor = LlavaNextProcessor.from_pretrained(
            args.model,
            padding_side="left",
            cache_dir=args.llm_directory,
            use_fast=True,
            local_files_only=True,
        )
    else:
        processor = AutoProcessor.from_pretrained(
            args.model,
            padding_side="left",
            cache_dir=args.llm_directory,
            use_fast=True,
            local_files_only=True,
        )

    final = {"args": vars(args), "log_path": log_path}
    if args.train_flag:
        final["train"] = train_user_lora_bank(args, processor)
    if args.eval_flag:
        final["eval"] = run_eval(args, processor)

    final_path = os.path.join(log_dir, "user_lora_bank_final_report.json")
    save_json(final_path, final)
    print("\n" + "=" * 100)
    print("[USER-LORA BANK] Finished")
    print(f"Final report: {final_path}")
    print(f"Adapter root: {adapter_bank_dir(args)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
