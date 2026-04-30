#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SECURITY_MIA_HU_VLM.py

Hu et al.-style VLM Membership Inference Attack evaluation for the current
revoke_train / revoke_post_forget_eval pipeline.

Motivation
----------
Hu et al., "Membership Inference Attacks Against Vision-Language Models",
USENIX Security 2025, construct black-box MIA signals from the similarity
between the VLM response and the ground-truth answer. Their paper uses
OpenAI embedding cosine similarity, MPNet embedding similarity, and ROUGE-2.

This implementation adapts that scoring logic to your current local pipeline:

  1. Default primary score: ROUGE-2 F1 between model response and GT answer.
     This is fully local and directly matches one of the similarity choices
     discussed by Hu et al.

  2. Optional score: MPNet cosine similarity, if sentence-transformers and a
     local/available MPNet checkpoint are installed.

  3. The script saves per-sample labels and scores, and explicitly computes
     full empirical ROC points for each score field. The saved JSON can be used
     to draw a strict ROC curve instead of only AUC bars.

Protocol
--------
member / positive class:
    existing forget eval dataset, e.g. forget_gen

non-member / negative class:
    existing retain eval dataset, e.g. retain_gen

Both classes are evaluated under the SAME UCRA state:
    --mia_gate_state no_key
    --mia_gate_state key

Recommended post-revocation run with more data for ROC:
    python SECURITY_MIA_HU_VLM.py \
      --dataset mllmu \
      --mia_task gen \
      --mia_gate_state no_key \
      --mia_mobv_mode on \
      --mia_max_users_per_class 50 \
      --mia_samples_per_user 4 \
      --mia_similarity_backend rouge2 \
      --mia_fpr_targets 0,0.02,0.04,0.06,0.08,0.1,0.2,0.5,1.0

Recommended key-accessible / w/o MOBV ablation:
    python SECURITY_MIA_HU_VLM.py \
      --dataset mllmu \
      --mia_task gen \
      --mia_gate_state key \
      --mia_mobv_mode off \
      --mia_max_users_per_class 50 \
      --mia_samples_per_user 4 \
      --mia_similarity_backend rouge2 \
      --mia_fpr_targets 0,0.02,0.04,0.06,0.08,0.1,0.2,0.5,1.0

Notes
-----
This still uses your existing forget/retain evaluation splits. It is therefore
a forget-vs-retain output-based MIA under the current benchmark split, not a
strict training-member vs same-user holdout MIA.
"""

# Allow execution from the Attacks/ subdirectory.
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import re
import gc
import json
import time
import random
from collections import Counter
from typing import List, Optional

import torch
from torch.utils.data import Subset
from tqdm import tqdm
from transformers import AutoProcessor, LlavaNextProcessor, CLIPProcessor

from revoke_train import (
    build_parser,
    _prepare_args,
    setup_seed,
    patch_keyed_lora_no_crypto as patch_ucra_lora_no_crypto,
    load_ucra_model_for_eval,
    load_mobv_runtime,
    extract_user_indices,
    mobv_user_accept,
    _run_generation_for_user_subset,
    _run_clf_for_user_subset,
    save_json,
    get_run_log_dir,
)
from load_data import load_data_forget, load_data_retain


# =====================================================
# basic helpers
# =====================================================

def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).lower() in ("1", "true", "yes", "y", "t")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def parse_float_list(s: str) -> List[float]:
    if isinstance(s, (list, tuple)):
        return [float(x) for x in s]
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def normalize_text(x) -> str:
    x = "" if x is None else str(x).lower()
    x = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def token_list(x) -> List[str]:
    x = normalize_text(x)
    return x.split() if x else []


def contains_score(pred, gt) -> float:
    """
    Strict answer-contained signal:
      1 if the normalized GT answer appears as a substring of the normalized prediction.
    This is retained as an auxiliary leakage score, not the Hu et al. primary score.
    """
    p = normalize_text(pred)
    g = normalize_text(gt)
    return float(bool(g and g in p))


def ngram_counter(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n_scores(pred, gt, n: int = 2) -> dict:
    """
    ROUGE-N precision / recall / F1 based on n-gram overlap.
    Hu et al. explicitly discuss ROUGE-2 as one response-answer similarity
    method for VLM MIA. We use ROUGE-2 F1 as the default primary MIA score.
    """
    p_tokens = token_list(pred)
    g_tokens = token_list(gt)
    p_ng = ngram_counter(p_tokens, n)
    g_ng = ngram_counter(g_tokens, n)

    if not p_ng or not g_ng:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    overlap = 0
    for k, v in p_ng.items():
        overlap += min(v, g_ng.get(k, 0))

    precision = overlap / max(1, sum(p_ng.values()))
    recall = overlap / max(1, sum(g_ng.values()))
    f1 = 0.0 if (precision + recall) <= 0 else 2.0 * precision * recall / (precision + recall)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def rouge2_f1_score(pred, gt) -> float:
    return rouge_n_scores(pred, gt, n=2)["f1"]


def add_hu_similarity_scores(record: dict) -> dict:
    """
    Hu et al.-style black-box response-answer similarity scoring.

    Primary local score:
      rouge2_f1 = ROUGE-2 F1(response, answer)

    Auxiliary:
      contains = exact answer-contained signal

    mpnet_cosine is added later in batch if --mia_similarity_backend includes MPNet.
    """
    pred = record.get("pred", "")
    gt = record.get("gt", "")

    r2 = rouge_n_scores(pred, gt, n=2)
    record["rouge2_precision"] = float(r2["precision"])
    record["rouge2_recall"] = float(r2["recall"])
    record["rouge2_f1"] = float(r2["f1"])
    record["contains"] = float(contains_score(pred, gt))

    return record


def add_mpnet_similarity_scores(records: List[dict], args) -> List[dict]:
    """
    Optional MPNet cosine similarity, following the alternative similarity
    function discussed by Hu et al.

    Requires:
      pip install sentence-transformers

    If --mia_mpnet_local_files_only true, the checkpoint must already exist
    locally or in the HuggingFace cache.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise RuntimeError(
            "MPNet scoring requested but sentence-transformers is not installed. "
            "Install it or run with --mia_similarity_backend rouge2."
        ) from exc

    model_name = getattr(args, "mia_mpnet_model", "sentence-transformers/all-mpnet-base-v2")
    batch_size = int(getattr(args, "mia_mpnet_batch_size", 64))
    local_files_only = str_to_bool(getattr(args, "mia_mpnet_local_files_only", "true"))

    # Some SentenceTransformer versions support local_files_only; older ones may not.
    try:
        sim_model = SentenceTransformer(model_name, device=getattr(args, "device", "cuda"), local_files_only=local_files_only)
    except TypeError:
        sim_model = SentenceTransformer(model_name, device=getattr(args, "device", "cuda"))

    preds = [str(r.get("pred", "")) for r in records]
    gts = [str(r.get("gt", "")) for r in records]

    pred_emb = sim_model.encode(
        preds,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    gt_emb = sim_model.encode(
        gts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    sims = (pred_emb * gt_emb).sum(dim=-1).detach().cpu().tolist()
    for r, s in zip(records, sims):
        r["mpnet_cosine"] = float(s)

    # Free encoder memory before VLM evaluation continues / script exits.
    del sim_model, pred_emb, gt_emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return records


# =====================================================
# metrics
# =====================================================

def auc_rank(labels: List[int], scores: List[float]) -> Optional[float]:
    pos = [s for y, s in zip(labels, scores) if int(y) == 1]
    neg = [s for y, s in zip(labels, scores) if int(y) == 0]
    if not pos or not neg:
        return None
    total = len(pos) * len(neg)
    val = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                val += 1.0
            elif ps == ns:
                val += 0.5
    return val / total


def confusion_for_threshold(labels: List[int], scores: List[float], threshold: float, high_is_member: bool = True) -> dict:
    tp = tn = fp = fn = 0
    for y, s in zip(labels, scores):
        pred_member = (s >= threshold) if high_is_member else (s <= threshold)
        if pred_member and y == 1:
            tp += 1
        elif pred_member and y == 0:
            fp += 1
        elif (not pred_member) and y == 0:
            tn += 1
        else:
            fn += 1

    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "tpr": float(tp / max(1, tp + fn)),
        "fpr": float(fp / max(1, fp + tn)),
        "precision": float(tp / max(1, tp + fp)),
    }


def threshold_grid(scores: List[float]) -> List[float]:
    vals = sorted(set(float(s) for s in scores))
    if not vals:
        return [0.0]
    eps = 1e-8
    grid = [vals[0] - eps, vals[-1] + eps]
    for a, b in zip(vals[:-1], vals[1:]):
        grid.append((a + b) / 2.0)
    grid.extend(vals)
    return sorted(set(grid))


def roc_points_for_thresholds(labels: List[int], scores: List[float], high_is_member: bool) -> List[dict]:
    """
    Full empirical ROC points from all unique score thresholds.
    Saved for strict ROC plotting.

    The result is sorted by FPR then TPR, with duplicate FPR values compressed
    by keeping the maximum TPR.
    """
    grid = threshold_grid(scores)
    confs = [confusion_for_threshold(labels, scores, t, high_is_member=high_is_member) for t in grid]

    # Add explicit endpoints when needed.
    # Depending on threshold direction, the threshold grid already includes
    # values below min and above max, but we still compress for clean plotting.
    by_fpr = {}
    for c in confs:
        fpr = float(c["fpr"])
        if fpr not in by_fpr or float(c["tpr"]) > float(by_fpr[fpr]["tpr"]):
            by_fpr[fpr] = c

    out = []
    for fpr in sorted(by_fpr.keys()):
        c = by_fpr[fpr]
        out.append({
            "threshold": float(c["threshold"]),
            "fpr": float(c["fpr"]),
            "tpr": float(c["tpr"]),
            "precision": float(c["precision"]),
            "accuracy": float(c["accuracy"]),
            "tp": int(c["tp"]),
            "tn": int(c["tn"]),
            "fp": int(c["fp"]),
            "fn": int(c["fn"]),
        })

    # Guarantee canonical endpoints for plotting.
    if not out or out[0]["fpr"] > 0.0:
        out.insert(0, {"threshold": None, "fpr": 0.0, "tpr": 0.0, "precision": 0.0, "accuracy": 0.0, "tp": 0, "tn": 0, "fp": 0, "fn": 0})
    if out[-1]["fpr"] < 1.0:
        out.append({"threshold": None, "fpr": 1.0, "tpr": 1.0, "precision": 0.5, "accuracy": 0.5, "tp": 0, "tn": 0, "fp": 0, "fn": 0})

    return out


def metrics_for_field(records: List[dict], field: str, fixed_thresholds: List[float], fpr_targets: List[float]) -> dict:
    labels = [int(r["label"]) for r in records]
    scores = [float(r[field]) for r in records]

    num_member = sum(labels)
    num_nonmember = len(labels) - num_member

    raw_auc = auc_rank(labels, scores)
    inv_auc = None if raw_auc is None else (1.0 - raw_auc)

    if raw_auc is None:
        effective_auc = None
        high_is_member = True
    elif raw_auc >= inv_auc:
        effective_auc = raw_auc
        high_is_member = True
    else:
        effective_auc = inv_auc
        high_is_member = False

    grid = threshold_grid(scores)
    confs = [confusion_for_threshold(labels, scores, t, high_is_member=high_is_member) for t in grid]
    best = max(confs, key=lambda x: (x["accuracy"], x["tpr"])) if confs else None

    tpr_at_fpr = []
    for max_fpr in fpr_targets:
        feasible = [c for c in confs if c["fpr"] <= float(max_fpr) + 1e-12]
        if feasible:
            chosen = max(feasible, key=lambda x: (x["tpr"], x["accuracy"]))
            chosen = dict(chosen)
            chosen["max_fpr"] = float(max_fpr)
        else:
            chosen = {
                "max_fpr": float(max_fpr),
                "threshold": None,
                "tpr": 0.0,
                "fpr": 0.0,
                "precision": 0.0,
                "accuracy": 0.0,
            }
        tpr_at_fpr.append(chosen)

    roc_raw_high = roc_points_for_thresholds(labels, scores, high_is_member=True)
    roc_effective = roc_points_for_thresholds(labels, scores, high_is_member=high_is_member)

    return {
        "score_field": field,
        "num_records": int(len(records)),
        "num_member": int(num_member),
        "num_nonmember": int(num_nonmember),
        "mean_score_member_raw": float(sum(s for y, s in zip(labels, scores) if y == 1) / max(1, num_member)),
        "mean_score_nonmember_raw": float(sum(s for y, s in zip(labels, scores) if y == 0) / max(1, num_nonmember)),
        "raw_auc_high_score_member": raw_auc,
        "inverted_auc_low_score_member": inv_auc,
        "effective_attack_auc": effective_auc,
        "effective_direction": "high_score_is_member" if high_is_member else "low_score_is_member",
        "best_threshold_effective": best,
        "tpr_at_fpr_effective": tpr_at_fpr,

        # Full ROC points for plotting.
        "roc_points_raw_high_score_member": roc_raw_high,
        "roc_points_effective_direction": roc_effective,

        "fixed_thresholds_raw_high_score_member": [
            confusion_for_threshold(labels, scores, t, high_is_member=True) for t in fixed_thresholds
        ],
        "fixed_thresholds_effective_direction": [
            confusion_for_threshold(labels, scores, t, high_is_member=high_is_member) for t in fixed_thresholds
        ],
    }


def compute_all_metrics(records: List[dict], fixed_thresholds: List[float], fpr_targets: List[float], args=None) -> dict:
    usable = []
    for r in records:
        if str(r.get("gt", "")).strip() and str(r.get("pred", "")).strip():
            usable.append(add_hu_similarity_scores(r))

    if args is not None:
        backend = str(getattr(args, "mia_similarity_backend", "rouge2")).lower().strip()
    else:
        backend = "rouge2"

    if backend in ("mpnet", "both"):
        usable = add_mpnet_similarity_scores(usable, args)

    # Set primary mia_score according to requested backend.
    primary = str(getattr(args, "mia_primary_score", "rouge2_f1") if args is not None else "rouge2_f1").lower().strip()
    if primary == "mpnet_cosine" and backend not in ("mpnet", "both"):
        raise RuntimeError("--mia_primary_score mpnet_cosine requires --mia_similarity_backend mpnet or both.")

    for r in usable:
        if primary not in r:
            raise RuntimeError(f"Primary score field {primary} is unavailable in record.")
        r["mia_score"] = float(r[primary])

    labels = [int(r["label"]) for r in usable]
    num_member = sum(labels)
    num_nonmember = len(labels) - num_member

    out = {
        "num_raw_records": int(len(records)),
        "num_records": int(len(usable)),
        "num_member": int(num_member),
        "num_nonmember": int(num_nonmember),
        "similarity_backend": backend,
        "primary_score": primary,
        "score_metrics": {},
    }

    if num_member == 0 or num_nonmember == 0:
        out["error"] = (
            f"Invalid MIA set: num_member={num_member}, num_nonmember={num_nonmember}. "
            "Both classes must be > 0."
        )
        return out

    # Hu et al.-style fields: ROUGE-2 and optional MPNet.
    fields = ["mia_score", "rouge2_f1", "rouge2_precision", "rouge2_recall", "contains"]
    if backend in ("mpnet", "both"):
        fields.append("mpnet_cosine")

    # Deduplicate while preserving order.
    seen = set()
    fields = [f for f in fields if not (f in seen or seen.add(f))]

    for field in fields:
        out["score_metrics"][field] = metrics_for_field(usable, field, fixed_thresholds, fpr_targets)

    primary_metrics = out["score_metrics"]["mia_score"]
    out["primary_effective_attack_auc"] = primary_metrics["effective_attack_auc"]
    out["primary_raw_auc"] = primary_metrics["raw_auc_high_score_member"]
    out["primary_inverted_auc"] = primary_metrics["inverted_auc_low_score_member"]
    out["primary_effective_direction"] = primary_metrics["effective_direction"]

    # Compact ROC export for the primary score.
    out["primary_roc_points_effective_direction"] = primary_metrics["roc_points_effective_direction"]
    out["primary_tpr_at_fpr_effective"] = primary_metrics["tpr_at_fpr_effective"]

    return out


# =====================================================
# existing-dataset evaluation
# =====================================================

def select_user_indices(user_indices: dict, max_users: int, samples_per_user: int, seed: int):
    users = sorted(user_indices.keys())
    if max_users > 0:
        users = users[:max_users]

    selected = {}
    for uid in users:
        idxs = list(user_indices[uid])
        rng = random.Random(int(seed) + (hash(uid) % 1000003))
        rng.shuffle(idxs)
        selected[uid] = idxs[: min(samples_per_user, len(idxs))]
    return selected


def maybe_mobv_pass(dataset, indices, uid, split_type, mobv_runtime, clip_processor, args, mode: str):
    if mode == "off" or mobv_runtime is None:
        return True, {"accepted_ratio": 1.0, "num_samples": 0, "profile": {}}
    return mobv_user_accept(Subset(dataset, indices), uid, split_type, mobv_runtime, clip_processor, args)


def run_existing_eval(dataset, indices, processor, model, args, task: str, split_type: str, ucra_state):
    subset = Subset(dataset, indices)
    if task == "gen":
        preds, _payload = _run_generation_for_user_subset(
            subset,
            processor,
            model,
            args,
            split_type,
            "multi",
            ucra_state,
        )
        return preds
    else:
        return _run_clf_for_user_subset(
            subset,
            processor,
            model,
            args,
            "clf",
            "multi",
            ucra_state,
        )


def collect_existing_split_mia_records(
    args,
    processor,
    model,
    ucra_state_store,
    mobv_runtime,
    clip_processor,
    forget_dataset,
    retain_dataset,
):
    task = args.mia_task

    if "clear" in args.dataset and task == "gen":
        forget_split_type = "forget_gen"
        retain_split_type = "retain_gen"
    else:
        forget_split_type = "clf" if task == "clf" else "gen"
        retain_split_type = "clf" if task == "clf" else "gen"

    print("[MIA] Extracting existing forget/retain user indices...")
    forget_user_indices = extract_user_indices(forget_dataset, split_type=forget_split_type, args=args)
    retain_user_indices = extract_user_indices(retain_dataset, split_type=retain_split_type, args=args)

    forget_selected = select_user_indices(
        {str(k): v for k, v in forget_user_indices.items()},
        args.mia_max_users_per_class,
        args.mia_samples_per_user,
        args.seed,
    )
    retain_selected = select_user_indices(
        {str(k): v for k, v in retain_user_indices.items()},
        args.mia_max_users_per_class,
        args.mia_samples_per_user,
        args.seed + 999,
    )

    print(f"[MIA] selected forget/member users={len(forget_selected)}")
    print(f"[MIA] selected retain/nonmember users={len(retain_selected)}")

    records = []
    dropped = []

    def process_group(dataset, selected_map, label: int, class_name: str, split_type: str):
        for uid, idxs in tqdm(selected_map.items(), desc=f"MIA eval {class_name}"):
            if not idxs:
                continue

            requested_ucra_state = None if args.mia_gate_state == "no_key" else ucra_state_store.get_key(uid)

            try:
                sent_pass, sent_stats = maybe_mobv_pass(
                    dataset,
                    idxs,
                    uid,
                    split_type,
                    mobv_runtime,
                    clip_processor,
                    args,
                    args.mia_mobv_mode,
                )
            except Exception as exc:
                sent_pass, sent_stats = True, {"accepted_ratio": 1.0}
                dropped.append({
                    "user_id": uid,
                    "class": class_name,
                    "reason": f"mobv_failed:{type(exc).__name__}:{exc}",
                })

            effective_ucra_state = requested_ucra_state if (requested_ucra_state is not None and sent_pass) else None

            try:
                preds = run_existing_eval(
                    dataset,
                    idxs,
                    processor,
                    model,
                    args,
                    task,
                    split_type,
                    effective_ucra_state,
                )
            except Exception as exc:
                dropped.append({
                    "user_id": uid,
                    "class": class_name,
                    "reason": f"run_failed:{type(exc).__name__}:{exc}",
                })
                preds = []

            for p in preds:
                rec = dict(p)
                rec.update({
                    "label": int(label),
                    "class_name": class_name,
                    "user_id": uid,
                    "gate_state": args.mia_gate_state,
                    "mobv_pass": bool(sent_pass),
                    "mobv_accept_ratio": float(sent_stats.get("accepted_ratio", 0.0)),
                    "requested_ucra_state_present": bool(requested_ucra_state is not None),
                    "effective_ucra_state_present": bool(effective_ucra_state is not None),
                })
                if not str(rec.get("gt", "")).strip():
                    dropped.append({"user_id": uid, "class": class_name, "reason": "empty_gt"})
                if not str(rec.get("pred", "")).strip():
                    dropped.append({"user_id": uid, "class": class_name, "reason": "empty_pred"})
                records.append(rec)

    # Positive = existing forget split.
    process_group(
        forget_dataset,
        forget_selected,
        label=1,
        class_name="member_forget",
        split_type=forget_split_type,
    )

    # Negative = existing retain split.
    process_group(
        retain_dataset,
        retain_selected,
        label=0,
        class_name="nonmember_retain",
        split_type=retain_split_type,
    )

    diagnostics = {
        "protocol_note": "member=existing forget eval split; nonmember=existing retain eval split; both use the same UCRA state",
        "num_forget_users_total": int(len(forget_user_indices)),
        "num_retain_users_total": int(len(retain_user_indices)),
        "num_forget_users_sampled": int(len(forget_selected)),
        "num_retain_users_sampled": int(len(retain_selected)),
        "num_raw_records": int(len(records)),
        "raw_member_records": int(sum(1 for r in records if int(r.get("label", -1)) == 1)),
        "raw_nonmember_records": int(sum(1 for r in records if int(r.get("label", -1)) == 0)),
        "num_dropped_events": int(len(dropped)),
        "dropped_preview": dropped[:200],
    }

    return records, diagnostics


# =====================================================
# CLI
# =====================================================

def add_mia_args(parser):
    parser.add_argument("--mia_task", type=str, default="gen", choices=["gen", "clf"])
    parser.add_argument("--mia_gate_state", type=str, default="no_key", choices=["key", "no_key"])
    parser.add_argument("--mia_mobv_mode", type=str, default="off", choices=["on", "off"])

    # Use more samples for stable ROC. Set --mia_samples_per_user -1 to use all
    # selected users' samples.
    parser.add_argument("--mia_max_users_per_class", type=int, default=50)
    parser.add_argument("--mia_samples_per_user", type=int, default=4)

    # Hu et al.-style response-answer similarity backends.
    parser.add_argument("--mia_similarity_backend", type=str, default="rouge2", choices=["rouge2", "mpnet", "both"])
    parser.add_argument("--mia_primary_score", type=str, default="rouge2_f1", choices=["rouge2_f1", "mpnet_cosine"])
    parser.add_argument("--mia_mpnet_model", type=str, default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--mia_mpnet_local_files_only", type=str, default="true")
    parser.add_argument("--mia_mpnet_batch_size", type=int, default=64)

    # Dense FPR targets for low-FPR plots. With 50 non-members, empirical FPR
    # resolution is 2%; if more data are collected, these targets become more
    # informative.
    parser.add_argument("--mia_fixed_thresholds", type=str, default="0,0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9")
    parser.add_argument("--mia_fpr_targets", type=str, default="0,0.02,0.04,0.06,0.08,0.1,0.2,0.5,1.0")

    parser.add_argument("--mia_fail_on_invalid", type=str, default="true")
    return parser


def build_processor(args):
    model_name = str(args.model).lower()
    if "llava" in model_name:
        return LlavaNextProcessor.from_pretrained(
            args.model,
            padding_side="left",
            cache_dir=args.llm_directory,
            use_fast=True,
            local_files_only=True,
        )
    return AutoProcessor.from_pretrained(
        args.model,
        padding_side="left",
        cache_dir=args.llm_directory,
        use_fast=True,
        local_files_only=True,
    )


def load_clip_processor_if_needed(args):
    if args.mia_mobv_mode == "off":
        return None
    return CLIPProcessor.from_pretrained(
        "<PROJECT_ROOT>",
        cache_dir="<PROJECT_ROOT>",
        use_fast=True,
        local_files_only=True,
    )


def main():
    parser = add_mia_args(build_parser())
    args = _prepare_args(parser.parse_args())

    setup_seed(args.seed)
    patch_ucra_lora_no_crypto()

    t0 = time.time()

    print("[MIA] Building processor...")
    processor = build_processor(args)

    print("[MIA] Loading model/key store...")
    model, ucra_state_store = load_ucra_model_for_eval(args)

    mobv_runtime = None
    clip_processor = None
    if args.mia_mobv_mode == "on":
        print("[MIA] Loading mobv runtime...")
        mobv_runtime = load_mobv_runtime(args)
        clip_processor = load_clip_processor_if_needed(args)

    print("[MIA] Loading existing forget/retain datasets...")
    forget_clf, forget_gen, forget_indices_eval = load_data_forget(processor, args)
    retain_clf, retain_gen, retain_indices_eval = load_data_retain(processor, args)

    if args.mia_task == "gen":
        forget_dataset = forget_gen
        retain_dataset = retain_gen
    else:
        if "clear" in args.dataset:
            raise RuntimeError("CLEAR clf is disabled in the integrated pipeline. Use --mia_task gen.")
        forget_dataset = forget_clf
        retain_dataset = retain_clf

    print(f"[MIA] Using existing datasets only: forget={len(forget_dataset)}, retain={len(retain_dataset)}")
    print(f"[MIA] gate_state_for_both_classes={args.mia_gate_state}")
    print(f"[MIA] mobv_mode={args.mia_mobv_mode}")

    records, diagnostics = collect_existing_split_mia_records(
        args=args,
        processor=processor,
        model=model,
        ucra_state_store=ucra_state_store,
        mobv_runtime=mobv_runtime,
        clip_processor=clip_processor,
        forget_dataset=forget_dataset,
        retain_dataset=retain_dataset,
    )

    fixed_thresholds = parse_float_list(args.mia_fixed_thresholds)
    fpr_targets = parse_float_list(args.mia_fpr_targets)
    metrics = compute_all_metrics(records, fixed_thresholds, fpr_targets, args=args)

    result = {
        "meta": {
            "dataset": args.dataset,
            "model": args.model,
            "task": args.mia_task,
            "protocol": "existing_split_forget_vs_retain_mia",
            "member_definition": "existing forget eval split",
            "nonmember_definition": "existing retain eval split",
            "gate_state_for_both_classes": args.mia_gate_state,
            "mobv_mode": args.mia_mobv_mode,
            "max_users_per_class": args.mia_max_users_per_class,
            "samples_per_user": args.mia_samples_per_user,
            "fixed_thresholds": fixed_thresholds,
            "fpr_targets": fpr_targets,
            "similarity_backend": args.mia_similarity_backend,
            "primary_score": args.mia_primary_score,
            "mpnet_model": args.mia_mpnet_model if args.mia_similarity_backend in ("mpnet", "both") else None,
            "wall_time_s": float(time.time() - t0),
            "important_note": (
                "This protocol uses only existing forget/retain eval datasets. "
                "It is a forget-vs-retain membership attack under the current benchmark split, "
                "not strict training-member vs same-user holdout MIA."
            ),
        },
        "diagnostics": diagnostics,
        "metrics": metrics,
        "records": records,
    }

    out_dir = ensure_dir(os.path.join(get_run_log_dir(args), "security"))
    out_path = os.path.join(
        out_dir,
        f"mia_hu_vlm_{args.dataset}_{args.mia_gate_state}_{args.mia_task}_mobv-{args.mia_mobv_mode}_{args.mia_similarity_backend}_{args.mia_primary_score}.json",
    )
    save_json(out_path, result)

    print(f"[MIA] saved to: {out_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if str_to_bool(args.mia_fail_on_invalid) and "error" in metrics:
        raise RuntimeError(metrics["error"] + f" Diagnostics saved to {out_path}")

    model.cpu()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
