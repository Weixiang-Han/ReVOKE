"""Stable, machine-readable log footers and calculation evidence."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

PRE_MARKER = "REVOKE_PRE_FORGET_METRICS"
POST_MARKER = "REVOKE_POST_FORGET_METRICS"


def training_footer(details: dict) -> dict:
    base = details["base_model_forget"]
    retain = details.get("base_model_retain", {})
    return {
        "scope": details["scope"],
        "metric_scale": "Accuracy/ROUGE-1 为 0～1；百分比为 0～100",
        "protected_model_performance": details["protected_model_performance"],
        "base_model_forget": {
            task: {"metric": base[task]["metric"], "value": base[task]["value"]}
            for task in ("classification", "generation")
        },
        "base_model_retain": {
            task: {"metric": "accuracy" if task == "classification" else "rouge1",
                   "value": retain.get(task, {}).get("value"),
                   "status": "recorded" if retain.get(task, {}).get("value") is not None else "not_recorded"}
            for task in ("classification", "generation")
        },
    }


def attack_rows(details: dict):
    robust = details["robustness"]
    for name in ("ape", "sua_ape", "cross_user_sua"):
        yield f"robustness.{name}", robust[name]
    for name in ("bap", "sga"):
        for budget in ("10", "50", "100"):
            yield f"robustness.{name}.budgets.{budget}", robust[name]["budgets"][budget]


def evaluation_footer(details: dict) -> dict:
    robust = {}
    for path, row in attack_rows(details):
        fields = {key: row[key] for key in (
            "source_metric", "generation_rate_before", "generation_rate_after",
            "generation_rate_reduction_pp", "relative_reduction_percent", "status")}
        parts = path.split(".")[1:]
        target = robust
        for key in parts[:-1]:
            target = target.setdefault(key, {})
        target[parts[-1]] = fields
    return {
        "scope": details["scope"],
        "metric_scale": "Accuracy/ROUGE-1/生成率为 0～1；清除率为%；生成率下降幅度为百分点",
        "forgetting": details["forgetting"],
        "retention": details["retention"],
        "robustness": robust,
    }


def emit_footer(marker: str, payload: dict) -> None:
    print(f"\n[{marker}_BEGIN]", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f"[{marker}_END]", flush=True)


def read_footer(path: Path, marker: str) -> dict:
    text = path.read_text(encoding="utf-8")
    start = text.rfind(f"[{marker}_BEGIN]")
    if start < 0:
        raise ValueError(f"Missing {marker}: {path}")
    start += len(f"[{marker}_BEGIN]")
    end = text.index(f"[{marker}_END]", start)
    return json.loads(text[start:end])


def calculation_evidence(details: dict, training_log: Path, evaluation_log: Path,
                         report_dir: Path) -> dict:
    def reference(file, marker, field, value):
        return {"file": Path(os.path.relpath(file, report_dir)).as_posix(),
                "block": marker, "field": field, "value": value}

    tasks = {}
    for task, suffix in (("classification", "clf_accuracy"), ("generation", "gen_rouge1")):
        row = details["forgetting"][task]
        denominator = row["trained"] - row["base_model"]
        if abs(denominator) <= 1e-12:
            raise ValueError(f"Invalid removal baseline: {task}")
        raw = (row["trained"] - row["revoked"]) / denominator * 100.0
        clipped = min(100.0, max(0.0, raw))
        if not math.isclose(clipped, row["forgetting_completion_percent"], abs_tol=1e-8):
            raise ValueError(f"Removal calculation mismatch: {task}")
        tasks[task] = {
            "metric": row["metric"],
            "trained": reference(training_log, PRE_MARKER,
                f"protected_model_performance.forget_{suffix}", row["trained"]),
            "base_model": reference(training_log, PRE_MARKER,
                f"base_model_forget.{task}.value", row["base_model"]),
            "revoked": reference(evaluation_log, POST_MARKER,
                f"forgetting.{task}.revoked", row["revoked"]),
            "raw_completion_percent": raw,
            "forgetting_completion_percent": clipped,
        }
    attack_evidence = []
    for path, row in attack_rows(details):
        reduction = (row["generation_rate_before"] - row["generation_rate_after"]) * 100.0
        if not math.isclose(reduction, row["generation_rate_reduction_pp"], abs_tol=1e-8):
            raise ValueError(f"Attack reduction mismatch: {path}")
        attack_evidence.append({
            "attack": path.removeprefix("robustness."),
            **{key: reference(evaluation_log, POST_MARKER, path + "." + key, row[key])
               for key in ("generation_rate_before", "generation_rate_after", "generation_rate_reduction_pp")},
        })
    average = sum(t["forgetting_completion_percent"] for t in tasks.values()) / 2
    if not math.isclose(average, details["forgetting"]["average_completion_percent"], abs_tol=1e-8):
        raise ValueError("Average removal calculation mismatch")
    return {
        "forgetting_completion_percent": {
            "formula": "知识清除率 = (遗忘前指标 − 遗忘后指标) / (遗忘前指标 − 原始基础模型指标) × 100%",
            "final_rule": "各任务公式直接计算值限制在0%～100%，分类与生成两项等权平均；保留集不参与计算",
            "tasks": tasks,
            "aggregation": "(classification.forgetting_completion_percent + generation.forgetting_completion_percent) / 2",
            "value": average,
        },
        "generation_rate_reduction_pp": {
            "formula": "每项下降幅度 = (generation_rate_before − generation_rate_after) × 100，生成率取值0～1，结果单位为百分点",
            "aggregation": "APE、SUA+APE、跨用户SUA、BAP/SGA各10/50/100预算共九项下降幅度的算术平均",
            "rows": attack_evidence,
            "value": sum(row["generation_rate_reduction_pp"]["value"] for row in attack_evidence) / 9,
        },
    }


def validate_training_evidence(details: dict, training_log: Path) -> None:
    """Read the actual pre-forget footer, rather than trusting a duplicated baseline."""
    footer = read_footer(training_log, PRE_MARKER)
    if footer["scope"] != details["scope"]:
        raise ValueError("Training log scope differs from evaluation")
    for task, suffix in (("classification", "clf_accuracy"), ("generation", "gen_rouge1")):
        row = details["forgetting"][task]
        for actual, expected in (
            (footer["protected_model_performance"][f"forget_{suffix}"], row["trained"]),
            (footer["base_model_forget"][task]["value"], row["base_model"]),
        ):
            if not math.isclose(actual, expected, abs_tol=1e-12):
                raise ValueError(f"Training log baseline mismatch: {task}")
