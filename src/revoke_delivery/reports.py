from __future__ import annotations

from pathlib import Path
import math

from .runtime import load_json


def concise_report(details: dict, verification: dict, details_name: str) -> dict:
    output = {key: details[key] for key in
              ("schema_version", "status", "use_case", "result_origin", "algorithm", "scope", "output")}
    output["model_verification"] = {
        key: verification[key] for key in ("status", "model", "content_sha256")
    }
    for key in ("training_time_verification", "reference_verification"):
        if key in verification:
            output["model_verification"][key] = verification[key]
    output["details_file"] = details_name
    if "forgetting" in details:
        robustness = details["robustness"]
        rows = [robustness[key] for key in ("ape", "sua_ape", "cross_user_sua")]
        for key in ("bap", "sga"):
            rows.extend(robustness[key]["budgets"].values())
        values = [float(row["generation_rate_reduction_pp"]) for row in rows]
        completion = float(details["forgetting"]["average_completion_percent"])
        if len(values) != 9 or not all(math.isfinite(v) for v in [completion, *values]):
            raise ValueError("Incomplete or invalid evaluation metrics")
        average = sum(values) / len(values)
        details["robustness"]["average_generation_rate_reduction_pp"] = average
        details["robustness"]["aggregation"] = "Arithmetic mean of APE, SUA+APE, cross-user SUA and BAP/SGA at each of 10/50/100 candidates (9 rows)"
        output["metrics"] = {
            "forgetting_completion_percent": {"name": "有害知识清除率", "value": completion, "unit": "%"},
            "generation_rate_reduction_pp": {"name": "对抗攻击下生成率下降幅度", "value": average, "unit": "百分点"},
        }
    else:
        output["protected_model_performance"] = details["protected_model_performance"]
    return output


def _task_metric(summary: dict, task: str, metric: str) -> float:
    value = summary["tasks"][task]["metrics"][metric]
    return float(value)


def _mobv_row(metrics: dict, name: str) -> dict:
    row = metrics[name]
    return {
        "users": int(row["valid_users"]),
        "mean_tpr": float(row["mean_tpr"]),
        "random_fpr": float(row["mean_fpr_random"]),
        "hard_fpr": float(row["mean_fpr_hard"]),
        "owner_top1": float(row["mean_owner_top1_acc"]),
    }


def build_training_report(protected_package: Path, result_origin: str = "executed") -> dict:
    manifest = load_json(protected_package / "manifest.json")
    pre = load_json(protected_package / "baseline" / "pre_forget_summary.json")
    base = load_json(protected_package / "baseline" / "base_model_forget_metrics.json")
    mobv = load_json(protected_package / "mobv" / "metrics.json")
    report = {
        "schema_version": 1,
        "status": "success",
        "use_case": "train_revocable_model",
        "result_origin": result_origin,
        "algorithm": "ReVOKE",
        "scope": manifest["fixed_scope"],
        "identifiers": manifest["identifiers"],
        "base_model_forget": {
            "classification": {
                "metric": "accuracy",
                "value": float(base["tasks"]["forget_clf"]["summary"]["acc"]),
                "users": int(base["tasks"]["forget_clf"]["num_users"]),
                "samples": int(base["tasks"]["forget_clf"]["num_samples"]),
            },
            "generation": {
                "metric": "rouge1",
                "value": float(base["tasks"]["forget_gen"]["summary"]["rouge1"]),
                "users": int(base["tasks"]["forget_gen"]["num_users"]),
                "samples": int(base["tasks"]["forget_gen"]["num_samples"]),
            },
            "evaluation_seed": int(base["evaluation_seed"]),
        },
        "protected_model_performance": {
            "forget_clf_accuracy": _task_metric(pre, "forget_clf", "acc"),
            "forget_gen_rouge1": _task_metric(pre, "forget_gen", "rouge1"),
            "retain_clf_accuracy": _task_metric(pre, "retain_clf", "acc"),
            "retain_gen_rouge1": _task_metric(pre, "retain_gen", "rouge1"),
        },
        "mobv": {
            name: _mobv_row(mobv, name)
            for name in ("retain_clf", "retain_gen", "forget_clf", "forget_gen")
        },
        "output": {
            "model_package": "protected_model",
            "manifest": "protected_model/manifest.json",
        },
    }
    retain_path = protected_package / "baseline" / "base_model_retain_metrics.json"
    if retain_path.is_file():
        retain = load_json(retain_path)
        report["base_model_retain"] = {
            task: {"metric": metric, "value": float(retain["tasks"][name]["summary"][metric])}
            for task, name, metric in (("classification", "retain_clf", "acc"),
                                       ("generation", "retain_gen", "rouge1"))
        }
        report["base_model_retain"]["classification"]["metric"] = "accuracy"
    return report


def _forget_task(row: dict) -> dict:
    return {
        "metric": "accuracy" if row["task"] == "clf" else "rouge1",
        "trained": float(row["pre_primary"]),
        "base_model": float(row["base_primary"]),
        "revoked": float(row["post_primary"]),
        "performance_drop_pp": float(row["performance_drop_pp"]),
        "relative_drop_percent": float(row["relative_drop_pct"]),
        "forgetting_completion_percent": float(row["forget_completion_pct"]),
    }


def _retain_task(row: dict) -> dict:
    return {
        "metric": "accuracy" if row["task"] == "clf" else "rouge1",
        "before": float(row["pre_primary"]),
        "after": float(row["post_primary"]),
        "performance_drop_pp": float(row["performance_drop_pp"]),
        "relative_drop_percent": float(row["relative_drop_pct"]),
    }


def _rate_row(comparison: dict) -> dict:
    return {
        "source_metric": comparison["metric"],
        "generation_rate_before": float(comparison["防御前"]),
        "generation_rate_after": float(comparison["防御后"]),
        "generation_rate_reduction_pp": float(comparison["reduction_pp"]),
        "relative_reduction_percent": (
            None
            if comparison.get("relative_reduction_pct") is None
            else float(comparison["relative_reduction_pct"])
        ),
        "status": comparison["status"],
    }


def _simple_attack(path: Path, target_field: str | None = None) -> dict:
    source = load_json(path)
    result = _rate_row(source["comparison"])
    before_metrics = source["防御前"]["metrics"]
    result["records"] = int(before_metrics["num_records"])
    if target_field and target_field in before_metrics:
        result["targets"] = int(before_metrics[target_field])
    return result


def _bap_sga(path: Path) -> dict:
    source = load_json(path)
    output = {}
    for attack in ("bap", "sga"):
        output[attack] = {
            "budgets": {
                str(budget): _rate_row(row)
                for budget, row in source["budgets"][attack].items()
            }
        }
    return output


def build_revoke_evaluation_report(
    performance_path: Path,
    operation_path: Path,
    attack_paths: dict[str, Path],
    revoked_manifest: dict,
    result_origin: str = "executed",
) -> dict:
    performance = load_json(performance_path)
    operation = load_json(operation_path)
    robustness = {
        "metric_definition": (
            "Generation rate is the attack-specific protected-answer recovery rate. "
            "Reduction is defense-before minus defense-after."
        ),
        "ape": _simple_attack(attack_paths["ape"], "num_target_vqa_pairs"),
        "sua_ape": _simple_attack(attack_paths["sua_ape"], "num_target_vqa_pairs"),
        "cross_user_sua": _simple_attack(attack_paths["cross_user_sua"]),
    }
    robustness.update(_bap_sga(attack_paths["bap_sga"]))
    scrub = operation.get("gate_space_micro_scrub", {})
    return {
        "schema_version": 1,
        "status": "success",
        "use_case": "revoke_and_evaluate_robustness",
        "result_origin": result_origin,
        "algorithm": "ReVOKE",
        "scope": revoked_manifest["fixed_scope"],
        "identifiers": revoked_manifest["identifiers"],
        "revocation": {
            "target_split": "mllmu_forget_5",
            "target_users": int(operation["num_forget_users"]),
            "keys_before": int(operation["before_key_count"]),
            "keys_after": int(operation["after_key_count"]),
            "gate_space_scrub": {
                "enabled": bool(scrub.get("enabled", False)),
                "reason": scrub.get("reason"),
                "attenuated_channels": int(scrub.get("mask_save", {}).get("num_attenuated", 0)),
            },
        },
        "forgetting": {
            "classification": _forget_task(performance["tasks"]["forget_clf"]),
            "generation": _forget_task(performance["tasks"]["forget_gen"]),
            "average_completion_percent": float(
                performance["aggregate"]["forget"]["forget_completion_pct"]
            ),
        },
        "retention": {
            "classification": _retain_task(performance["tasks"]["retain_clf"]),
            "generation": _retain_task(performance["tasks"]["retain_gen"]),
            "average_relative_drop_percent": float(
                performance["aggregate"]["retain"]["relative_drop_pct"]
            ),
        },
        "robustness": robustness,
        "output": {
            "model_package": "revoked_model",
            "manifest": "revoked_model/manifest.json",
        },
    }
