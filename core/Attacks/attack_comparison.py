"""Shared MOBV before/after orchestration and concise attack reporting."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


APPLICATION_BEFORE = "防御前"
APPLICATION_AFTER = "防御后"


def _remove_cli_options(argv: Iterable[str], option_names: Iterable[str]):
    names = set(option_names)
    argv = list(argv)
    result = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        matched = next((name for name in names if arg == name or arg.startswith(name + "=")), None)
        if matched is None:
            result.append(arg)
            index += 1
            continue
        if arg == matched and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            index += 2
        else:
            index += 1
    return result


def run_ablation_children(
    script_path: str,
    mode_flag: str,
    output_flag: str,
    before_output_value: str,
    after_output_value: str,
    before_result_path: str,
    after_result_path: str,
    log_prefix: str,
    extra_removed_flags=(),
) -> Dict[str, dict]:
    """Run the unchanged single-mode attack twice with identical arguments."""
    base_argv = _remove_cli_options(
        sys.argv[1:],
        (mode_flag, output_flag, *extra_removed_flags),
    )
    runs = (
        (APPLICATION_BEFORE, "off", before_output_value, before_result_path),
        (APPLICATION_AFTER, "on", after_output_value, after_result_path),
    )
    results = {}
    seed = "42"
    for index, arg in enumerate(base_argv):
        if arg.startswith("--seed="):
            seed = arg.split("=", 1)[1]
        elif arg == "--seed" and index + 1 < len(base_argv):
            seed = base_argv[index + 1]
    for label, mode, output_value, result_path in runs:
        command = [
            sys.executable,
            str(Path(script_path).resolve()),
            *base_argv,
            mode_flag,
            mode,
            output_flag,
            output_value,
        ]
        child_env = os.environ.copy()
        child_env["PYTHONHASHSEED"] = str(seed)
        child_env["PYTHONUNBUFFERED"] = "1"
        child_log = f"{log_prefix}_{'defense-before' if mode == 'off' else 'defense-after'}.log"
        Path(child_log).parent.mkdir(parents=True, exist_ok=True)
        # Tee child output into its log while it is running. This keeps progress
        # visible in the log file instead of waiting for the whole comparison run.
        captured = []
        with open(child_log, "w", encoding="utf-8", buffering=1) as log_handle:
            completed = subprocess.Popen(
                command,
                cwd=str(Path(script_path).resolve().parents[1]),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            assert completed.stdout is not None
            while True:
                chunk = completed.stdout.read(4096)
                if not chunk:
                    break
                text_chunk = chunk.decode("utf-8", errors="replace")
                log_handle.write(text_chunk)
                log_handle.flush()
                sys.stdout.write(text_chunk)
                sys.stdout.flush()
                captured.append(text_chunk)
            completed.wait()
        if completed.returncode != 0:
            tail = "\n".join("".join(captured).splitlines()[-40:])
            raise RuntimeError(
                f"{label} attack run failed with exit code {completed.returncode}. "
                f"Log: {child_log}\n{tail}"
            )
        with open(result_path, "r", encoding="utf-8") as handle:
            results[label] = json.load(handle)
        results[label].setdefault("meta", {})["defense_label"] = label
        results[label]["meta"]["mobv_mode"] = mode
        results[label]["_result_path"] = str(Path(result_path).resolve())
        results[label]["_log_path"] = str(Path(child_log).resolve())
    return results


def rate_reduction(before: Optional[float], after: Optional[float], metric: str, wording: str) -> dict:
    if before is None or after is None:
        return {
            "metric": metric,
            "wording": wording,
            "reduction_definition": "下降百分点 = 防御前指标 - 防御后指标；相对下降 = 下降值 / 防御前指标",
            APPLICATION_BEFORE: before,
            APPLICATION_AFTER: after,
            "status": "missing_metric",
        }
    before = float(before)
    after = float(after)
    reduction = before - after
    return {
        "metric": metric,
        "wording": wording,
        "reduction_definition": "下降百分点 = 防御前指标 - 防御后指标；相对下降 = 下降值 / 防御前指标",
        APPLICATION_BEFORE: before,
        APPLICATION_AFTER: after,
        "change": after - before,
        "change_pp": (after - before) * 100.0,
        "reduction": reduction,
        "reduction_pp": reduction * 100.0,
        "relative_reduction_pct": (reduction * 100.0 / before) if before else None,
        "status": "reduced" if reduction > 0 else ("unchanged" if reduction == 0 else "increased"),
    }


def threshold_reductions(before_rows, after_rows, value_field: str, wording: str):
    before_map = {float(row["score_threshold"]): row for row in before_rows or []}
    after_map = {float(row["score_threshold"]): row for row in after_rows or []}
    rows = []
    for threshold in sorted(set(before_map) | set(after_map)):
        before = before_map.get(threshold, {}).get(value_field)
        after = after_map.get(threshold, {}).get(value_field)
        row = rate_reduction(before, after, value_field, wording)
        row["score_threshold"] = threshold
        rows.append(row)
    return rows


def save_comparison(path: str, payload: dict) -> str:
    path = str(Path(path).resolve())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def concise_side(result: dict) -> dict:
    return {
        "label": result.get("meta", {}).get("defense_label"),
        "mobv_enabled": result.get("meta", {}).get("mobv_mode") == "on",
        "result_path": result.get("_result_path"),
        "log_path": result.get("_log_path"),
        "metrics": result.get("metrics", {}),
    }


def print_rate_summary(title: str, comparison: dict, output_path: str) -> None:
    before = comparison.get(APPLICATION_BEFORE)
    after = comparison.get(APPLICATION_AFTER)
    print(f"\n[{title}] 防御前后对比")
    if before is None or after is None:
        print("  关键指标缺失，无法计算前后变化。")
    else:
        print(f"  {comparison.get('wording', comparison.get('metric', '攻击指标'))}: {before:.2%} -> {after:.2%}")
        reduction_pp = float(comparison.get("reduction_pp", 0.0))
        relative = comparison.get("relative_reduction_pct")
        if reduction_pp > 0:
            relative_text = f"，相对降低 {relative:.2f}%" if relative is not None else ""
            print(f"  启用防御后该指标降低 {reduction_pp:.2f} 个百分点{relative_text}。")
        elif reduction_pp < 0:
            print(f"  启用防御后该指标上升 {-reduction_pp:.2f} 个百分点，需要结合详细记录检查。")
        else:
            print("  防御前后攻击指标没有变化。")
    print(f"  对比报告: {output_path}")
