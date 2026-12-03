"""Append current-format evidence to historical logs without rerunning inference.

Original process output and measured metrics remain unchanged. Missing historical
base-model retain metrics are explicitly reported as not_recorded.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from revoke_delivery.evidence import (PRE_MARKER, POST_MARKER, training_footer,
    evaluation_footer, emit_footer, calculation_evidence, validate_training_evidence)
from revoke_delivery.runtime import load_json, dump_json


def append_footer(path, marker, payload):
    if f"[{marker}_BEGIN]" in path.read_text(encoding="utf-8"):
        from revoke_delivery.evidence import read_footer
        if read_footer(path, marker) != payload:
            raise ValueError(f"Existing footer differs: {path}")
        return
    with path.open("a", encoding="utf-8") as handle, redirect_stdout(handle):
        emit_footer(marker, payload)


def refresh(directory: Path):
    pre_dir = directory if (directory / "training_details.json").is_file() else directory / "protected"
    post_dir = directory if (directory / "evaluation_details.json").is_file() else directory / "revoked"
    pre = load_json(pre_dir / "training_details.json")
    post = load_json(post_dir / "evaluation_details.json")
    training_log, evaluation_log = directory / "protected.log", directory / "revoked.log"
    append_footer(training_log, PRE_MARKER, training_footer(pre))
    validate_training_evidence(post, training_log)
    append_footer(evaluation_log, POST_MARKER, evaluation_footer(post))
    report_path = post_dir / "revoke_evaluation_report.json"
    summary = load_json(report_path)
    summary["calculation_evidence"] = calculation_evidence(post, training_log, evaluation_log, post_dir)
    dump_json(report_path, summary)
    print(json.dumps({"directory": str(directory), "metrics": summary["metrics"],
                      "base_model_retain": "recorded" if "base_model_retain" in pre else "not_recorded"},
                     ensure_ascii=False))


def refresh_expected():
    for model in ("qwen", "intern"):
        directory = ROOT / "validation" / model
        expected = ROOT / "examples" / ("expected_outputs" if model == "qwen" else "intern/expected_outputs")
        report_path = expected / "revoke_evaluation_report.json"
        if not report_path.is_file():
            continue
        summary = load_json(report_path)
        post = load_json(directory / "evaluation_details.json")
        summary["calculation_evidence"] = calculation_evidence(
            post, directory / "protected.log", directory / "revoked.log", expected)
        dump_json(report_path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    args = parser.parse_args()
    for directory in args.directories or [ROOT / "validation" / model for model in ("qwen", "intern")]:
        refresh(directory)
    if not args.directories:
        refresh_expected()
