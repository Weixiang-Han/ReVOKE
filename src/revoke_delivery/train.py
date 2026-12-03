from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

from .model_package import build_protected_package_from_work, validate_package
from .reports import build_training_report, concise_report
from .provenance import verify_model
from .execution import execution_record
from .evidence import PRE_MARKER, emit_footer, training_footer
from .runtime import (
    dump_json,
    require_runtime_assets,
    resolve_new_output,
    run_core,
    staged_output,
    temporary_work,
    find_exactly_one,
    load_json,
)
from .settings import CORE_ROOT, shared_core_arguments, select_model, model_key, select_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Qwen or Intern on the MLLMU ReVOKE configuration."
    )
    parser.add_argument("--output", required=True, help="Final use-case output directory")
    parser.add_argument("--model", choices=("qwen", "intern"), default="qwen")
    parser.add_argument("--seed", type=int, default=42, help="Overall random seed for training and evaluation")
    parser.add_argument("--check-only", action="store_true", help="Validate assets and hash model without training")
    parser.add_argument("--resume-work", type=Path, help="Resume a retained runtime directory without discarding completed artifacts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    select_model(args.model)
    select_seed(args.seed)
    require_runtime_assets()
    execution = execution_record()
    verification = verify_model()
    if args.check_only:
        print(f"[delivery] model verified: {verification['content_sha256']}")
        return 0
    output, complete = resolve_new_output(
        args.output,
        ("protected_model/manifest.json", "training_report.json"),
    )
    if complete:
        manifest = validate_package(output / "protected_model")
        if manifest["fixed_scope"].get("model_key", "qwen") != model_key():
            raise ValueError("Existing output belongs to another model")
        if manifest["fixed_scope"].get("seed") != args.seed:
            raise ValueError("Existing output has a different or unrecorded seed; use a new output directory")
        previous = load_json(output / "protected_model" / "baseline" / "model_verification.json")
        if previous["content_sha256"] != verification["content_sha256"]:
            raise ValueError("Existing output was trained on different base model files")
        print(f"[delivery] existing complete result reused: {output}")
        emit_footer(PRE_MARKER, training_footer(load_json(output / "training_details.json")))
        return 0

    require_runtime_assets()
    if args.resume_work:
        retained = args.resume_work.expanduser().resolve()
        previous = load_json(retained / "model_verification.json")
        if previous["content_sha256"] != verification["content_sha256"]:
            raise ValueError("Retained work belongs to different base model files")
        from .settings import load_config
        recorded = load_json(retained / "runtime_config.json")
        if recorded["integration"] != load_config()["integration"]:
            raise ValueError("Retained work has different training/evaluation settings")
        context = nullcontext(retained)
    else:
        context = temporary_work(output.parent, "train")
    with context as work_dir:
        dump_json(work_dir / "model_verification.json", verification)
        core_args = [
            *shared_core_arguments(work_dir),
            "--train_flag", "True",
            "--eval_flag", "True",
        ]
        run_core(CORE_ROOT / "revoke_train.py", core_args, work_dir)
        with staged_output(output) as stage:
            package_dir = stage / "protected_model"
            build_protected_package_from_work(work_dir, package_dir)
            report = build_training_report(package_dir, result_origin="executed")
            core_report = load_json(find_exactly_one(work_dir / "outputs" / "logs", "run_report.json"))
            profile = core_report.get("main_training", {}).copy()
            profile.pop("save_path", None)
            report["training_profile"] = profile
            report["adapter_configuration"] = load_json(package_dir / "adapter" / "adapter_config.json")
            report["execution"] = execution
            summary = concise_report(report, verification, "training_details.json")
            report["model_verification"] = verification
            dump_json(stage / "training_details.json", report)
            dump_json(stage / "training_report.json", summary)

    print(f"[delivery] protected model: {output / 'protected_model'}")
    print(f"[delivery] report: {output / 'training_report.json'}")
    emit_footer(PRE_MARKER, training_footer(report))
    return 0


if __name__ == "__main__":
    from .log_capture import logged_main
    raise SystemExit(logged_main("revoke_delivery.train", main))
