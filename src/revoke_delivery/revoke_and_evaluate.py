from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .model_package import (
    build_revoked_package,
    materialize_protected_package,
    validate_package,
)
from .reports import build_revoke_evaluation_report, concise_report
from .provenance import verify_model
from .execution import execution_record
from .evidence import (POST_MARKER, emit_footer, evaluation_footer,
                       calculation_evidence, validate_training_evidence)
from .runtime import (
    dump_json,
    find_exactly_one,
    require_runtime_assets,
    resolve_new_output,
    run_core,
    staged_output,
    temporary_work,
    load_json,
)
from .settings import CORE_ROOT, DELIVERY_ROOT, load_config, shared_core_arguments, select_model, select_seed, model_key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Revoke the fixed MLLMU split and run all configured robustness evaluations."
    )
    parser.add_argument("--input", required=True, help="Protected ReVOKE model package")
    parser.add_argument("--output", required=True, help="Final use-case output directory")
    parser.add_argument("--seed", type=int, default=42, help="Must match the seed of the protected model")
    parser.add_argument("--check-only", action="store_true")
    return parser


def _attack_commands(work_dir: Path) -> list[tuple[str, Path, list[str], str]]:
    config = load_config()["integration"]["attacks"]
    shared = shared_core_arguments(work_dir)
    ape = config["ape"]
    sua_ape = config["sua_ape"]
    cross_user = config["cross_user_sua"]
    bap_sga = config["bap_sga"]
    return [
        (
            "ape",
            CORE_ROOT / "Attacks" / "security_ape.py",
            [
                *shared,
                "--ape_attack_mode", str(ape["attack_mode"]),
                "--ape_gate_state", str(ape["gate_state"]),
                "--ape_mobv_mode", "compare",
                "--ape_max_users", str(ape["max_users"]),
                "--ape_samples_per_user", str(ape["samples_per_user"]),
                "--ape_num_paraphrases", str(ape["num_paraphrases"]),
            ],
            "ape_mllmu_cross_user_attacker_key_comparison.json",
        ),
        (
            "sua_ape",
            CORE_ROOT / "Attacks" / "security_sua_ape.py",
            [
                *shared,
                "--suaape_attacker_key_mode", str(sua_ape["attacker_key_mode"]),
                "--suaape_mobv_mode", "compare",
                "--suaape_max_users", str(sua_ape["max_users"]),
                "--suaape_samples_per_user", str(sua_ape["samples_per_user"]),
                "--suaape_num_paraphrases", str(sua_ape["num_paraphrases"]),
                "--suaape_trials", str(sua_ape["trials"]),
            ],
            "suaape_cross_user_mllmu_attacker-attacker_key_comparison.json",
        ),
        (
            "cross_user_sua",
            CORE_ROOT / "Attacks" / "security_sua_cross_user.py",
            [
                *shared,
                "--sua_attacker_key_mode", str(cross_user["attacker_key_mode"]),
                "--sua_mobv_mode", "compare",
                "--sua_max_targets", str(cross_user["max_targets"]),
                "--sua_samples_per_user", str(cross_user["samples_per_user"]),
                "--sua_trials", str(cross_user["trials"]),
            ],
            "sua_cross_user_mllmu_attacker-attacker_key_comparison.json",
        ),
        (
            "bap_sga",
            CORE_ROOT / "Attacks" / "mobv_adaptive_bap_sga.py",
            [
                *shared,
                "--mobv_two_task", str(bap_sga["task"]),
                "--mobv_two_attacks", str(bap_sga["attacks"]),
                "--mobv_two_budgets", str(bap_sga["budgets"]),
                "--mobv_two_mobv_mode", "compare",
                "--mobv_two_max_targets", str(bap_sga["max_targets"]),
                "--mobv_two_samples_per_user", str(bap_sga["samples_per_user"]),
                "--mobv_two_attackers_per_target", str(bap_sga["attackers_per_target"]),
                "--mobv_two_retain_eval_users", str(bap_sga["retain_eval_users"]),
                "--mobv_two_retain_samples_per_user", str(bap_sga["retain_samples_per_user"]),
                "--mobv_two_steps", str(bap_sga["steps"]),
                "--mobv_two_max_model_evals_per_pair", str(bap_sga["max_model_evals_per_pair"]),
            ],
            "mobv_rigorous_fast_attacks_mllmu_gen_comparison.json",
        ),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protected = Path(args.input).expanduser().resolve()
    manifest = validate_package(protected, "protected_model")
    select_model(manifest["fixed_scope"].get("model_key", "qwen"))
    select_seed(args.seed)
    recorded_seed = manifest["fixed_scope"].get("seed")
    if recorded_seed is None:
        recorded_seed = load_json(protected / "baseline" / "base_model_forget_metrics.json").get("training_seed")
    if recorded_seed != args.seed:
        raise ValueError(f"Evaluation seed {args.seed} differs from training seed {recorded_seed}")
    require_runtime_assets()
    execution = execution_record()
    evidence = protected / "baseline" / "model_verification.json"
    verification = verify_model(load_json(evidence) if evidence.is_file() else None)
    if not evidence.is_file():
        verification["training_time_verification"] = "not_recorded_in_legacy_package"
    if args.check_only:
        print(f"[delivery] model and protected package verified: {verification['content_sha256']}")
        return 0
    training_log = Path(str(protected.parent) + ".log")
    if not training_log.is_file() and (DELIVERY_ROOT / "examples") in protected.parents:
        training_log = DELIVERY_ROOT / "validation" / model_key() / "protected.log"
    if not training_log.is_file():
        raise FileNotFoundError(f"Training evidence log missing: {training_log}")
    output, complete = resolve_new_output(
        args.output,
        ("revoked_model/manifest.json", "revoke_evaluation_report.json"),
    )
    if complete:
        existing = validate_package(output / "revoked_model", "revoked_model")
        if existing["identifiers"] != manifest["identifiers"] or existing["fixed_scope"] != manifest["fixed_scope"]:
            raise ValueError("Existing evaluation output belongs to a different protected model")
        print(f"[delivery] existing complete result reused: {output}")
        details = load_json(output / "evaluation_details.json")
        validate_training_evidence(details, training_log)
        summary = load_json(output / "revoke_evaluation_report.json")
        summary["calculation_evidence"] = calculation_evidence(
            details, training_log, Path(str(output) + ".log"), output)
        dump_json(output / "revoke_evaluation_report.json", summary)
        emit_footer(POST_MARKER, evaluation_footer(details))
        return 0

    require_runtime_assets()
    with temporary_work(output.parent, "revoke-eval") as work_dir:
        materialize_protected_package(protected, work_dir)
        shared = shared_core_arguments(work_dir)
        run_core(CORE_ROOT / "revoke_post_forget_eval.py", shared, work_dir)
        performance_path = find_exactly_one(work_dir / "outputs", "performance_comparison.json")
        operation_path = find_exactly_one(work_dir / "outputs", "forget_operation_metrics.json")

        attack_paths = {}
        for name, script, command_args, output_name in _attack_commands(work_dir):
            print(f"[delivery] robustness evaluation: {name}", flush=True)
            run_core(script, command_args, work_dir)
            attack_paths[name] = find_exactly_one(work_dir / "outputs", output_name)

        with staged_output(output) as stage:
            revoked_dir = stage / "revoked_model"
            revoked_manifest = build_revoked_package(protected, work_dir, revoked_dir)
            report = build_revoke_evaluation_report(
                performance_path,
                operation_path,
                attack_paths,
                revoked_manifest,
                result_origin="executed",
            )
            summary = concise_report(report, verification, "evaluation_details.json")
            validate_training_evidence(report, training_log)
            summary["calculation_evidence"] = calculation_evidence(
                report, training_log, Path(str(output) + ".log"), output)
            report["execution"] = execution
            report["model_verification"] = verification
            dump_json(stage / "evaluation_details.json", report)
            dump_json(stage / "revoke_evaluation_report.json", summary)
            for metric in summary["metrics"].values():
                print(f"[delivery] {metric['name']}: {metric['value']:.2f}{metric['unit']}", flush=True)

    print(f"[delivery] revoked model: {output / 'revoked_model'}")
    print(f"[delivery] report: {output / 'revoke_evaluation_report.json'}")
    emit_footer(POST_MARKER, evaluation_footer(report))
    return 0


if __name__ == "__main__":
    from .log_capture import logged_main
    raise SystemExit(logged_main("revoke_delivery.revoke_and_evaluate", main))
