"""Repair MOBV independently, then resume a retained delivery run after its owner exits."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .runtime import core_environment, load_json
from .settings import CORE_ROOT, select_model, shared_core_arguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("intern", "qwen"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-output", type=Path, required=True)
    options = parser.parse_args()
    select_model(options.model)
    work = options.work_dir.resolve()
    identity = load_json(work / "model_verification.json")
    if identity["model_key"] != options.model:
        raise ValueError("Model profile differs from retained work")
    os.environ.update(core_environment(work))
    sys.path.insert(0, str(CORE_ROOT))
    os.chdir(CORE_ROOT)
    from revoke_train import build_parser, _prepare_args, mobv_train_entry, get_mobv_profile_path, get_mobv_metrics_path
    args = _prepare_args(build_parser().parse_args([
        *shared_core_arguments(work), "--train_flag", "True", "--eval_flag", "True",
        "--mobv_device", options.device,
    ]))
    baseline = work / 'outputs' / 'logs' / args.experiment_id / 'base_model_forget_metrics.json'
    if not baseline.is_file():
        raise ValueError('Repair arguments do not match the existing experiment namespace')
    if not (Path(get_mobv_profile_path(args)).is_file() and Path(get_mobv_metrics_path(args)).is_file()):
        print(f"[repair] retraining MOBV on {options.device}; preserving active LoRA training", flush=True)
        mobv_train_entry(vars(args))
    if not (Path(get_mobv_profile_path(args)).is_file() and Path(get_mobv_metrics_path(args)).is_file()):
        raise RuntimeError("MOBV repair did not produce both profiles and metrics")
    print("[repair] MOBV artifacts ready", flush=True)
    if options.wait_pid:
        while True:
            try:
                os.kill(options.wait_pid, 0)
            except ProcessLookupError:
                break
            print(f"[repair] waiting for original training owner PID {options.wait_pid}", flush=True)
            time.sleep(30)
    adapters = list((work / "outputs" / "model_caches").glob("*.pth/adapter_model.safetensors"))
    if len(adapters) != 1:
        raise RuntimeError("Expected one completed adapter; refusing to restart expensive LoRA training")
    from .train import main as train
    from .revoke_and_evaluate import main as evaluate
    train(["--model", options.model, "--output", str(options.output.resolve()), "--resume-work", str(work)])
    evaluate(["--input", str(options.output.resolve() / "protected_model"),
              "--output", str(options.evaluation_output.resolve())])


if __name__ == "__main__":
    main()
