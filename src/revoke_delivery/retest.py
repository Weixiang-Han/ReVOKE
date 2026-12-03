"""Run two fresh complete experiments, then report thresholds and repeatability."""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .model_package import validate_package
from .runtime import dump_json, load_json
from .settings import DELIVERY_ROOT


def assess(reports: list[dict], tolerance_pp: float = 0.1) -> dict:
    keys = ('forgetting_completion_percent', 'generation_rate_reduction_pp')
    values = [{key: float(report['metrics'][key]['value']) for key in keys} for report in reports]
    valid = len(values) >= 2 and all(math.isfinite(v) for row in values for v in row.values())
    threshold_pass = valid and all(row[keys[0]] > 50 and row[keys[1]] > 15 for row in values)
    deltas = {key: max(row[key] for row in values) - min(row[key] for row in values)
              for key in keys} if valid else {}
    repeatable = valid and all(delta <= tolerance_pp for delta in deltas.values())
    return {'status': 'passed' if threshold_pass and repeatable else 'failed',
            'thresholds': {'forgetting_completion_percent_gt': 50,
                           'generation_rate_reduction_pp_gt': 15},
            'thresholds_passed': threshold_pass,
            'repeatability_tolerance_pp': tolerance_pp,
            'repeatability_passed': repeatable, 'max_difference_pp': deltas,
            'results': values}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('qwen', 'intern'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-root', type=Path, required=True)
    options = parser.parse_args(argv)
    root = options.output_root.resolve() / options.model
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / 'retest_report.json'
    if report_path.exists():
        raise FileExistsError(f'Retest already started: {report_path}; choose a fresh output root')
    status = {'status': 'running', 'model': options.model, 'seed': options.seed,
              'started_at': datetime.now().astimezone().isoformat(), 'pid': os.getpid()}
    dump_json(report_path, status)
    reports, evidence = [], []
    try:
        for repeat in (1, 2):
            protected = root / f'repeat{repeat}_protected'
            revoked = root / f'repeat{repeat}_revoked'
            if protected.exists() or revoked.exists():
                raise FileExistsError('Fresh outputs required; cannot reuse an earlier experiment')
            for stage, command in (
                ('training', ['bash', 'train.sh', options.model, '--seed', str(options.seed),
                              '--output', str(protected)]),
                ('evaluation', ['bash', 'evaluate.sh', options.model, '--seed', str(options.seed),
                                '--input', str(protected / 'protected_model'), '--output', str(revoked)]),
            ):
                status.update(repeat=repeat, stage=stage, command=command)
                dump_json(report_path, status)
                print(f'[retest] {options.model} repeat={repeat}/2 stage={stage}', flush=True)
                subprocess.run(command, cwd=DELIVERY_ROOT, check=True)
            p = validate_package(protected / 'protected_model')
            validate_package(revoked / 'revoked_model', 'revoked_model')
            reports.append(load_json(revoked / 'revoke_evaluation_report.json'))
            details = load_json(protected / 'training_details.json')
            evidence.append({'protected': str(protected.relative_to(root)),
                             'revoked': str(revoked.relative_to(root)),
                             'adapter_sha256': p['files']['adapter/adapter_model.safetensors']['sha256'],
                             'model_sha256': details['model_verification']['content_sha256'],
                             'dataset_sha256': details['execution']['dataset_sha256'],
                             'source_sha256': details['execution']['source_sha256'],
                             'packages': details['execution']['packages']})
        assessment = assess(reports)
        same_inputs = all(evidence[0][key] == evidence[1][key] for key in (
            'model_sha256', 'dataset_sha256', 'source_sha256', 'packages'))
        assessment['same_inputs_and_environment'] = same_inputs
        assessment['adapter_bitwise_equal'] = evidence[0]['adapter_sha256'] == evidence[1]['adapter_sha256']
        if not same_inputs:
            assessment['status'] = 'failed'
        status.update(assessment)
        status['evidence'] = evidence
        status['finished_at'] = datetime.now().astimezone().isoformat()
        dump_json(report_path, status)
        print(f'[retest] {options.model}: {assessment}', flush=True)
        return 0 if status['status'] == 'passed' else 1
    except BaseException as exc:
        status.update(status='error', error=f'{type(exc).__name__}: {exc}',
                      finished_at=datetime.now().astimezone().isoformat())
        dump_json(report_path, status)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
