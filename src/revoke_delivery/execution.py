"""Record the actual environment, dataset and delivered source used in a run."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from pathlib import Path

from .model_package import sha256_file
from .settings import CORE_ROOT, DATA_ROOT, DELIVERY_ROOT, load_config, model_key


def execution_record() -> dict:
    versions = {name: importlib.metadata.version(name) for name in (
        'torch', 'torchvision', 'transformers', 'peft', 'accelerate',
        'datasets', 'evaluate', 'numpy', 'pandas', 'rouge_score',
    )}
    required = {'qwen': ('2.2.2', '4.57.3', '0.17.1'),
                'intern': ('2.10.0', '5.2.0', '0.21.2')}[model_key()]
    actual = tuple(versions[name].split('+')[0] for name in ('torch', 'transformers', 'peft'))
    if actual != required:
        raise RuntimeError(f'Wrong {model_key()} environment: torch/transformers/peft={actual}, expected={required}')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    dataset = {p.relative_to(DATA_ROOT).as_posix(): sha256_file(p)
               for p in sorted(DATA_ROOT.rglob('*.parquet'))}
    if not dataset:
        raise RuntimeError('Dataset contains no parquet files')
    sources = {p.relative_to(DELIVERY_ROOT).as_posix(): sha256_file(p)
               for folder in (CORE_ROOT, DELIVERY_ROOT / 'src' / 'revoke_delivery')
               for p in sorted(folder.rglob('*.py'))}
    return {'seed': int(load_config()['integration']['training']['seed']),
            'python': platform.python_version(), 'executable': sys.executable,
            'packages': versions, 'cuda_runtime': torch.version.cuda,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', 'all'),
            'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'dataset_sha256': dataset, 'source_sha256': sources}
