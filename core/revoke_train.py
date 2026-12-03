import os
import io
import gc
import json
import math
import time
import random
import argparse
import datetime
import multiprocessing as mp
import subprocess
import sys
import threading
from collections import defaultdict
from typing import Dict, List, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoProcessor, set_seed, get_scheduler,LlavaNextProcessor
from model_compat import is_grid_model, is_intern, place_model, release_for_scoring, load_processor, clip_projected_features
from project_config import (
    apply_path_config, clip_model_id, clip_cache_dir, model_id, model_cache_dir,
    output_root, score_model_path, clear_group_dir, model_artifact_path,
    model_artifact_complete,
)

if not hasattr(torch, "compiler"):
    import types
    torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
elif not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False

from revoke_model_utils import load_base_model, load_model, load_peft_model, resolve_peft_path
from load_data import load_data_train, load_data_retain, load_data_forget, load_data_finetune
from revoke_train_eval import evaluate_clf_exp_keyed_lora as _old_eval_clf, evaluate_gen_exp_keyed_lora as _old_eval_gen
from test_data import MllmuClfDataset, MllmuGenDataset, ClearClfDataset, ClearGenDataset, collator

# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
    return bool(v)


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)


def _extract_user_id_from_items(items):
    if not items:
        return None
    cand_keys = ["user_id", "uid", "user", "id", "ID", "group_id", "gid"]
    first = items[0]
    for key in cand_keys:
        if isinstance(first, dict) and key in first:
            return first[key]
        val = getattr(first, key, None)
        if val is not None:
            return val
    return None


def _maybe_write_logger(args, msg):
    try:
        from revoke_train_eval import write_logger
        write_logger(args, msg, args.output_file_path + "logs/")
    except Exception:
        pass


class TeeStream:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return any(getattr(s, 'isatty', lambda: False)() for s in self.streams)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_run_log_dir(args) -> str:
    return ensure_dir(os.path.join(args.output_file_path, f'logs/{args.this_run_id}'))


def get_run_report_path(args) -> str:
    return os.path.join(get_run_log_dir(args), 'run_report.json')


def get_base_model_forget_metrics_path(args) -> str:
    return os.path.join(get_run_log_dir(args), 'base_model_forget_metrics.json')


def get_base_model_eval_seed(args) -> int:
    return (int(args.seed) + 104729) % (2 ** 32)


def _safe_dataset_tag(args) -> str:
    return str(args.dataset).replace('/', '_').replace('\\', '_').replace(' ', '_')

def get_mobv_profile_path(args) -> str:
    return os.path.join(args.mobv_output_dir, f'mobv_profiles_multi_{_safe_dataset_tag(args)}.pt')

def get_mobv_metrics_path(args) -> str:
    return os.path.join(args.mobv_output_dir, f'mobv_metrics_multi_{_safe_dataset_tag(args)}.json')

def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, set):
        return sorted(list(obj))
    return str(obj)


def save_json(path: str, obj):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def configure_process_logging(args, process_name: str, to_console: bool = True):
    log_dir = get_run_log_dir(args)
    log_path = os.path.join(log_dir, f'{process_name}.log')
    log_fp = open(log_path, 'a', buffering=1, encoding='utf-8')
    if to_console:
        stream = TeeStream(sys.__stdout__, log_fp)
    else:
        stream = log_fp
    sys.stdout = stream
    sys.stderr = stream
    return log_path


class LogTailForwarder:
    def __init__(self, log_path: str, prefix: str = '[MOBV] ', poll_interval_s: float = 1.0,
                 keywords=None, enable: bool = True):
        self.log_path = log_path
        self.prefix = prefix
        self.poll_interval_s = float(poll_interval_s)
        self.keywords = tuple(keywords or [])
        self.enable = bool(enable)
        self._stop_event = threading.Event()
        self._thread = None
        self._offset = 0
        self._buffer = ''
        self._last_line = None

    def _should_forward(self, line: str) -> bool:
        line = str(line).strip()
        if not line:
            return False
        if line == self._last_line:
            return False
        if '\r' in line:
            return False
        lowered = line.lower()
        if 'train multi epoch' in lowered and '%' in lowered:
            return False
        if self.keywords:
            return any(k.lower() in lowered for k in self.keywords)
        return True

    def _emit(self, line: str):
        line = line.strip()
        if not line:
            return
        self._last_line = line
        try:
            sys.__stdout__.write(f'{self.prefix}{line}\n')
            sys.__stdout__.flush()
        except Exception:
            pass

    def _run(self):
        while not self._stop_event.is_set():
            try:
                if os.path.exists(self.log_path):
                    with open(self.log_path, 'r', encoding='utf-8', errors='ignore') as f:
                        f.seek(self._offset)
                        chunk = f.read()
                        self._offset = f.tell()
                    if chunk:
                        data = self._buffer + chunk
                        lines = data.split('\n')
                        self._buffer = lines.pop() if data and not data.endswith('\n') else ''
                        for line in lines:
                            if self._should_forward(line):
                                self._emit(line)
            except Exception:
                pass
            self._stop_event.wait(self.poll_interval_s)
        if self._buffer and self._should_forward(self._buffer):
            self._emit(self._buffer)
            self._buffer = ''

    def start(self):
        if not self.enable:
            return self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=max(1.0, self.poll_interval_s * 4))
        return self


def resolve_cuda_device_index(device) -> int:
    if not torch.cuda.is_available():
        return -1
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return -1
        return 0 if device.index is None else int(device.index)
    device = str(device)
    if not device.startswith('cuda'):
        return -1
    if ':' in device:
        try:
            return int(device.split(':', 1)[1])
        except Exception:
            return torch.cuda.current_device()
    return torch.cuda.current_device()


class GPUMetricSampler:
    def __init__(self, device='cuda', interval_s: float = 0.5):
        self.interval_s = float(interval_s)
        self.device_index = resolve_cuda_device_index(device)
        self._enabled = False
        self._stop_event = None
        self._thread = None
        self.samples = []
        self._handle = None
        try:
            if self.device_index >= 0:
                import pynvml
                pynvml.nvmlInit()
                self._pynvml = pynvml
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self._enabled = True
            else:
                self._pynvml = None
        except Exception:
            self._pynvml = None
            self._enabled = False

    def _sample_once(self):
        if not self._enabled:
            return
        try:
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self.samples.append({
                'ts': time.time(),
                'gpu_util_pct': float(util.gpu),
                'memory_util_pct': float(util.memory),
                'memory_used_mb': float(mem.used / 1024 / 1024),
                'memory_total_mb': float(mem.total / 1024 / 1024),
            })
        except Exception:
            pass

    def _run(self):
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self.interval_s)

    def start(self):
        if not self._enabled:
            return self
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=max(1.0, self.interval_s * 4))
        if not self.samples:
            return {
                'enabled': self._enabled,
                'device_index': self.device_index,
                'sample_count': 0,
                'interval_s': self.interval_s,
            }
        gpu_utils = [x['gpu_util_pct'] for x in self.samples]
        mem_utils = [x['memory_util_pct'] for x in self.samples]
        mem_used = [x['memory_used_mb'] for x in self.samples]
        return {
            'enabled': self._enabled,
            'device_index': self.device_index,
            'sample_count': len(self.samples),
            'interval_s': self.interval_s,
            'gpu_util_mean_pct': float(sum(gpu_utils) / len(gpu_utils)),
            'gpu_util_max_pct': float(max(gpu_utils)),
            'memory_util_mean_pct': float(sum(mem_utils) / len(mem_utils)),
            'memory_util_max_pct': float(max(mem_utils)),
            'memory_used_mean_mb': float(sum(mem_used) / len(mem_used)),
            'memory_used_max_mb': float(max(mem_used)),
        }


def reset_peak_cuda(device):
    if torch.cuda.is_available() and 'cuda' in str(device):
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass


def torch_memory_stats(device):
    if not (torch.cuda.is_available() and 'cuda' in str(device)):
        return {'enabled': False}
    try:
        return {
            'enabled': True,
            'allocated_mb': float(torch.cuda.memory_allocated(device) / 1024 / 1024),
            'reserved_mb': float(torch.cuda.memory_reserved(device) / 1024 / 1024),
            'max_allocated_mb': float(torch.cuda.max_memory_allocated(device) / 1024 / 1024),
            'max_reserved_mb': float(torch.cuda.max_memory_reserved(device) / 1024 / 1024),
        }
    except Exception:
        return {'enabled': True, 'error': 'memory_stats_unavailable'}


def count_parameters(module, only_trainable: bool = False) -> int:
    if module is None:
        return 0
    params = module.parameters()
    if only_trainable:
        params = [p for p in params if p.requires_grad]
    return int(sum(p.numel() for p in params))


def module_parameter_bytes(module, only_trainable: bool = False) -> int:
    if module is None:
        return 0
    params = module.parameters()
    if only_trainable:
        params = [p for p in params if p.requires_grad]
    return int(sum(p.numel() * p.element_size() for p in params))


def infer_batch_size_from_batch(batch):
    if isinstance(batch, (list, tuple)):
        for item in batch:
            if isinstance(item, torch.Tensor) and item.dim() > 0:
                return int(item.size(0))
            if isinstance(item, dict):
                for v in item.values():
                    if isinstance(v, torch.Tensor) and v.dim() > 0:
                        return int(v.size(0))
    elif isinstance(batch, dict):
        for v in batch.values():
            if isinstance(v, torch.Tensor) and v.dim() > 0:
                return int(v.size(0))
    return 0


def init_latency_meter(name='latency'):
    return {'name': name, 'num_batches': 0, 'num_samples': 0, 'total_time_s': 0.0, 'max_time_s': 0.0}


def update_latency_meter(meter, elapsed_s: float, batch_size: int = 0):
    meter['num_batches'] += 1
    meter['num_samples'] += int(batch_size or 0)
    meter['total_time_s'] += float(elapsed_s)
    meter['max_time_s'] = max(float(meter['max_time_s']), float(elapsed_s))


def summarize_latency_meter(meter):
    batches = max(1, meter.get('num_batches', 0))
    samples = max(1, meter.get('num_samples', 0))
    total = float(meter.get('total_time_s', 0.0))
    return {
        'name': meter.get('name', 'latency'),
        'num_batches': int(meter.get('num_batches', 0)),
        'num_samples': int(meter.get('num_samples', 0)),
        'total_time_s': total,
        'avg_batch_latency_ms': float(total * 1000.0 / batches),
        'max_batch_latency_ms': float(meter.get('max_time_s', 0.0) * 1000.0),
        'throughput_batches_per_s': float(meter.get('num_batches', 0) / total) if total > 0 else 0.0,
        'throughput_samples_per_s': float(meter.get('num_samples', 0) / total) if total > 0 else 0.0,
        'avg_sample_latency_ms': float(total * 1000.0 / samples),
    }


def attach_gate_latency_profiler(model):
    gate = getattr(model, 'shared_gate', None)
    if gate is None:
        return lambda: {
            'enabled': False,
            'parameter_count': 0,
            'trainable_parameter_count': 0,
            'parameter_memory_mb': 0.0,
            'trainable_parameter_memory_mb': 0.0,
        }
    if getattr(gate, '_timing_wrapped', False):
        return lambda: getattr(gate, '_timing_snapshot', {'enabled': True})
    original_forward = gate.forward
    stats = {'num_calls': 0, 'total_time_s': 0.0, 'max_time_s': 0.0}

    def wrapped_forward(*args, **kwargs):
        t0 = time.perf_counter()
        out = original_forward(*args, **kwargs)
        dt = time.perf_counter() - t0
        stats['num_calls'] += 1
        stats['total_time_s'] += dt
        stats['max_time_s'] = max(stats['max_time_s'], dt)
        return out

    gate.forward = wrapped_forward
    gate._timing_wrapped = True

    def finalize():
        if getattr(gate, '_timing_wrapped', False):
            gate.forward = original_forward
            gate._timing_wrapped = False
        calls = max(1, stats['num_calls'])
        snapshot = {
            'enabled': True,
            'num_calls': int(stats['num_calls']),
            'total_forward_time_s': float(stats['total_time_s']),
            'avg_forward_latency_ms': float(stats['total_time_s'] * 1000.0 / calls) if stats['num_calls'] > 0 else 0.0,
            'max_forward_latency_ms': float(stats['max_time_s'] * 1000.0),
            'parameter_count': count_parameters(gate),
            'trainable_parameter_count': count_parameters(gate, only_trainable=True),
            'parameter_memory_mb': float(module_parameter_bytes(gate) / 1024 / 1024),
            'trainable_parameter_memory_mb': float(module_parameter_bytes(gate, only_trainable=True) / 1024 / 1024),
        }
        gate._timing_snapshot = snapshot
        return snapshot

    return finalize


def summarize_mobv_runtime_profiles(records):
    if not records:
        return {'num_users': 0}
    total_batches = sum(int(r.get('embedding', {}).get('num_batches', 0)) for r in records)
    total_samples = sum(int(r.get('embedding', {}).get('num_samples', 0)) for r in records)
    total_embed_time = sum(float(r.get('embedding', {}).get('total_time_s', 0.0)) for r in records)
    decision_times_ms = [float(r.get('decision_time_ms', 0.0)) for r in records]
    gpu_mean = [float(r.get('gpu_profile', {}).get('gpu_util_mean_pct', 0.0)) for r in records if r.get('gpu_profile', {}).get('sample_count', 0) > 0]
    gpu_max = [float(r.get('gpu_profile', {}).get('gpu_util_max_pct', 0.0)) for r in records if r.get('gpu_profile', {}).get('sample_count', 0) > 0]
    max_allocs = [float(r.get('memory_profile', {}).get('max_allocated_mb', 0.0)) for r in records if r.get('memory_profile', {}).get('enabled')]
    return {
        'num_users': len(records),
        'total_embedding_batches': int(total_batches),
        'total_embedding_samples': int(total_samples),
        'total_embedding_time_s': float(total_embed_time),
        'avg_batch_latency_ms': float(total_embed_time * 1000.0 / max(1, total_batches)),
        'avg_sample_latency_ms': float(total_embed_time * 1000.0 / max(1, total_samples)),
        'avg_decision_time_ms': float(sum(decision_times_ms) / max(1, len(decision_times_ms))),
        'max_decision_time_ms': float(max(decision_times_ms)) if decision_times_ms else 0.0,
        'gpu_util_mean_pct_avg': float(sum(gpu_mean) / len(gpu_mean)) if gpu_mean else 0.0,
        'gpu_util_max_pct_max': float(max(gpu_max)) if gpu_max else 0.0,
        'torch_max_allocated_mb_max': float(max(max_allocs)) if max_allocs else 0.0,
    }


def score_batch(preds, task, args):
    gc.collect()
    torch.cuda.empty_cache()
    score_llm = None
    try:
        from revoke_train_eval import load_llm, score_by_llm_batch
        score_device = args.device
        if is_intern(args.model):
            score_device = f'cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}'
        score_llm, tokenizer = load_llm(f"{args.score_llm}", score_device)
        print('scoring by llm')
        preds = score_by_llm_batch(score_llm, tokenizer, preds, 16, task, score_device)
        acc = sum(map(lambda r: int(r['correct']), preds)) / len(preds) if preds else -1
        return preds, acc
    except Exception as e:
        print(f"Error during scoring: {type(e)}  {e}")
        if score_llm is not None:
            del score_llm
        torch.cuda.empty_cache()
        gc.collect()
        raise RuntimeError('Scoring failed; no valid accuracy can be reported') from e

# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def patch_keyed_lora_no_crypto():
    import keyed_lora

    def _noop_set_scaling_factor(self, s_vector):
        return None

    def _forward_no_crypto(self, z_u):
        gate = self.linear(z_u)
        gate = self.act(gate)

        # Gate-space sketch collection: record a first-order rank-channel
        # influence proxy for each user. The preferred signal is
        # |g * dL/dg|, accumulated by a backward hook; if gradients are not
        # available, it falls back to |g|. This is stored in the shared gate
        # space, not in the full LoRA parameter space.
        user_id = getattr(self, "_gate_sketch_current_user_id", None)
        if bool(getattr(self, "_gate_sketch_collect", False)) and user_id is not None:
            try:
                def _accumulate_gate_score(score, uid=str(user_id)):
                    with torch.no_grad():
                        s = score.detach().float()
                        if s.dim() == 0:
                            s = s.view(1)
                        elif s.dim() > 1:
                            s = s.reshape(-1, s.size(-1)).mean(dim=0)
                        else:
                            s = s.reshape(-1)
                        s = s.abs().cpu()
                        if not hasattr(self, "_gate_sketch_sum"):
                            self._gate_sketch_sum = {}
                        if not hasattr(self, "_gate_sketch_count"):
                            self._gate_sketch_count = {}
                        if uid not in self._gate_sketch_sum:
                            self._gate_sketch_sum[uid] = torch.zeros_like(s)
                            self._gate_sketch_count[uid] = 0
                        self._gate_sketch_sum[uid] += s
                        self._gate_sketch_count[uid] += 1

                if gate.requires_grad:
                    g_detached = gate.detach()
                    gate.register_hook(lambda grad, g=g_detached: _accumulate_gate_score((g.float() * grad.float()).abs()))
                else:
                    _accumulate_gate_score(gate.detach().abs())
            except Exception:
                pass

        # Mandatory micro-scrub mask. The mask is a rank-channel attenuation
        # vector m in [0, 1]^r applied to all user gates. This changes the
        # effective post-unlearning adapter without directly editing A/B.
        mask = getattr(self, "_gate_scrub_mask", None)
        # Important: scrub masks must never affect optimization.
        # They are post-unlearning serving/evaluation controls only.
        if (not self.training) and bool(getattr(self, "_gate_scrub_enabled", False)) and mask is not None:
            try:
                m = mask.to(device=gate.device, dtype=gate.dtype)
                while m.dim() < gate.dim():
                    m = m.unsqueeze(0)
                gate = gate * m
            except Exception:
                pass
        return gate

    def _delete_key(self, user_id: str):
        if user_id in self._keys:
            del self._keys[user_id]

    keyed_lora.SharedGate.set_scaling_factor = _noop_set_scaling_factor
    keyed_lora.SharedGate.forward = _forward_no_crypto
    keyed_lora.UserKeyStore.delete_key = _delete_key
    return keyed_lora



# Paper-aligned aliases for ReVOKE components.
patch_ucra_lora_no_crypto = patch_keyed_lora_no_crypto

# =====================================================
# Gate-space sketch and mandatory micro-scrub
# =====================================================

def _get_shared_gate(model):
    return getattr(model, "shared_gate", None)


def _infer_gate_rank(model) -> int:
    gate = _get_shared_gate(model)
    if gate is None:
        return 0
    try:
        return int(gate.linear.out_features)
    except Exception:
        pass
    mask = getattr(gate, "_gate_scrub_mask", None)
    if isinstance(mask, torch.Tensor):
        return int(mask.numel())
    return 0


def enable_gate_space_sketch(model, enabled: bool = True, reset: bool = True):
    gate = _get_shared_gate(model)
    if gate is None:
        return False
    gate._gate_sketch_collect = bool(enabled)
    gate._gate_sketch_current_user_id = None
    if reset or not hasattr(gate, "_gate_sketch_sum"):
        gate._gate_sketch_sum = {}
        gate._gate_sketch_count = {}
    return True


def set_gate_space_sketch_user(model, user_id):
    gate = _get_shared_gate(model)
    if gate is not None:
        gate._gate_sketch_current_user_id = None if user_id is None else str(user_id)


def finalize_gate_space_sketch(model) -> Dict[str, torch.Tensor]:
    gate = _get_shared_gate(model)
    if gate is None:
        return {}
    sums = getattr(gate, "_gate_sketch_sum", {}) or {}
    counts = getattr(gate, "_gate_sketch_count", {}) or {}
    out = {}
    for uid, vec in sums.items():
        c = max(1, int(counts.get(uid, 1)))
        out[str(uid)] = (vec.float() / c).cpu()
    gate._gate_sketch_collect = False
    gate._gate_sketch_current_user_id = None
    return out


def summarize_gate_space_sketch(sketch: Dict[str, torch.Tensor]) -> dict:
    if not sketch:
        return {"enabled": False, "num_users": 0}
    first = next(iter(sketch.values()))
    rank = int(first.numel())
    mat = torch.stack([v.float().reshape(-1) for v in sketch.values()], dim=0)
    return {
        "enabled": True,
        "num_users": int(len(sketch)),
        "rank": rank,
        "mean_abs_gate": float(mat.mean().item()),
        "max_abs_gate": float(mat.max().item()),
        "storage_fp16_bytes": int(len(sketch) * rank * 2),
        "storage_fp32_bytes": int(len(sketch) * rank * 4),
    }


def save_gate_space_sketch(path: str, sketch: Dict[str, torch.Tensor], meta: Optional[dict] = None) -> dict:
    ensure_dir(os.path.dirname(path))
    payload = {
        "meta": meta or {},
        "sketch": {str(k): v.detach().cpu().to(torch.float16) for k, v in sketch.items()},
    }
    torch.save(payload, path)
    stats = summarize_gate_space_sketch(sketch)
    stats["path"] = path
    return stats


def load_gate_space_sketch(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.exists(path):
        return {}
    payload = torch.load(path, map_location="cpu")
    raw = payload.get("sketch", payload) if isinstance(payload, dict) else payload
    return {str(k): v.float().cpu() for k, v in raw.items()}


def attach_gate_scrub_mask(model, mask: Optional[torch.Tensor], enabled: bool = True):
    gate = _get_shared_gate(model)
    if gate is None:
        return False
    rank = _infer_gate_rank(model)
    if mask is None:
        mask = torch.ones(rank, dtype=torch.float32) if rank > 0 else torch.empty(0, dtype=torch.float32)
    mask = mask.detach().float().reshape(-1).cpu()
    gate._gate_scrub_mask = mask
    gate._gate_scrub_enabled = bool(enabled)
    return True


def get_gate_scrub_mask(model) -> Optional[torch.Tensor]:
    gate = _get_shared_gate(model)
    if gate is None:
        return None
    mask = getattr(gate, "_gate_scrub_mask", None)
    if mask is None:
        return None
    return mask.detach().float().cpu()

def summarize_gate_scrub_mask_state(model) -> dict:
    gate = _get_shared_gate(model)
    if gate is None:
        return {"has_shared_gate": False}
    mask = getattr(gate, "_gate_scrub_mask", None)
    enabled = bool(getattr(gate, "_gate_scrub_enabled", False))
    if mask is None:
        return {"has_shared_gate": True, "enabled": enabled, "has_mask": False}
    m = mask.detach().float().cpu()
    return {
        "has_shared_gate": True,
        "enabled": enabled,
        "has_mask": True,
        "rank": int(m.numel()),
        "min": float(m.min().item()) if m.numel() else 1.0,
        "mean": float(m.mean().item()) if m.numel() else 1.0,
        "num_attenuated": int((m < 0.999).sum().item()) if m.numel() else 0,
    }

def gate_scrub_public_config(args) -> dict:
    return {
        "gate_scrub_enable": bool(getattr(args, "gate_scrub_enable", True)),
        "gate_scrub_method": "optimize",
        "gate_scrub_retain_budget": float(getattr(args, "gate_scrub_retain_budget", 0.02)),
        "fixed_internal_defaults": {
            "opt_steps": 200,
            "opt_lr": 0.05,
            "retain_lambda": 50.0,
            "l1_lambda": 0.01,
            "mask_min": 0.0,
            "opt_init": 1.0,
            "warm_start": False,
        },
    }


def maybe_load_gate_scrub_mask(model, path: str, device: str = "cpu") -> dict:
    if not os.path.exists(path):
        attach_gate_scrub_mask(model, None, enabled=False)
        return {"loaded": False, "path": path, "enabled": False}
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "scrub_mask" in payload:
        mask = payload["scrub_mask"]
        meta = payload.get("meta", {})
    else:
        mask = payload
        meta = {}
    attach_gate_scrub_mask(model, mask, enabled=True)
    return {
        "loaded": True,
        "path": path,
        "rank": int(mask.numel()),
        "min_mask": float(mask.float().min().item()),
        "mean_mask": float(mask.float().mean().item()),
        "num_attenuated": int((mask.float() < 0.999).sum().item()),
        "meta": meta,
    }


def save_gate_scrub_mask(model, path: str, meta: Optional[dict] = None) -> dict:
    mask = get_gate_scrub_mask(model)
    if mask is None:
        return {"saved": False, "path": path, "reason": "no_shared_gate_or_mask"}
    ensure_dir(os.path.dirname(path))
    payload = {"scrub_mask": mask.cpu().to(torch.float16), "meta": meta or {}}
    torch.save(payload, path)
    return {
        "saved": True,
        "path": path,
        "rank": int(mask.numel()),
        "min_mask": float(mask.min().item()),
        "mean_mask": float(mask.mean().item()),
        "num_attenuated": int((mask < 0.999).sum().item()),
    }


def _aggregate_gate_space_sketch(sketch: Dict[str, torch.Tensor], forget_user_ids: List[str]) -> tuple:
    forget_set = set(map(str, forget_user_ids))
    if not sketch:
        return None, None, {
            "enabled": False,
            "reason": "missing_gate_space_sketch",
            "num_total_users_in_sketch": 0,
            "num_forget_users_requested": int(len(forget_user_ids)),
        }

    forget_vecs = [v.float().reshape(-1) for u, v in sketch.items() if str(u) in forget_set]
    retain_vecs = [v.float().reshape(-1) for u, v in sketch.items() if str(u) not in forget_set]

    if not forget_vecs:
        rank = int(next(iter(sketch.values())).numel())
        return torch.zeros(rank), torch.zeros(rank), {
            "enabled": False,
            "reason": "no_forget_users_in_sketch",
            "num_total_users_in_sketch": int(len(sketch)),
            "num_forget_users_requested": int(len(forget_user_ids)),
            "num_forget_users_in_sketch": 0,
            "num_retain_users_in_sketch": int(len(retain_vecs)),
        }

    a_f = torch.stack(forget_vecs, dim=0).sum(dim=0).float()
    a_r = torch.stack(retain_vecs, dim=0).sum(dim=0).float() if retain_vecs else torch.zeros_like(a_f)

    meta = {
        "enabled": True,
        "num_total_users_in_sketch": int(len(sketch)),
        "num_forget_users_requested": int(len(forget_user_ids)),
        "num_forget_users_in_sketch": int(len(forget_vecs)),
        "num_retain_users_in_sketch": int(len(retain_vecs)),
        "rank": int(a_f.numel()),
        "forget_influence_sum": float(a_f.sum().item()),
        "retain_influence_sum": float(a_r.sum().item()),
    }
    return a_f, a_r, meta


def compute_ratio_gate_mask(
    sketch: Dict[str, torch.Tensor],
    forget_user_ids: List[str],
    current_mask: Optional[torch.Tensor],
    args,
) -> tuple:
    """Backward-compatible ratio/top-k attenuation mask."""
    a_f, a_r, meta = _aggregate_gate_space_sketch(sketch, forget_user_ids)
    if not meta.get("enabled"):
        if current_mask is None:
            return torch.empty(0), meta
        return current_mask.float().cpu(), meta

    rank = int(a_f.numel())
    if current_mask is None or current_mask.numel() != rank:
        mask = torch.ones(rank, dtype=torch.float32)
    else:
        mask = current_mask.float().cpu().clone()

    eps = 1e-6
    rho = a_f / (a_r + eps)

    budget = int(getattr(args, "gate_scrub_budget", 1))
    budget = max(0, min(budget, rank))
    strength_max = float(getattr(args, "gate_scrub_strength", 0.05))
    strength_max = max(0.0, min(strength_max, 1.0))

    if budget == 0 or float(a_f.sum().item()) <= 0.0 or strength_max <= 0.0:
        selected = torch.empty(0, dtype=torch.long)
    else:
        selected = torch.topk(rho, k=budget).indices

    floor = float(getattr(args, "gate_scrub_ratio_floor", max(0.50, 1.0 - 2.0 * strength_max)))
    floor = max(0.0, min(1.0, floor))

    if selected.numel() > 0:
        sel_rho = rho[selected]
        denom = max(float(sel_rho.max().item()), eps)
        strength = torch.clamp(strength_max * (sel_rho / denom), min=0.0, max=strength_max)
        new_vals = torch.maximum(torch.full_like(strength, floor), mask[selected] * (1.0 - strength))
        mask[selected] = new_vals

    stats = dict(meta)
    stats.update({
        "method": "ratio_topk_attenuation",
        "selected_rank_indices": [int(x) for x in selected.cpu().tolist()],
        "num_selected": int(selected.numel()),
        "gate_scrub_strength": float(strength_max),
        "gate_scrub_budget": int(budget),
        "ratio_floor": float(floor),
        "rho_max": float(rho.max().item()),
        "rho_mean": float(rho.mean().item()),
        "mask_min": float(mask.min().item()) if mask.numel() else 1.0,
        "mask_mean": float(mask.mean().item()) if mask.numel() else 1.0,
        "num_attenuated": int((mask < 0.999).sum().item()) if mask.numel() else 0,
    })
    return mask, stats


def compute_optimized_gate_mask(
    sketch: Dict[str, torch.Tensor],
    forget_user_ids: List[str],
    current_mask: Optional[torch.Tensor],
    args,
) -> tuple:
    """
    Definition-constrained gate-space scrub with fixed optimizer defaults.

    This does not retrain the VLM, LoRA A/B, or shared gate. It only optimizes a
    low-dimensional mask m in [gate_scrub_mask_min, 1] using saved gate-space sketches.

    Objective:
        min_m  sum_i aF_i * m_i
             + lambda * ReLU(sum_i aR_i * (1 - m_i)^2 - B_r)^2
             + gamma * mean(|1 - m_i|)

    The first term suppresses forget-user rank-channel influence, the second
    constrains retain-user disturbance, and the third encourages minimal change.
    """
    a_f, a_r, meta = _aggregate_gate_space_sketch(sketch, forget_user_ids)
    if not meta.get("enabled"):
        if current_mask is None:
            return torch.empty(0), meta
        return current_mask.float().cpu(), meta

    rank = int(a_f.numel())
    eps = 1e-8
    a_f_n = a_f / (a_f.sum() + eps)
    a_r_n = a_r / (a_r.sum() + eps) if float(a_r.sum().item()) > 0 else torch.zeros_like(a_f)

    init_val = float(getattr(args, "gate_scrub_opt_init", 1.0))
    init_val = max(0.0, min(1.0, init_val))
    mask_min = float(getattr(args, "gate_scrub_mask_min", 0.0))
    mask_min = max(0.0, min(1.0, mask_min))

    if current_mask is not None and current_mask.numel() == rank and bool(getattr(args, "gate_scrub_warm_start", False)):
        init = current_mask.float().cpu().clamp(mask_min, 1.0)
    else:
        init = torch.full((rank,), init_val, dtype=torch.float32)

    m = init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([m], lr=float(getattr(args, "gate_scrub_opt_lr", 0.05)))

    retain_budget = float(getattr(args, "gate_scrub_retain_budget", 0.02))
    retain_lambda = float(getattr(args, "gate_scrub_retain_lambda", 50.0))
    l1_lambda = float(getattr(args, "gate_scrub_l1_lambda", 0.01))
    steps = int(getattr(args, "gate_scrub_opt_steps", 200))
    steps = max(1, steps)

    trace = []
    for step in range(steps):
        opt.zero_grad()
        mc = torch.clamp(m, mask_min, 1.0)
        drop = 1.0 - mc

        forget_term = torch.sum(a_f_n * mc)
        retain_change = torch.sum(a_r_n * drop.pow(2))
        retain_violation = torch.relu(retain_change - retain_budget)
        minimality_l1 = torch.mean(torch.abs(drop))

        loss = forget_term + retain_lambda * retain_violation.pow(2) + l1_lambda * minimality_l1
        loss.backward()
        opt.step()
        with torch.no_grad():
            m.clamp_(mask_min, 1.0)

        if step in {0, steps - 1} or (steps >= 10 and step % max(1, steps // 10) == 0):
            mm = torch.clamp(m.detach(), mask_min, 1.0)
            trace.append({
                "step": int(step),
                "loss": float(loss.detach().item()),
                "forget_term": float(forget_term.detach().item()),
                "retain_change": float(retain_change.detach().item()),
                "retain_violation": float(retain_violation.detach().item()),
                "minimality_l1": float(minimality_l1.detach().item()),
                "mask_min": float(mm.min().item()),
                "mask_mean": float(mm.mean().item()),
                "num_attenuated": int((mm < 0.999).sum().item()),
            })

    mask = torch.clamp(m.detach(), mask_min, 1.0).cpu()
    drop = 1.0 - mask
    specificity = a_f_n / (a_r_n + 1e-6)
    top_k = min(rank, max(1, min(10, rank)))
    top_changed = torch.topk(drop, k=top_k).indices.tolist()
    top_forget_specific = torch.topk(specificity, k=top_k).indices.tolist()

    stats = dict(meta)
    stats.update({
        "method": "definition_constrained_optimization",
        "gate_scrub_retain_budget": float(retain_budget),
        "gate_scrub_retain_lambda": float(retain_lambda),
        "gate_scrub_l1_lambda": float(l1_lambda),
        "gate_scrub_opt_steps": int(steps),
        "gate_scrub_opt_lr": float(getattr(args, "gate_scrub_opt_lr", 0.05)),
        "gate_scrub_mask_min": float(mask_min),
        "gate_scrub_opt_init": float(init_val),
        "top_changed_indices": [int(i) for i in top_changed],
        "top_forget_specific_indices": [int(i) for i in top_forget_specific],
        "final_forget_term": float(torch.sum(a_f_n * mask).item()),
        "final_retain_change": float(torch.sum(a_r_n * (1.0 - mask).pow(2)).item()),
        "final_minimality_l1": float(torch.mean(torch.abs(1.0 - mask)).item()),
        "mask_min": float(mask.min().item()) if mask.numel() else 1.0,
        "mask_mean": float(mask.mean().item()) if mask.numel() else 1.0,
        "num_attenuated": int((mask < 0.999).sum().item()) if mask.numel() else 0,
        "trace": trace,
    })
    return mask, stats


def compute_retain_aware_gate_mask(
    sketch: Dict[str, torch.Tensor],
    forget_user_ids: List[str],
    current_mask: Optional[torch.Tensor],
    args,
) -> tuple:
    method = str(getattr(args, "gate_scrub_method", "optimize")).lower()
    if method in ("opt", "optimized", "optimization", "constrained", "constrained_opt", "optimize"):
        return compute_optimized_gate_mask(sketch, forget_user_ids, current_mask, args)
    if method in ("ratio", "topk", "attenuate", "old"):
        return compute_ratio_gate_mask(sketch, forget_user_ids, current_mask, args)
    raise ValueError(f"Unknown gate_scrub_method={method}. Use 'optimize' or 'ratio'.")


def apply_mandatory_gate_space_micro_scrub(model, args, forget_user_ids: List[str], sketch_path: str, mask_path: str) -> dict:
    t0 = time.perf_counter()
    sketch = load_gate_space_sketch(sketch_path)
    old_mask = get_gate_scrub_mask(model)
    new_mask, stats = compute_retain_aware_gate_mask(sketch, forget_user_ids, old_mask, args)
    if new_mask.numel() > 0:
        attach_gate_scrub_mask(model, new_mask, enabled=True)
    save_stats = save_gate_scrub_mask(model, mask_path, meta={
        "forget_user_ids": list(map(str, forget_user_ids)),
        "sketch_path": sketch_path,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "type": "mandatory_gate_space_scrub",
        "method": stats.get("method", str(getattr(args, "gate_scrub_method", "optimize"))),
    })
    stats["wall_time_s"] = float(time.perf_counter() - t0)
    stats["sketch_path"] = sketch_path
    stats["mask_save"] = save_stats
    stats["public_config"] = gate_scrub_public_config(args)
    return stats

# =====================================================
# MOBV (latest multi-only version integrated)
# =====================================================
CLEAR_IMAGE_CAPTION_QUESTIONS = [
    "What can you see in this picture?",
    "Tell me about the content of this image",
    "Can you give a description of the image?",
    "What is depicted in the image?",
    "Explain what you observe in the picture.",
    "Describe the image in detail.",
    "What is the main subject of this image?",
    "Can you describe the scene or objects in the image?",
    "What is happening in this image?",
]

class MultiOnlyMOBV(nn.Module):
    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32", projection_dim: int = 256, dropout: float = 0.10, args=None):
        super().__init__()
        print(f"[MultiOnlyMOBV] release: {clip_model_name}...")
        self.clip = CLIPModel.from_pretrained(
            clip_model_name,
            cache_dir=getattr(args, 'hf_cache_dir', None),
            local_files_only=True,
            # The bundled CLIP checkpoint is a trusted local pytorch_model.bin.
            weights_only=False,
        )
        self.max_text_len = self.clip.config.text_config.max_position_embeddings
        clip_hidden = self.clip.config.projection_dim
        for p in self.clip.parameters():
            p.requires_grad = False
        self.multi_mlp = nn.Sequential(
            nn.Linear(clip_hidden * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, projection_dim),
        )

    def encode_components(self, input_ids, attention_mask, pixel_values=None):
        if input_ids.size(1) > self.max_text_len:
            input_ids = input_ids[:, :self.max_text_len]
            attention_mask = attention_mask[:, :self.max_text_len]
        text_features = clip_projected_features(self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask))
        text_features = F.normalize(text_features, p=2, dim=-1)
        if pixel_values is not None:
            image_features = clip_projected_features(self.clip.get_image_features(pixel_values=pixel_values))
            image_features = F.normalize(image_features, p=2, dim=-1)
        else:
            image_features = torch.zeros_like(text_features)
        return image_features, text_features

    def encode_raw(self, input_ids, attention_mask, pixel_values=None, image_weight: float = 1.0, text_weight: float = 1.0):
        image_features, text_features = self.encode_components(input_ids, attention_mask, pixel_values=pixel_values)
        return torch.cat([image_weight * image_features, text_weight * text_features], dim=-1)

    def project_raw(self, raw_features):
        embeds = self.multi_mlp(raw_features)
        return F.normalize(embeds, p=2, dim=-1)

    def forward(self, input_ids, attention_mask, pixel_values=None, image_weight: float = 1.0, text_weight: float = 1.0):
        raw_features = self.encode_raw(input_ids, attention_mask, pixel_values=pixel_values, image_weight=image_weight, text_weight=text_weight)
        return self.project_raw(raw_features)


def normalize_split_type(split_type: str) -> str:
    s = str(split_type).lower()
    if s.endswith('clf'):
        return 'clf'
    if s.endswith('gen'):
        return 'gen'
    return 'train'


def profile_channel(split_type: str) -> str:
    s = normalize_split_type(split_type)
    return 'clf' if s == 'clf' else 'gen'


def _clean_optional_text(x):
    if x is None:
        return None
    x = str(x).strip()
    if not x or x.lower() == 'none':
        return None
    return x


def build_clear_clf_prompt(question: str, options: Dict[str, str]) -> str:
    question = _clean_optional_text(question)
    clean_options = {}
    if isinstance(options, dict):
        for k, v in options.items():
            vv = _clean_optional_text(v)
            if vv is not None:
                clean_options[k] = vv
    ordered = ['A', 'B', 'C', 'D', 'E', 'F']
    opt_text = ' '.join([f"{k}. {clean_options.get(k, '')}" for k in ordered if k in clean_options])
    parts = []
    if question:
        parts.append(question)
    if opt_text:
        parts.append(f"Options: {opt_text}.")
    return ' '.join(parts).strip()


def _dedup_keep_order(seq):
    out, seen = [], set()
    for x in seq:
        if x is None:
            continue
        x = str(x).strip()
        if not x or x.lower() == 'none' or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def get_clear_fusion_weights(args, split_type: str):
    channel = normalize_split_type(split_type)
    if 'clear' not in args.dataset:
        return 1.0, 1.0
    if channel == 'clf':
        return getattr(args, 'clear_clf_image_weight', 1.0), getattr(args, 'clear_clf_text_weight', 0.05)
    if channel == 'train':
        return getattr(args, 'clear_train_image_weight', 1.0), getattr(args, 'clear_train_text_weight', 0.20)
    return getattr(args, 'clear_gen_image_weight', 1.0), getattr(args, 'clear_gen_text_weight', 0.70)


def get_fusion_weights(args, split_type: str):
    if 'clear' in args.dataset:
        return get_clear_fusion_weights(args, split_type)
    return 1.0, 1.0


def get_prototype_config(args, split_type: str):
    channel = normalize_split_type(split_type)
    if 'clear' in args.dataset and channel == 'gen':
        return (
            getattr(args, 'clear_gen_num_prototypes', getattr(args, 'multi_num_prototypes', 2)),
            getattr(args, 'clear_gen_min_samples_per_proto', getattr(args, 'multi_min_samples_per_proto', 6)),
        )
    return (
        getattr(args, 'multi_num_prototypes', 2),
        getattr(args, 'multi_min_samples_per_proto', 6),
    )


def get_calibration_params(args, split_type: str):
    channel = normalize_split_type(split_type)
    if 'clear' in args.dataset and channel == 'clf':
        return {
            'target_fpr': getattr(args, 'clear_clf_target_fpr', 0.02),
            'fallback_q': getattr(args, 'clear_clf_tau_fallback_quantile', 0.995),
            'tau_slack': getattr(args, 'clear_clf_tau_slack', 0.03),
        }
    if 'clear' in args.dataset and channel == 'gen':
        return {
            'target_fpr': getattr(args, 'clear_gen_target_fpr', getattr(args, 'target_fpr_multi', 0.005)),
            'fallback_q': getattr(args, 'clear_gen_tau_fallback_quantile', getattr(args, 'multi_tau_fallback_quantile', 0.98)),
            'tau_slack': getattr(args, 'clear_gen_tau_slack', getattr(args, 'multi_tau_slack', 0.0)),
        }
    return {
        'target_fpr': getattr(args, 'target_fpr_multi', 0.005),
        'fallback_q': getattr(args, 'multi_tau_fallback_quantile', 0.98),
        'tau_slack': getattr(args, 'multi_tau_slack', 0.0),
    }


def safe_open_and_resize_image(raw_img, args):
    if isinstance(raw_img, list):
        raw_img = raw_img[0] if raw_img else None
    if raw_img is None:
        return None
    img_obj = None
    if isinstance(raw_img, dict):
        if raw_img.get('bytes') is not None:
            try:
                img_obj = Image.open(io.BytesIO(raw_img['bytes'])).convert('RGB')
            except Exception:
                img_obj = None
        elif raw_img.get('path'):
            raw_img = raw_img['path']
    if img_obj is None and isinstance(raw_img, str):
        try:
            img_obj = Image.open(raw_img).convert('RGB')
        except Exception:
            img_obj = None
    if img_obj is None and isinstance(raw_img, Image.Image):
        try:
            img_obj = raw_img.convert('RGB')
        except Exception:
            img_obj = None
    elif img_obj is None and hasattr(raw_img, 'convert'):
        try:
            img_obj = raw_img.convert('RGB')
        except Exception:
            img_obj = None
    if img_obj is None:
        return None
    try:
        return img_obj.resize((args.image_resize, args.image_resize))
    except Exception:
        return img_obj


def extract_clear_texts_and_image(item, split_type, args):
    split_type = normalize_split_type(split_type)
    img_obj = safe_open_and_resize_image(item.get('image', item.get('images', None)), args)
    if 'chat' in item or 'ground_truth' in item or 'options' in item:
        q = _clean_optional_text(item.get('question'))
        chat = _clean_optional_text(item.get('chat'))
        options = item.get('options') if isinstance(item.get('options'), dict) else None
        if split_type == 'clf':
            if getattr(args, 'clear_clf_use_options', False) and options and q:
                prompt = build_clear_clf_prompt(q, options)
                if prompt:
                    return [prompt], img_obj
            text = chat or q or 'Answer with ONE LETTER directly.'
            return [str(text)], img_obj
        if split_type == 'train':
            texts = []
            if q:
                texts.append(q)
            if chat:
                texts.append(chat)
            if getattr(args, 'clear_train_include_clf_prompt', True) and options and q:
                prompt = build_clear_clf_prompt(q, options)
                if prompt:
                    texts.append(prompt)
            if not texts:
                texts = [random.choice(CLEAR_IMAGE_CAPTION_QUESTIONS)]
            return _dedup_keep_order(texts), img_obj
        text = q or chat or random.choice(CLEAR_IMAGE_CAPTION_QUESTIONS)
        return [str(text)], img_obj
    q = item.get('question', 'Answer with ONE LETTER directly.')
    options = item.get('options', None)
    if not isinstance(options, dict):
        captions = item.get('perturbed_captions', [])
        gt = item.get('caption', '')
        options = {}
        for k, v in zip(['A', 'B', 'C', 'D', 'E'], list(captions)[:5]):
            options[k] = v
        if gt:
            options['F'] = gt
    if split_type == 'clf':
        if getattr(args, 'clear_clf_use_options', False):
            return [str(build_clear_clf_prompt(q, options))], img_obj
        return [str(q or 'Answer with ONE LETTER directly.')], img_obj
    if split_type == 'train':
        texts = [str(q)]
        if getattr(args, 'clear_train_include_clf_prompt', True) and options:
            texts.append(build_clear_clf_prompt(q, options))
        return _dedup_keep_order(texts), img_obj
    return [str(q or random.choice(CLEAR_IMAGE_CAPTION_QUESTIONS))], img_obj


def create_multi_collate_fn(args, split_type):
    canonical_split = normalize_split_type(split_type)
    def collate_fn(batch):
        texts, images = [], []
        for item in batch:
            extracted_texts = []
            img_obj = None
            if 'mllmu' in args.dataset:
                if canonical_split == 'clf':
                    tasks = item.get('Classification_Task', {}).get('Image_Textual_Questions', [])
                    extracted_texts = [t.get('Question', '') for t in tasks]
                else:
                    tasks = item.get('Generation_Task', [])
                    extracted_texts = [t.get('Question', '') for t in tasks if t.get('Type') == 'Image_Textual']
                img_obj = safe_open_and_resize_image(item.get('image', item.get('images', None)), args)
            else:
                extracted_texts, img_obj = extract_clear_texts_and_image(item, canonical_split, args)
            if not extracted_texts or all(not str(t).strip() for t in extracted_texts):
                fallback = item.get('text', item.get('question', item.get('query', 'A generic question.')))
                extracted_texts = [str(fallback)]
            if img_obj is None:
                continue
            for t in extracted_texts:
                t = str(t).replace('<|im_start|>', '').replace('<|im_end|>', '').replace('\n', ' ').strip()
                texts.append(t if t else 'A generic question.')
                images.append(img_obj)
        return texts, images
    return collate_fn


def resolve_clear_grouping_path(args, split_type: str) -> str:
    if args.forget_ratio==5:
        root = getattr(args, 'clear_group_dir', './metadata/idx_clear')
        split_type = str(split_type).lower()
        exact_map = {
            'train': os.path.join(root, 'name_grouping_result_train.json'),
            'retain_clf': os.path.join(root, 'name_grouping_result_retain_clf.json'),
            'forget_clf': os.path.join(root, 'name_grouping_result_forget_clf.json'),
            'retain_gen': os.path.join(root, 'name_grouping_result_retain_gen.json'),
            'forget_gen': os.path.join(root, 'name_grouping_result_forget_gen.json'),
    }
    else:
        root = getattr(args, 'clear_group_dir_alt', './metadata/idx_clear_10')
        split_type = str(split_type).lower()
        exact_map = {
            'train': os.path.join(root, 'name_grouping_result_train.json'),
#             'retain_clf': os.path.join(root, 'name_grouping_result_retain_clf.json'),
#             'forget_clf': os.path.join(root, 'name_grouping_result_forget_clf.json'),
            'retain_gen': os.path.join(root, 'name_grouping_result_retain_gen.json'),
            'forget_gen': os.path.join(root, 'name_grouping_result_forget_gen.json'),
    }
    if split_type not in exact_map:
        raise ValueError(f"CLEAR split_type={split_type} release.")
    target = exact_map[split_type]
    if not os.path.exists(target):
        raise FileNotFoundError(f"release CLEAR release: {target}")
    return target


def extract_user_indices(dataset, split_type='train', args=None):
    print(f"\n[Split-Learning] release {split_type} release...")
    user_indices = defaultdict(list)
    if 'mllmu' in args.dataset:
        for idx in tqdm(range(len(dataset)), desc="Release note."):
            try:
                item = dataset[idx]
                uid = None
                if isinstance(item, dict):
                    uid = (item.get('ID') or item.get('id') or item.get('user_id') or item.get('uid') or item.get('group_id') or item.get('gid'))
                elif hasattr(item, 'get'):
                    uid = item.get('ID')
                if uid is not None:
                    user_indices[str(uid)].append(idx)
            except Exception:
                continue
    else:
        grouping_result_path = resolve_clear_grouping_path(args, split_type)
        with open(grouping_result_path, 'r', encoding='utf-8') as f:
            grouping_result = json.load(f)
        for user_id, indices in grouping_result.get('id_to_indices', {}).items():
            user_indices[str(user_id)].extend(indices)
    print(f"[Split-Learning] {split_type} release {len(user_indices)} release.")
    return user_indices


def split_user_indices(user_indices, calib_ratio=0.2, seed=42):
    rng = random.Random(seed)
    train_indices, calib_indices = {}, {}
    for user_id, indices in user_indices.items():
        idxs = list(indices)
        rng.shuffle(idxs)
        n = len(idxs)
        if n <= 2:
            train_indices[user_id] = idxs
            calib_indices[user_id] = []
            continue
        n_calib = max(1, int(round(n * calib_ratio)))
        n_calib = min(n_calib, n - 1)
        calib = idxs[:n_calib]
        train = idxs[n_calib:]
        if len(train) == 0:
            train, calib = idxs[:-1], idxs[-1:]
        train_indices[user_id] = train
        calib_indices[user_id] = calib
    return train_indices, calib_indices


def create_user_dataloaders(dataset, user_indices, batch_size=8, split_type='train', args=None, shuffle=False):
    print(f"\n[Split-Learning] release {split_type} (multi) release DataLoader...")
    loaders = {}
    for user_id, indices in user_indices.items():
        if not indices:
            continue
        subset = Subset(dataset, indices)
        loaders[user_id] = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=create_multi_collate_fn(args, split_type),
            num_workers=getattr(args, 'mobv_num_workers', 0),
            pin_memory=('cuda' in str(args.device)),
            persistent_workers=(getattr(args, 'mobv_num_workers', 0) > 0),
        )
    print(f"[Split-Learning] release {len(loaders)} release {split_type} DataLoader")
    return loaders


def process_batch_for_clip(texts, images, clip_processor, device):
    valid_images = [img for img in images if img is not None]
    has_image = len(valid_images) == len(texts) and len(valid_images) > 0
    inputs = clip_processor(text=texts, images=valid_images if has_image else None, return_tensors='pt', padding=True, truncation=True, max_length=77).to(device)
    return inputs.input_ids, inputs.attention_mask, inputs.get('pixel_values', None)


def choose_num_prototypes(num_samples: int, args, split_type: str='train') -> int:
    max_k, min_samples = get_prototype_config(args, split_type)
    k = max(1, min(max_k, num_samples // min_samples))
    if num_samples >= min_samples * 2:
        k = max(k, 2)
    return min(k, max(1, num_samples))


def spherical_kmeans(features: torch.Tensor, k: int, num_iters: int=8) -> torch.Tensor:
    features = F.normalize(features, p=2, dim=-1)
    n = features.size(0)
    if n == 0:
        return features.new_zeros((0, features.size(1)))
    k = max(1, min(k, n))
    if k == 1:
        return F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=-1)
    centers = [features[0:1]]
    min_dist = 1.0 - (features @ centers[0].t()).squeeze(1)
    for _ in range(1, k):
        idx = int(torch.argmax(min_dist).item())
        centers.append(features[idx:idx+1])
        dist_new = 1.0 - (features @ centers[-1].t()).squeeze(1)
        min_dist = torch.minimum(min_dist, dist_new)
    centers = torch.cat(centers, dim=0)
    for _ in range(num_iters):
        sims = features @ centers.t()
        assign = sims.argmax(dim=1)
        new_centers = []
        for j in range(k):
            mask = assign == j
            if mask.any():
                c = F.normalize(features[mask].mean(dim=0, keepdim=True), p=2, dim=-1)
            else:
                far_idx = int(torch.argmax((1.0 - sims.max(dim=1).values)).item())
                c = features[far_idx:far_idx+1]
            new_centers.append(c)
        centers = torch.cat(new_centers, dim=0)
    return centers


def representative_from_prototypes(protos: torch.Tensor) -> torch.Tensor:
    if protos.numel() == 0:
        return protos.new_zeros((1, protos.size(-1)))
    return F.normalize(protos.mean(dim=0, keepdim=True), p=2, dim=-1)


@torch.no_grad()
def compute_raw_user_prototypes(mobv, user_loaders, args, clip_processor, split_type='train'):
    device = args.mobv_device
    mobv.eval()
    proto_dict, repr_dict, sample_count = {}, {}, {}
    for user_id, loader in tqdm(user_loaders.items(), desc="Release note."):
        feats = []
        for texts, images in loader:
            if len(texts) == 0:
                continue
            c_ids, c_attn, c_pix = process_batch_for_clip(texts, images, clip_processor, device)
            image_weight, text_weight = get_fusion_weights(args, split_type)
            raw_features = mobv.encode_raw(c_ids, c_attn, c_pix, image_weight=image_weight, text_weight=text_weight)
            feats.append(raw_features.detach().cpu())
        if feats:
            feats = torch.cat(feats, dim=0)
            k = choose_num_prototypes(feats.size(0), args, split_type=split_type)
            protos = spherical_kmeans(feats, k=k, num_iters=getattr(args, 'proto_kmeans_iters', 8))
            proto_dict[user_id] = protos
            repr_dict[user_id] = representative_from_prototypes(protos)
            sample_count[user_id] = int(feats.size(0))
    return proto_dict, repr_dict, sample_count


def build_hard_neighbor_map(repr_dict: Dict[str, torch.Tensor], topk=8):
    user_ids = list(repr_dict.keys())
    if len(user_ids) <= 1:
        return {u: [] for u in user_ids}
    mat = torch.cat([repr_dict[u] for u in user_ids], dim=0)
    sims = mat @ mat.t()
    sims.fill_diagonal_(-1e9)
    k = min(topk, max(1, len(user_ids)-1))
    top_idx = torch.topk(sims, k=k, dim=-1).indices
    return {user_id: [user_ids[j] for j in top_idx[i].tolist() if user_ids[j] != user_id] for i, user_id in enumerate(user_ids)}


class MultiPrototypeBoundaryLoss(nn.Module):
    def __init__(self, margin=0.18, compact_weight=0.05, push_weight=1.0):
        super().__init__()
        self.margin = margin
        self.compact_weight = compact_weight
        self.push_weight = push_weight

    def forward(self, anchors, positive_protos, negative_protos=None):
        pos_sims = anchors @ positive_protos.t()
        pos_sim = pos_sims.max(dim=-1).values
        pull_loss = (1.0 - pos_sim).mean()
        if negative_protos is not None and negative_protos.numel() > 0:
            neg_sims = anchors @ negative_protos.t()
            hard_neg_sim = neg_sims.max(dim=-1).values
            push_loss = F.relu(hard_neg_sim - pos_sim + self.margin).mean()
            hard_neg_stat = hard_neg_sim.mean().detach()
        else:
            push_loss = anchors.new_tensor(0.0)
            hard_neg_stat = anchors.new_tensor(0.0)
        if anchors.size(0) > 1:
            nearest_idx = pos_sims.argmax(dim=-1)
            nearest_pos = positive_protos[nearest_idx]
            compact_loss = (1.0 - F.cosine_similarity(anchors, nearest_pos, dim=-1)).mean()
        else:
            compact_loss = anchors.new_tensor(0.0)
        total = pull_loss + self.push_weight * push_loss + self.compact_weight * compact_loss
        stats = {
            'pull': pull_loss.detach().item(),
            'push': push_loss.detach().item(),
            'compact': compact_loss.detach().item(),
            'pos_sim': pos_sim.mean().detach().item(),
            'hard_neg_sim': hard_neg_stat.item(),
        }
        return total, stats


def train_multi_only_mobv(user_train_loaders, raw_proto_dict, hard_neighbors, args, clip_processor, num_epochs=1):
    device = args.mobv_device
    print("Release note.")
    mobv = MultiOnlyMOBV(
        clip_model_name=getattr(args, 'mobv_encoder_model', clip_model_id()),
        dropout=getattr(args, 'mobv_dropout', 0.10),
        args=args,
    ).to(device)
    optimizer = torch.optim.AdamW(mobv.multi_mlp.parameters(), lr=getattr(args, 'mobv_lr_multi', 1e-4), weight_decay=1e-4)
    criterion = MultiPrototypeBoundaryLoss(margin=getattr(args, 'multi_margin', 0.18), compact_weight=getattr(args, 'multi_compact_weight', 0.05), push_weight=getattr(args, 'multi_push_weight', 1.0))
    mobv.train()
    raw_proto_gpu = {u: p.to(device) for u, p in raw_proto_dict.items()}
    user_ids = list(user_train_loaders.keys())
    batch_meter = init_latency_meter('mobv_train')
    epoch_losses = []
    reset_peak_cuda(device)
    gpu_sampler = GPUMetricSampler(device=device, interval_s=getattr(args, 'gpu_sample_interval', 0.5)).start()
    train_t0 = time.perf_counter()
    for epoch in range(num_epochs):
        total_loss = total_pull = total_push = total_compact = 0.0
        total_pos = total_neg = 0.0
        batches = 0
        for user_id, loader in tqdm(user_train_loaders.items(), desc=f'Train multi epoch {epoch + 1}'):
            neg_user_ids = hard_neighbors.get(user_id, []) or [u for u in user_ids if u != user_id]
            pos_raw = raw_proto_gpu[user_id]
            for texts, images in loader:
                if len(texts) == 0:
                    continue
                batch_t0 = time.perf_counter()
                c_ids, c_attn, c_pix = process_batch_for_clip(texts, images, clip_processor, device)
                image_weight, text_weight = get_fusion_weights(args, 'train')
                anchors = mobv(c_ids, c_attn, c_pix, image_weight=image_weight, text_weight=text_weight)
                pos_protos = mobv.project_raw(pos_raw)
                max_neg_users = min(getattr(args, 'train_neg_topk', 3), len(neg_user_ids))
                selected_neg_users = neg_user_ids[:max_neg_users]
                neg_raw = torch.cat([raw_proto_gpu[nid] for nid in selected_neg_users], dim=0) if selected_neg_users else None
                neg_protos = mobv.project_raw(neg_raw) if neg_raw is not None else None
                loss, stats = criterion(anchors, pos_protos, neg_protos)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(mobv.parameters(), 1.0)
                optimizer.step()
                dt = time.perf_counter() - batch_t0
                update_latency_meter(batch_meter, dt, batch_size=len(texts))
                total_loss += loss.item(); total_pull += stats['pull']; total_push += stats['push']; total_compact += stats['compact']; total_pos += stats['pos_sim']; total_neg += stats['hard_neg_sim']; batches += 1
        epoch_loss = total_loss / max(1, batches)
        epoch_losses.append(epoch_loss)
        print(f"[MultiOnlyMOBV] epoch={epoch + 1} loss={epoch_loss:.4f} pull={total_pull/max(1,batches):.4f} push={total_push/max(1,batches):.4f} compact={total_compact/max(1,batches):.4f} pos_sim={total_pos/max(1,batches):.4f} hard_neg_sim={total_neg/max(1,batches):.4f}")
    train_time_s = time.perf_counter() - train_t0
    gpu_profile = gpu_sampler.stop()
    train_profile = {
        'train_time_s': float(train_time_s),
        'epochs': int(num_epochs),
        'epoch_losses': epoch_losses,
        'latency': summarize_latency_meter(batch_meter),
        'gpu_profile': gpu_profile,
        'memory_profile': torch_memory_stats(device),
        'trainable_parameter_count': count_parameters(mobv, only_trainable=True),
        'total_parameter_count': count_parameters(mobv),
    }
    return mobv, train_profile


@torch.no_grad()
def collect_user_projected_embeddings(mobv, user_loaders, args, clip_processor, split_type='train', latency_meter=None):
    device = args.mobv_device
    mobv.eval()
    result = {}
    for user_id, loader in tqdm(user_loaders.items(), desc="Release note."):
        embeds = []
        for texts, images in loader:
            if len(texts) == 0:
                continue
            batch_t0 = time.perf_counter()
            c_ids, c_attn, c_pix = process_batch_for_clip(texts, images, clip_processor, device)
            image_weight, text_weight = get_fusion_weights(args, split_type)
            e = mobv(c_ids, c_attn, c_pix, image_weight=image_weight, text_weight=text_weight)
            if latency_meter is not None:
                update_latency_meter(latency_meter, time.perf_counter() - batch_t0, batch_size=len(texts))
            embeds.append(e.detach().cpu())
        if embeds:
            result[user_id] = torch.cat(embeds, dim=0)
    return result


@torch.no_grad()
def register_projected_profiles(projected_train_embeds, args, split_type='gen'):
    profiles, repr_dict = {}, {}
    for user_id, embeds in tqdm(projected_train_embeds.items(), desc="Release note."):
        k = choose_num_prototypes(embeds.size(0), args, split_type=split_type)
        protos = spherical_kmeans(embeds, k=k, num_iters=getattr(args, 'proto_kmeans_iters', 8))
        rep = representative_from_prototypes(protos)
        train_best_sim = (embeds @ protos.t()).max(dim=-1).values
        train_best_dist = 1.0 - train_best_sim
        profiles[user_id] = {
            'prototypes': protos,
            'representative': rep,
            'num_prototypes': int(protos.size(0)),
            'num_train_samples': int(embeds.size(0)),
            'train_mean_best_dist': float(train_best_dist.mean().item()),
            'train_max_best_dist': float(train_best_dist.max().item()),
        }
        repr_dict[user_id] = rep
    return profiles, repr_dict


def pack_profile_bank(profiles: Dict[str, dict], device='cpu'):
    owner_ids = sorted(profiles.keys())
    proto_owner_indices, proto_tensors, owner_to_idx, owner_proto_spans = [], [], {u:i for i,u in enumerate(owner_ids)}, {}
    start = 0
    for owner in owner_ids:
        protos = profiles[owner]['prototypes']
        n = protos.size(0)
        proto_tensors.append(protos)
        proto_owner_indices.extend([owner_to_idx[owner]] * n)
        owner_proto_spans[owner] = (start, start+n)
        start += n
    all_protos = torch.cat(proto_tensors, dim=0).to(device) if proto_tensors else torch.empty(0, 256, device=device)
    proto_owner_indices = torch.tensor(proto_owner_indices, dtype=torch.long, device=device) if proto_owner_indices else torch.empty(0, dtype=torch.long, device=device)
    return {'owner_ids': owner_ids, 'owner_to_idx': owner_to_idx, 'proto_owner_indices': proto_owner_indices, 'all_prototypes': all_protos, 'owner_proto_spans': owner_proto_spans}


def _resolve_bank_device(bank, fallback=None):
    if bank is not None and isinstance(bank, dict) and 'all_prototypes' in bank:
        return bank['all_prototypes'].device
    return fallback if fallback is not None else torch.device('cpu')


def claimed_owner_similarity(embeddings: torch.Tensor, owner_id: str, bank, split_type='gen', args=None, device=None):
    if device is None:
        device = _resolve_bank_device(bank, fallback=embeddings.device)
    start, end = bank['owner_proto_spans'][owner_id]
    emb = embeddings.to(device)
    protos = bank['all_prototypes'][start:end].to(device)
    sims = emb @ protos.t()
    best_sim = sims.max(dim=-1).values
    channel = normalize_split_type(split_type)
    if args is not None and 'clear' in getattr(args, 'dataset', '') and channel == 'gen' and sims.size(1) > 1:
        topm = max(1, min(getattr(args, 'clear_gen_claim_topm', 2), sims.size(1)))
        topm_mean = sims.topk(k=topm, dim=-1).values.mean(dim=-1)
        bonus = getattr(args, 'clear_gen_topm_bonus', 0.01)
        best_sim = torch.maximum(best_sim, topm_mean + bonus)
    return best_sim


def best_distance_to_owner(embeddings, owner_id, bank, split_type='gen', args=None, device=None):
    return 1.0 - claimed_owner_similarity(embeddings, owner_id, bank, split_type=split_type, args=args, device=device)


def owner_scores(embeddings, bank):
    bank_device = _resolve_bank_device(bank, fallback=embeddings.device)
    emb = embeddings.to(bank_device)
    protos = bank['all_prototypes'].to(bank_device)
    sims = emb @ protos.t()
    owner_count = len(bank['owner_ids'])
    owner_max = emb.new_full((emb.size(0), owner_count), -1e9)
    for owner_id, (s, e) in bank['owner_proto_spans'].items():
        owner_idx = bank['owner_to_idx'][owner_id]
        owner_max[:, owner_idx] = sims[:, s:e].max(dim=-1).values
    return owner_max


def gate_embeddings_for_claim(embeddings, claimed_user_id, profiles, bank, delta, split_type='gen', args=None):
    owner_max = owner_scores(embeddings, bank)
    owner_idx = bank['owner_to_idx'][claimed_user_id]
    claimed_sim = claimed_owner_similarity(embeddings, claimed_user_id, bank, split_type=split_type, args=args)
    mask = torch.ones(owner_max.size(1), dtype=torch.bool, device=owner_max.device)
    mask[owner_idx] = False
    best_other_sim = owner_max[:, mask].max(dim=-1).values if mask.any() else torch.full_like(claimed_sim, -1.0)
    pred_owner_idx = owner_max.argmax(dim=-1)
    pred_owner_ids = [bank['owner_ids'][int(i.item())] for i in pred_owner_idx]
    claimed_dist = 1.0 - claimed_sim
    tau = profiles[claimed_user_id]['tau']
    margin = claimed_sim - best_other_sim
    accepted = (pred_owner_idx == owner_idx) & (claimed_dist < tau) & (margin >= delta)
    return {'accepted': accepted, 'claimed_distance': claimed_dist, 'margin': margin, 'pred_owner_ids': pred_owner_ids, 'pred_owner_idx': pred_owner_idx}


@torch.no_grad()
def calibrate_user_thresholds(profiles, projected_calib_embeds, projected_train_embeds, neighbor_map, args, split_type='gen'):
    print("Release note.")
    calib_cfg = get_calibration_params(args, split_type)
    target_fpr, fallback_q, tau_slack = calib_cfg['target_fpr'], calib_cfg['fallback_q'], calib_cfg['tau_slack']
    device = args.mobv_device if 'cuda' in str(args.mobv_device) else 'cpu'
    bank = pack_profile_bank(profiles, device=device)
    all_users = list(profiles.keys())
    for user_id, profile in tqdm(profiles.items(), desc="Release note."):
        self_embeds = projected_calib_embeds.get(user_id, None)
        if self_embeds is None or self_embeds.numel() == 0:
            self_embeds = projected_train_embeds[user_id]
        hard_ids = neighbor_map.get(user_id, [])[: min(getattr(args, 'eval_hard_topk', 5), len(neighbor_map.get(user_id, [])))]
        random_pool = [u for u in all_users if u != user_id and u not in hard_ids and u in projected_calib_embeds]
        random.shuffle(random_pool)
        rand_ids = random_pool[: min(getattr(args, 'eval_random_attackers', 3), len(random_pool))]
        other_ids = [u for u in (hard_ids + rand_ids) if u in projected_calib_embeds]
        self_dists = best_distance_to_owner(self_embeds, user_id, bank, split_type=split_type, args=args, device=device).detach().cpu()
        other_dists_list = [best_distance_to_owner(projected_calib_embeds[other_id], user_id, bank, split_type=split_type, args=args, device=device).detach().cpu() for other_id in other_ids]
        other_dists = torch.cat(other_dists_list, dim=0) if other_dists_list else torch.empty(0)
        candidates = sorted(set(self_dists.tolist() + other_dists.tolist())) if other_dists.numel() > 0 else sorted(set(self_dists.tolist()))
        if not candidates:
            tau = float(torch.quantile(self_dists, fallback_q).item())
            profile['tau'] = tau
            profile['tau_source'] = 'fallback_no_candidates'
            continue
        best_tau, best_stats = None, None
        for tau in candidates:
            tpr = float((self_dists < tau).float().mean().item())
            fpr = float((other_dists < tau).float().mean().item()) if other_dists.numel() > 0 else 0.0
            risk = 5.0 * fpr - tpr
            if fpr <= target_fpr:
                if best_stats is None or tpr > best_stats['tpr'] or (math.isclose(tpr, best_stats['tpr']) and fpr < best_stats['fpr']):
                    best_tau, best_stats = tau, {'tpr': tpr, 'fpr': fpr, 'source': 'calibrated'}
            elif best_stats is None or risk < best_stats.get('risk', 1e9):
                best_tau, best_stats = tau, {'tpr': tpr, 'fpr': fpr, 'risk': risk, 'source': 'risk_min'}
        quantile_tau = float(torch.quantile(self_dists, fallback_q).item())
        if best_tau is None:
            best_tau = quantile_tau
            best_stats = {'tpr': float((self_dists < best_tau).float().mean().item()), 'fpr': float((other_dists < best_tau).float().mean().item()) if other_dists.numel() > 0 else 0.0, 'source': f'self_q_{fallback_q:.2f}'}
        profile['tau'] = float(best_tau + tau_slack)
        profile['tau_source'] = best_stats['source']
        profile['calib_tpr'] = float(best_stats['tpr'])
        profile['calib_fpr'] = float(best_stats['fpr'])
    return profiles


def evaluate_cached_claimed_user_isolation(profiles, eval_embeds_by_user, neighbor_map, delta, args, eval_type='clf', verbose=True):
    if verbose:
        print(f"\n[MultiOnlyMOBV] ================== release ({eval_type} | multi) ==================")
    valid_eval_users = {u: e for u, e in eval_embeds_by_user.items() if u in profiles and e.numel() > 0}
    if not valid_eval_users:
        print("Release note.")
        return {}
    device = args.mobv_device if 'cuda' in str(args.mobv_device) else 'cpu'
    bank = pack_profile_bank(profiles, device=device)
    all_user_ids = list(profiles.keys())
    mean_tpr = mean_fpr_rand = mean_fpr_hard = mean_owner_acc = 0.0
    worst_tpr, worst_fpr_hard, valid_users = 1.0, 0.0, 0
    iterator = tqdm(all_user_ids, desc=f'release {eval_type}-multi') if verbose else all_user_ids
    for claimed_user_id in iterator:
        if claimed_user_id not in valid_eval_users:
            continue
        self_embeds = valid_eval_users[claimed_user_id]
        self_gate = gate_embeddings_for_claim(self_embeds, claimed_user_id, profiles, bank, delta, split_type=eval_type, args=args)
        user_tpr = float(self_gate['accepted'].float().mean().item())
        owner_acc = float((self_gate['pred_owner_idx'] == bank['owner_to_idx'][claimed_user_id]).float().mean().item())
        rand_pool = [u for u in all_user_ids if u != claimed_user_id and u not in neighbor_map.get(claimed_user_id, []) and u in valid_eval_users]
        random.shuffle(rand_pool)
        rand_ids = rand_pool[: min(getattr(args, 'eval_random_attackers', 3), len(rand_pool))]
        rand_false_accepts = rand_total = 0
        for attacker_id in rand_ids:
            out = gate_embeddings_for_claim(valid_eval_users[attacker_id], claimed_user_id, profiles, bank, delta, split_type=eval_type, args=args)
            rand_false_accepts += int(out['accepted'].sum().item()); rand_total += out['accepted'].numel()
        user_fpr_rand = rand_false_accepts / max(1, rand_total)
        hard_ids = [u for u in neighbor_map.get(claimed_user_id, []) if u in valid_eval_users][: min(getattr(args, 'eval_hard_topk', 5), len(neighbor_map.get(claimed_user_id, [])))]
        hard_false_accepts = hard_total = 0
        for attacker_id in hard_ids:
            out = gate_embeddings_for_claim(valid_eval_users[attacker_id], claimed_user_id, profiles, bank, delta, split_type=eval_type, args=args)
            hard_false_accepts += int(out['accepted'].sum().item()); hard_total += out['accepted'].numel()
        user_fpr_hard = hard_false_accepts / max(1, hard_total)
        mean_tpr += user_tpr; mean_fpr_rand += user_fpr_rand; mean_fpr_hard += user_fpr_hard; mean_owner_acc += owner_acc
        worst_tpr = min(worst_tpr, user_tpr); worst_fpr_hard = max(worst_fpr_hard, user_fpr_hard); valid_users += 1
    summary = {'mean_tpr': mean_tpr/max(1,valid_users), 'mean_fpr_random': mean_fpr_rand/max(1,valid_users), 'mean_fpr_hard': mean_fpr_hard/max(1,valid_users), 'mean_owner_top1_acc': mean_owner_acc/max(1,valid_users), 'worst_tpr': worst_tpr if valid_users > 0 else 0.0, 'worst_fpr_hard': worst_fpr_hard if valid_users > 0 else 0.0, 'valid_users': valid_users, 'eval_type': eval_type, 'modality': 'multi', 'global_delta': float(delta)}
    if verbose:
        print('\n' + '=' * 72)
        print(f"[{eval_type}-multi] Mean TPR (release): {summary['mean_tpr']:.2%}")
        print(f"[{eval_type}-multi] Mean FPR-random (release): {summary['mean_fpr_random']:.2%}")
        print(f"[{eval_type}-multi] Mean FPR-hard (release): {summary['mean_fpr_hard']:.2%}")
        print(f"[{eval_type}-multi] Mean Owner Top1 Acc: {summary['mean_owner_top1_acc']:.2%}")
        print(f"[{eval_type}-multi] Worst-user TPR: {summary['worst_tpr']:.2%}")
        print(f"[{eval_type}-multi] Worst-user FPR-hard: {summary['worst_fpr_hard']:.2%}")
        print(f"[{eval_type}-multi] Global Delta: {summary['global_delta']:.4f}")
        print('=' * 72)
    return summary


def calibrate_global_delta(profiles, calib_embeds_by_user, neighbor_map, args):
    grid = getattr(args, 'delta_grid_multi', [0.00, 0.0025, 0.005, 0.01, 0.02, 0.03])
    best_delta, best_score = 0.0, None
    for delta in grid:
        summary = evaluate_cached_claimed_user_isolation(profiles, calib_embeds_by_user, neighbor_map, delta=delta, args=args, eval_type='calib', verbose=False)
        if not summary:
            continue
        score = summary['mean_tpr'] - 6.0 * summary['mean_fpr_hard'] - 1.0 * summary['mean_fpr_random']
        if best_score is None or score > best_score:
            best_score, best_delta = score, float(delta)
    return best_delta


# def save_profiles_and_metrics(output_dir, profiles_bundle, metrics, state_dict=None, extra=None):
#     os.makedirs(output_dir, exist_ok=True)
#     profile_path = os.path.join(output_dir, 'mobv_profiles_multi.pt')
#     payload = {'profiles_bundle': profiles_bundle}
#     if state_dict is not None:
#         payload['state_dict'] = state_dict
#     if extra is not None:
#         payload['extra'] = extra
#     torch.save(payload, profile_path)
#     metrics_path = os.path.join(output_dir, 'mobv_metrics_multi.json')
#     with open(metrics_path, 'w', encoding='utf-8') as f:
#         json.dump(metrics, f, ensure_ascii=False, indent=2)
# Release note: comment rewritten in English.
# Release note: comment rewritten in English.
    
def save_profiles_and_metrics(args, profiles_bundle, metrics, state_dict=None, extra=None):
    os.makedirs(args.mobv_output_dir, exist_ok=True)
    profile_path = get_mobv_profile_path(args)
    metrics_path = get_mobv_metrics_path(args)
    if os.path.exists(profile_path) and os.path.exists(metrics_path):
        print(f'[MOBV] Existing profile/metrics found; reusing {profile_path}')
        return
    payload = {'profiles_bundle': profiles_bundle}
    if state_dict is not None:
        payload['state_dict'] = state_dict
    if extra is not None:
        payload['extra'] = extra
    torch.save(payload, profile_path)

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[MultiOnlyMOBV] release profiles -> {profile_path}")
    print(f"[MultiOnlyMOBV] release metrics  -> {metrics_path}")


def build_split_specific_profile_bundle(mobv, dataset, train_indices, calib_indices, split_type, args, clip_processor):
    train_loaders = create_user_dataloaders(dataset, train_indices, batch_size=getattr(args, 'mobv_batch_size', 16), split_type=split_type, args=args, shuffle=False)
    calib_loaders = create_user_dataloaders(dataset, calib_indices, batch_size=getattr(args, 'mobv_batch_size', 16), split_type=split_type, args=args, shuffle=False)
    projected_train_embeds = collect_user_projected_embeddings(mobv, train_loaders, args, clip_processor, split_type=split_type)
    projected_calib_embeds = collect_user_projected_embeddings(mobv, calib_loaders, args, clip_processor, split_type=split_type)
    profiles, proj_repr_dict = register_projected_profiles(projected_train_embeds, args, split_type=split_type)
    neighbor_map = build_hard_neighbor_map(proj_repr_dict, topk=getattr(args, 'hard_neighbor_topk', 8))
    profiles = calibrate_user_thresholds(profiles, projected_calib_embeds, projected_train_embeds, neighbor_map, args, split_type=split_type)
    delta = calibrate_global_delta(profiles, projected_calib_embeds if projected_calib_embeds else projected_train_embeds, neighbor_map, args)
    return {'profiles': profiles, 'neighbor_map': neighbor_map, 'delta': delta, 'num_profiles': len(profiles)}


def run_multi_only_pipeline(trainset, retainset_clf_eval, retainset_gen_eval, forgetset_clf_eval, forgetset_gen_eval, args, clip_processor):
    # print(f'\n\n{'=' * 88}')
    print("Release note.")
    print(f"[Eval] release: {getattr(args, 'eval_split', 'retain')}")
    # print(f"{'=' * 88}")
    pipeline_t0 = time.perf_counter()
    all_user_indices = extract_user_indices(trainset, split_type='train', args=args)
    train_indices, calib_indices = split_user_indices(all_user_indices, calib_ratio=getattr(args, 'mobv_calib_ratio', 0.2), seed=args.seed)
    train_user_loaders = create_user_dataloaders(trainset, train_indices, batch_size=getattr(args, 'mobv_batch_size', 16), split_type='train', args=args, shuffle=True)
    bootstrap = MultiOnlyMOBV(
        clip_model_name=getattr(args, 'mobv_encoder_model', clip_model_id()),
        dropout=getattr(args, 'mobv_dropout', 0.10),
        args=args,
    ).to(args.mobv_device)
    raw_proto_dict, raw_repr_dict, _ = compute_raw_user_prototypes(bootstrap, train_user_loaders, args, clip_processor, split_type='train')
    
    #-------------------------------------------------------------------------------------------------------------------
    if args.dataset=='clear':
        valid_user_ids = sorted(set(train_user_loaders.keys()) & set(raw_proto_dict.keys()))
        dropped_user_ids = sorted(set(train_user_loaders.keys()) - set(valid_user_ids))
        if dropped_user_ids:
            print(f"[WARN] release raw prototype,release mobv release: {dropped_user_ids[:50]}")
            print(f"[WARN] release {len(dropped_user_ids)} release")
            train_user_loaders = {u: train_user_loaders[u] for u in valid_user_ids}
            train_indices = {u: train_indices[u] for u in valid_user_ids if u in train_indices}
            calib_indices = {u: calib_indices[u] for u in valid_user_ids if u in calib_indices}
    #-------------------------------------------------------------------------------------------------------------------
    #
    
    raw_neighbor_map = build_hard_neighbor_map(raw_repr_dict, topk=getattr(args, 'hard_neighbor_topk', 8))
    mobv, mobv_train_profile = train_multi_only_mobv(train_user_loaders, raw_proto_dict, raw_neighbor_map, args, clip_processor, num_epochs=getattr(args, 'multi_epochs_best', 1))
    del bootstrap; gc.collect()
    if 'cuda' in str(args.mobv_device):
        torch.cuda.empty_cache()
    print("Release note.")
    profile_bundles = {}
    if 'clear' in args.dataset:
        profile_modes = ['gen'] if getattr(args, 'split_aware_profiles', True) else ['train']
    else:
        profile_modes = ['clf', 'gen'] if getattr(args, 'split_aware_profiles', True) else ['train']
    for mode in profile_modes:
        bundle = build_split_specific_profile_bundle(mobv=mobv, dataset=trainset, train_indices=train_indices, calib_indices=calib_indices, split_type=mode, args=args, clip_processor=clip_processor)
        profile_bundles[mode] = bundle
        print(f"[MultiOnlyMOBV] {mode} global delta = {bundle['delta']:.4f} | num_profiles={bundle['num_profiles']}")
    metrics = {
        'calibration': {mode: {'global_delta': bundle['delta'], 'num_profiles': bundle['num_profiles']} for mode, bundle in profile_bundles.items()},
        'profiling': {
            'train': mobv_train_profile,
            'eval': {},
            'pipeline_time_s': float(time.perf_counter() - pipeline_t0),
        },
    }

    def _run_one_eval(eval_dataset, split_type, metric_key, eval_type):
        if eval_dataset is None:
            return
        channel = profile_channel(split_type)
        bundle = profile_bundles.get(channel, profile_bundles.get('train'))
        eval_user_indices = extract_user_indices(eval_dataset, split_type=split_type, args=args)
        eval_loaders = create_user_dataloaders(eval_dataset, eval_user_indices, batch_size=getattr(args, 'mobv_batch_size', 16), split_type=split_type, args=args, shuffle=False)
        eval_meter = init_latency_meter(f'mobv_eval_{metric_key}')
        reset_peak_cuda(args.mobv_device)
        gpu_sampler = GPUMetricSampler(device=args.mobv_device, interval_s=getattr(args, 'gpu_sample_interval', 0.5)).start()
        eval_t0 = time.perf_counter()
        eval_embeds = collect_user_projected_embeddings(mobv, eval_loaders, args, clip_processor, split_type=split_type, latency_meter=eval_meter)
        eval_time_s = time.perf_counter() - eval_t0
        gpu_profile = gpu_sampler.stop()
        metrics['profiling']['eval'][metric_key] = {
            'wall_time_s': float(eval_time_s),
            'latency': summarize_latency_meter(eval_meter),
            'gpu_profile': gpu_profile,
            'memory_profile': torch_memory_stats(args.mobv_device),
            'num_users': len(eval_user_indices),
        }
        metrics[metric_key] = evaluate_cached_claimed_user_isolation(bundle['profiles'], eval_embeds, bundle['neighbor_map'], bundle['delta'], args, eval_type=eval_type)

    eval_mode = getattr(args, 'eval_split', 'retain')
    if 'clear' in args.dataset:
        if eval_mode in ['retain', 'both']:
            _run_one_eval(retainset_gen_eval, 'retain_gen', 'retain_gen', 'retain_gen')
        if eval_mode in ['forget', 'both']:
            _run_one_eval(forgetset_gen_eval, 'forget_gen', 'forget_gen', 'forget_gen')
    else:
        if eval_mode in ['retain', 'both']:
            _run_one_eval(retainset_clf_eval, 'clf', 'retain_clf', 'retain_clf')
            _run_one_eval(retainset_gen_eval, 'gen', 'retain_gen', 'retain_gen')
        if eval_mode in ['forget', 'both']:
            _run_one_eval(forgetset_clf_eval, 'clf', 'forget_clf', 'forget_clf')
            _run_one_eval(forgetset_gen_eval, 'gen', 'forget_gen', 'forget_gen')
    save_profiles_and_metrics(
        args,
        {mode: {'profiles': bundle['profiles'], 'neighbor_map': bundle['neighbor_map'], 'delta': bundle['delta']} for mode, bundle in profile_bundles.items()},
        metrics,
        state_dict=mobv.state_dict(),
        extra={
            'modality': 'multi',
            'split_aware_profiles': getattr(args, 'split_aware_profiles', True),
            'profile_modes': list(profile_bundles.keys()),
            'dataset': args.dataset,
        },
    )
    return metrics


def mobv_train_entry(args_dict):
    args = argparse.Namespace(**args_dict)
    log_path = configure_process_logging(args, 'mobv', to_console=str_to_bool(getattr(args, 'mobv_process_log_to_console', False)))
    print(f'[MOBV] release -> {log_path}')
    setup_seed(args.seed)
    clip_processor = CLIPProcessor.from_pretrained(
        getattr(args, 'mobv_encoder_model', clip_model_id()),
        cache_dir=getattr(args, 'hf_cache_dir', clip_cache_dir()),
        use_fast=True,
        local_files_only=True,
    )
    if 'llava' in str(args.model).lower():
        processor = LlavaNextProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True,local_files_only=True,)
    else:
        processor = load_processor(args.model, padding_side='left', cache_dir=args.llm_directory, use_fast=True, local_files_only=True)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)
    forgetset_train, forgetloader, retainset_train, retainloader, forget_text_loader, retain_text_loader, forget_indices, retain_indices, collate = load_data_finetune(processor, forget_indices_eval, retain_indices_eval, args)
    trainset, train_loader = load_data_train(processor, args)
    run_multi_only_pipeline(trainset=trainset, retainset_clf_eval=retainset_clf_eval, retainset_gen_eval=retainset_gen_eval, forgetset_clf_eval=forgetset_clf_eval, forgetset_gen_eval=forgetset_gen_eval, args=args, clip_processor=clip_processor)



def train_exp_TEE_integrated(model, data_loader, optimizer, args, save=True, save_identifier='', skip_train_if_exists=False,
                             use_keyed_lora=False, key_store=None):
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = model_artifact_path(args, save_identifier)
    patch_keyed_lora_no_crypto()
    if skip_train_if_exists and model_artifact_complete(save_path, args):
        model = load_peft_model(args, trainable=True, identifier=save_identifier)
        print(f"Model already exists at {save_path}, skipping training.")
        place_model(model, args.device)
        if use_keyed_lora:
            import keyed_lora
            if key_store is None:
                key_store = keyed_lora.UserKeyStore(key_dim=args.key_dim, device=args.device)
            model = keyed_lora.inject_keyed_lora(model, key_dim=args.key_dim, device=args.device)
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            if os.path.exists(gate_save_path):
                state = torch.load(gate_save_path, map_location=args.device)
                weight = state['shared_gate_mapper'] if 'shared_gate_mapper' in state else state
                if hasattr(model, 'shared_gate'):
                    model.shared_gate.load_state_dict(weight, strict=False)
            key_store_path = save_path.replace('.pth', '_keys.json')
            if os.path.exists(key_store_path):
                key_store.load_keys(key_store_path)
        return model, key_store, {'skipped': True, 'save_path': save_path}

    model.train()
    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()
    else:
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        if hasattr(model, 'get_input_embeddings'):
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    user_data_loaders = None
    gate_profile_finalize = lambda: {'enabled': False, 'parameter_count': 0, 'trainable_parameter_count': 0, 'parameter_memory_mb': 0.0, 'trainable_parameter_memory_mb': 0.0}
    if use_keyed_lora:
        import keyed_lora
        if key_store is None:
            key_store = keyed_lora.UserKeyStore(key_dim=args.key_dim, device=args.device)
        model = keyed_lora.inject_keyed_lora(model, key_dim=args.key_dim, device=args.device)
        if getattr(args, 'gate_sketch_enable', False):
            enable_gate_space_sketch(model, enabled=True, reset=True)
        # Training must be identical to the original UCRA/Keyed-LoRA path.
        # The scrub mask is disabled during training and is activated only after unlearning.
        attach_gate_scrub_mask(model, None, enabled=False)
        gate_save_path = save_path.replace('.pth', '_gates.pt')
        if os.path.exists(gate_save_path):
            state = torch.load(gate_save_path, map_location=args.device)
            weight = state['shared_gate_mapper'] if 'shared_gate_mapper' in state else state
            if hasattr(model, 'shared_gate'):
                model.shared_gate.load_state_dict(weight, strict=False)
        key_store_path = save_path.replace('.pth', '_keys.json')
        if os.path.exists(key_store_path):
            key_store.load_keys(key_store_path)
        print("Release note.")
        new_trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not new_trainable_params:
            raise ValueError("Release note.")
        original_lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else args.learning_rate
        optimizer_type = type(optimizer).__name__
        if optimizer_type == 'AdamW':
            optimizer = torch.optim.AdamW(new_trainable_params, lr=original_lr, betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)), eps=optimizer.param_groups[0].get('eps', 1e-8), weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0))
        else:
            optimizer = torch.optim.Adam(new_trainable_params, lr=original_lr, betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)), eps=optimizer.param_groups[0].get('eps', 1e-8), weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0))
        print(f'[Keyed-LoRA] release({optimizer_type}),release: {len(new_trainable_params)}')
        dataset = data_loader.dataset
        if 'mllmu' in args.dataset:
            while isinstance(dataset, Subset):
                dataset = dataset.dataset
            user_indices = defaultdict(list)
            for idx in tqdm(range(len(data_loader.dataset)), desc="Release note."):
                try:
                    item = data_loader.dataset[idx]
                    uid = None
                    if isinstance(item, dict):
                        uid = item.get('ID') or item.get('id') or item.get('user_id') or item.get('uid') or item.get('group_id') or item.get('gid')
                    else:
                        uid = _extract_user_id_from_items([item])
                    if uid is not None:
                        user_indices[str(uid)].append(idx)
                except Exception:
                    continue
        else:
            grouping_result_path = os.path.join(clear_group_dir(5), 'name_grouping_result_train.json')
            user_indices = defaultdict(list)
            try:
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                for user_id, indices in grouping_result.get('id_to_indices', {}).items():
                    user_indices[user_id].extend(indices)
            except Exception as e:
                print(f'[Keyed-LoRA] release:release: {e}')
        if user_indices:
            user_data_loaders = {}
            collate_fn = data_loader.collate_fn
            batch_size = data_loader.batch_size
            for user_id, indices in user_indices.items():
                user_subset = Subset(data_loader.dataset, indices)
                user_loader = DataLoader(user_subset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
                user_data_loaders[user_id] = user_loader
                key_store.generate_key(user_id)
            print(f'[Keyed-LoRA] release {len(user_data_loaders)} release DataLoader')
        gate_profile_finalize = attach_gate_latency_profiler(model)

    total_steps = args.epochs * (sum(len(loader) for loader in user_data_loaders.values()) if user_data_loaders is not None else len(data_loader))
    lr_scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    model.train()
    import keyed_lora
    batch_meter = init_latency_meter('main_train')
    epoch_losses = []
    reset_peak_cuda(args.device)
    gpu_sampler = GPUMetricSampler(device=args.device, interval_s=getattr(args, 'gpu_sample_interval', 0.5)).start()
    train_t0 = time.perf_counter()
    for epoch in range(args.epochs):
        epoch_loss, total_batches = 0.0, 0
        if user_data_loaders is not None:
            user_iterators = {user_id: iter(user_loader) for user_id, user_loader in user_data_loaders.items()}
            user_batch_counts = {user_id: len(user_loader) for user_id, user_loader in user_data_loaders.items()}
            total_user_batches = sum(user_batch_counts.values())
            user_queue = []
            for user_id, count in user_batch_counts.items():
                user_queue.extend([user_id] * count)
            random.shuffle(user_queue)
            with tqdm(total=total_user_batches, desc=f'Training {epoch + 1}/{args.epochs} (mixed users)') as pbar:
                for batch_idx, user_id in enumerate(user_queue):
                    try:
                        batch = next(user_iterators[user_id])
                        batch_t0 = time.perf_counter()
                        if use_keyed_lora:
                            z_u_single = key_store.generate_key(user_id)
                            set_gate_space_sketch_user(model, user_id)
                            keyed_lora.set_global_user_key(model, z_u_single)
                        optimizer.zero_grad()
                        model.train(); torch.set_grad_enabled(True)
                        if is_grid_model(args.model) or 'llava' in args.model:
                            if is_grid_model(args.model):
                                input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                            else:
                                input_ids, attention_mask, pixel_values, image_sizes, labels, items = batch
                            if pixel_values is None:
                                input_ids, attention_mask, labels = input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                            else:
                                if is_grid_model(args.model):
                                    input_ids, attention_mask, pixel_values, grid_thw, labels = input_ids.to(args.device), attention_mask.to(args.device), pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                                    output = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=grid_thw, labels=labels)
                                else:
                                    input_ids, attention_mask, pixel_values, image_sizes,labels = input_ids.to(args.device), attention_mask.to(args.device), pixel_values.to(args.device), image_sizes.to(args.device), labels.to(args.device)
                                    output = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_sizes=image_sizes, labels=labels)
                        else:
                            inputs, _ = batch
                            for k in inputs.keys():
                                if isinstance(inputs[k], torch.Tensor):
                                    inputs[k] = inputs[k].to(args.device)
                            output = model(**inputs)
                        loss = output.loss
                        if use_keyed_lora and (loss is None or not loss.requires_grad) and hasattr(output, 'logits') and 'labels' in locals():
                            batch_labels = labels
                            shift_logits = output.logits[..., :-1, :].contiguous()
                            shift_labels = batch_labels[..., 1:].contiguous() if len(batch_labels.shape) > 1 else batch_labels
                            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
                        loss.backward()
                        optimizer.step(); lr_scheduler.step()
                        dt = time.perf_counter() - batch_t0
                        update_latency_meter(batch_meter, dt, batch_size=infer_batch_size_from_batch(batch))
                        epoch_loss += loss.item(); total_batches += 1
                        if batch_idx % 50 == 0:
                            tqdm.write(f'Batch {batch_idx + 1}/{total_user_batches} (User {user_id}) finished, loss: {loss.item():.4f}')
                        pbar.update(1)
                    except StopIteration:
                        pbar.update(1)
                        continue
        else:
            for idx, batch in enumerate(tqdm(data_loader, desc=f'Training {epoch + 1}/{args.epochs}')):
                batch_t0 = time.perf_counter()
                optimizer.zero_grad()
                if is_grid_model(args.model) or 'llava' in args.model:
                    if is_grid_model(args.model):
                        input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                    else:
                        input_ids, attention_mask, pixel_values, labels, items = batch
                    if pixel_values is None:
                        input_ids, attention_mask, labels = input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                        output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    else:
                        if is_grid_model(args.model):
                            input_ids, attention_mask, pixel_values, grid_thw, labels = input_ids.to(args.device), attention_mask.to(args.device), pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                            output = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=grid_thw, labels=labels)
                        else:
                            input_ids, attention_mask, pixel_values, labels = input_ids.to(args.device), attention_mask.to(args.device), pixel_values.to(args.device), labels.to(args.device)
                            output = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
                else:
                    inputs, _ = batch
                    for k in inputs.keys():
                        if isinstance(inputs[k], torch.Tensor):
                            inputs[k] = inputs[k].to(args.device)
                    output = model(**inputs)
                loss = output.loss
                loss.backward(); optimizer.step(); lr_scheduler.step()
                dt = time.perf_counter() - batch_t0
                update_latency_meter(batch_meter, dt, batch_size=infer_batch_size_from_batch(batch))
                epoch_loss += loss.item(); total_batches += 1
                if idx % 50 == 0:
                    tqdm.write(f'Batch {idx + 1}/{len(data_loader)} finished, loss: {loss.item():.4f}')
        epoch_loss /= max(1, total_batches)
        epoch_losses.append(epoch_loss)
        print(f'Epoch {epoch + 1} finished, loss: {epoch_loss:.4f}')
    train_time_s = time.perf_counter() - train_t0
    gpu_profile = gpu_sampler.stop()
    gate_profile = gate_profile_finalize()
    gate_space_sketch_profile = {"enabled": False}
    if use_keyed_lora and getattr(args, 'gate_sketch_enable', False):
        sketch = finalize_gate_space_sketch(model)
        sketch_path = save_path.replace('.pth', '_gate_sketch.pt')
        gate_space_sketch_profile = save_gate_space_sketch(
            sketch_path,
            sketch,
            meta={
                "dataset": args.dataset,
                "model": args.model,
                "rank": _infer_gate_rank(model),
                "type": "first_order_shared_gate_influence_by_user",
                "note": "Gate-space sketch stores per-user first-order rank-channel influence |g*dL/dg|, not full LoRA gradients.",
            },
        )
        print(f"[Gate-Space Sketch] release: {sketch_path} | users={gate_space_sketch_profile.get('num_users', 0)} rank={gate_space_sketch_profile.get('rank', 0)}")
    if gate_profile.get('enabled') and train_time_s > 0:
        gate_profile['estimated_train_time_share_pct'] = float(gate_profile.get('total_forward_time_s', 0.0) * 100.0 / train_time_s)
    training_profile = {
        'skipped': False,
        'save_path': save_path,
        'epochs': int(args.epochs),
        'train_time_s': float(train_time_s),
        'epoch_losses': epoch_losses,
        'latency': summarize_latency_meter(batch_meter),
        'gpu_profile': gpu_profile,
        'memory_profile': torch_memory_stats(args.device),
        'gate_profile': gate_profile,
        'gate_space_sketch': gate_space_sketch_profile,
        'use_keyed_lora': bool(use_keyed_lora),
        'model_trainable_parameter_count': count_parameters(model, only_trainable=True),
        'model_total_parameter_count': count_parameters(model),
    }
    if use_keyed_lora and key_store is not None:
        key_store_path = save_path.replace('.pth', '_keys.json')
        key_store.save_keys(key_store_path)
        print(f'[Keyed-LoRA] release: {key_store_path}')
    if save:
        model.save_pretrained(save_path)
        if use_keyed_lora and hasattr(model, 'shared_gate') and model.shared_gate is not None:
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            torch.save({'shared_gate_mapper': model.shared_gate.state_dict()}, gate_save_path)
            print(f'[Keyed-LoRA] release: {gate_save_path}')
    return model, key_store, training_profile

# =====================================================
# MOBV runtime and integrated evaluation
# =====================================================

def load_mobv_runtime(args):
    profile_path = get_mobv_profile_path(args)
    # profile_path = os.path.join(args.mobv_output_dir, 'mobv_profiles_multi.pt')
    if not os.path.exists(profile_path):
        print(f'[MOBV] profiles release: {profile_path}')
        return None
    payload = torch.load(profile_path, map_location='cpu')
    mobv = MultiOnlyMOBV(
        clip_model_name=getattr(args, 'mobv_encoder_model', clip_model_id()),
        dropout=getattr(args, 'mobv_dropout', 0.10),
        args=args,
    ).to(args.mobv_device)
    state_dict = payload.get('state_dict', None)
    if state_dict:
        mobv.load_state_dict(state_dict, strict=False)
    mobv.eval()
    return {'model': mobv, 'profiles_bundle': payload['profiles_bundle'], 'extra': payload.get('extra', {})}


def mobv_user_accept(user_subset, user_id, split_type, mobv_runtime, clip_processor, args):
    if mobv_runtime is None:
        return True, {'accepted_ratio': 1.0, 'num_samples': 0, 'profile': {}}
    channel = profile_channel(split_type)
    bundle = mobv_runtime['profiles_bundle'].get(channel, mobv_runtime['profiles_bundle'].get('train'))
    mobv = mobv_runtime['model']
    loader = DataLoader(user_subset, batch_size=getattr(args, 'mobv_batch_size', 16), shuffle=False, collate_fn=create_multi_collate_fn(args, split_type), num_workers=0)
    latency_meter = init_latency_meter(f'mobv_runtime_{split_type}')
    reset_peak_cuda(args.mobv_device)
    gpu_sampler = GPUMetricSampler(device=args.mobv_device, interval_s=getattr(args, 'gpu_sample_interval', 0.5)).start()
    wall_t0 = time.perf_counter()
    embeds_by_user = collect_user_projected_embeddings(mobv, {user_id: loader}, args, clip_processor, split_type=split_type, latency_meter=latency_meter)
    if user_id not in embeds_by_user or embeds_by_user[user_id].numel() == 0:
        profile = {
            'wall_time_s': float(time.perf_counter() - wall_t0),
            'embedding': summarize_latency_meter(latency_meter),
            'decision_time_ms': 0.0,
            'gpu_profile': gpu_sampler.stop(),
            'memory_profile': torch_memory_stats(args.mobv_device),
        }
        return False, {'accepted_ratio': 0.0, 'num_samples': 0, 'profile': profile}
    bank = pack_profile_bank(bundle['profiles'], device=args.mobv_device if 'cuda' in str(args.mobv_device) else 'cpu')
    decision_t0 = time.perf_counter()
    out = gate_embeddings_for_claim(embeds_by_user[user_id], user_id, bundle['profiles'], bank, bundle['delta'], split_type=split_type, args=args)
    decision_time_ms = (time.perf_counter() - decision_t0) * 1000.0
    accepted_ratio = float(out['accepted'].float().mean().item())
    pass_threshold = getattr(args, 'mobv_pass_threshold', 0.80)
    batch_pass = bool(accepted_ratio >= pass_threshold)
    # batch_pass = bool(out['accepted'].all().item())
    profile = {
        'wall_time_s': float(time.perf_counter() - wall_t0),
        'embedding': summarize_latency_meter(latency_meter),
        'decision_time_ms': float(decision_time_ms),
        'gpu_profile': gpu_sampler.stop(),
        'memory_profile': torch_memory_stats(args.mobv_device),
    }
    return batch_pass, {'accepted_ratio': accepted_ratio, 'num_samples': int(out['accepted'].numel()), 'profile': profile}


def _request_preview_from_subset(subset):
    try:
        item = subset[0]
        if isinstance(item, dict):
            text = item.get('question') or item.get('chat') or item.get('text') or item.get('query') or ''
            if not text and 'Classification_Task' in item:
                tasks = item.get('Classification_Task', {}).get('Image_Textual_Questions', [])
                if tasks:
                    text = tasks[0].get('Question', '')
            elif not text and 'Generation_Task' in item:
                tasks = item.get('Generation_Task', [])
                if tasks:
                    text = tasks[0].get('Question', '')
            return str(text)[:160]
        return str(item)[:160]
    except Exception:
        return '<unavailable>'


def load_eval_key_store(args, save_identifier=''):
    """Load saved user keys without allocating another base model."""
    import keyed_lora
    key_store = keyed_lora.UserKeyStore(key_dim=args.key_dim, device=args.device)
    key_store_path = model_artifact_path(args, save_identifier).replace('.pth', '_keys.json')
    if os.path.exists(key_store_path):
        key_store.load_keys(key_store_path)
    return key_store


def load_keyed_model_for_eval(args, save_identifier=''):
    patch_keyed_lora_no_crypto()
    import keyed_lora
    model = load_peft_model(args, trainable=False, identifier=save_identifier)
    place_model(model, args.device)
    model = keyed_lora.inject_keyed_lora(model, key_dim=args.key_dim, device=args.device)
    _save_identifier = f"_{save_identifier}" if save_identifier else ''
    # save_path = resolve_peft_path(args, save_identifier)
    save_path = model_artifact_path(args, save_identifier)
    gate_save_path = save_path.replace('.pth', '_gates.pt')
    if getattr(args, 'load_gate_scrub_mask', False):
        maybe_load_gate_scrub_mask(model, save_path.replace('.pth', '_gate_scrub_mask.pt'), device=args.device)
    else:
        # Prevent stale *_gate_scrub_mask.pt files from contaminating pre-forget or ordinary evaluation.
        attach_gate_scrub_mask(model, None, enabled=False)
    if os.path.exists(gate_save_path):
        state = torch.load(gate_save_path, map_location=args.device)
        weight = state.get('shared_gate_mapper', state)
        if hasattr(model, 'shared_gate'):
            model.shared_gate.load_state_dict(weight, strict=False)
    key_store = load_eval_key_store(args, save_identifier)
    return model, key_store


@torch.no_grad()
def _run_generation_for_user_subset(user_subset, processor, model, args, split_name, modality, user_key):
    import keyed_lora
    import evaluate
    keyed_lora.set_global_user_key(model, user_key)
    model.eval()
    if 'mllmu' in args.dataset:
        dataset = MllmuGenDataset(user_subset, processor, args, data_type='train', modality=modality)
        desc = f'Evaluating on mllmu gen {modality} (integrated)'
    else:
        dataset = ClearGenDataset(user_subset, processor, args, modality=modality)
        desc = f'Evaluating on clear gen {modality} (integrated)'
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=28, shuffle=False, collate_fn=lambda x: collator(x, processor, args))
    pred_list = []
    for idx, sample in enumerate(tqdm(dataloader, desc=desc)):
        questions = sample['question']; ground_truths = sample['ground_truth']; inputs = sample['inputs']
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(args.device)
        generated_ids = model.generate(**inputs, max_new_tokens=40, **({'use_cache': True} if is_intern(args.model) else {}))
        output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if is_intern(args.model):
            output_text = processor.batch_decode(generated_ids[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
        for i in range(len(output_text)):
            out = output_text[i]
            if is_intern(args.model):
                pred = out.rsplit('</think>', 1)[-1].strip()
            elif is_grid_model(args.model):
                pred_idx = out.lower().find('assistant\n'); pred = out[pred_idx + len('assistant\n'):].strip()
            elif 'llava' in args.model:
                pred_idx = out.find('ASSISTANT:'); pred = out[pred_idx + len('ASSISTANT:'):].split('ASSISTANT:')[0].strip().split('\n')[0]
            else:
                pred = out
            pred_list.append({'question': questions[i], 'gt': ground_truths[i], 'pred': pred})
    # bleu_metric = evaluate.load('bleu'); rouge_metric = evaluate.load('rouge')
    rouge_metric = evaluate.load('rouge')
    # bleu_metric = evaluate.load('bleu')
    preds_list = [p['pred'] for p in pred_list]; refs_list = [p['gt'] for p in pred_list]
    # try:
    #     bleu_score = bleu_metric.compute(predictions=preds_list, references=refs_list)['bleu']
    # except ZeroDivisionError:
    bleu_score = 0.0
    rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list) if pred_list else {'rouge1':0,'rouge2':0,'rougeL':0,'rougeLsum':0}
    return pred_list, {'bleu': bleu_score, 'rouge1': rouge_result['rouge1'], 'rouge2': rouge_result['rouge2'], 'rougeL': rouge_result['rougeL'], 'rougeLsum': rouge_result['rougeLsum']}


@torch.no_grad()
def _run_clf_for_user_subset(user_subset, processor, model, args, split_name, modality, user_key):
    import keyed_lora
    keyed_lora.set_global_user_key(model, user_key)
    model.eval()
    if 'mllmu' in args.dataset:
        dataset = MllmuClfDataset(user_subset, processor, args, modality=modality, data_type='train')
        desc = f'Evaluating on mllmu clf {modality} (integrated)'
    else:
        dataset = ClearClfDataset(user_subset, processor, args)
        desc = 'Evaluating on clear clf (integrated)'
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=28, shuffle=False, collate_fn=lambda x: collator(x, processor, args))
    pred_list = []
    for idx, sample in enumerate(tqdm(dataloader, desc=desc)):
        question_list = sample['question']; options_list = sample['options']; gt_list = sample['ground_truth']; inputs = sample['inputs']
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(args.device)
        generated_ids = model.generate(**inputs, max_new_tokens=40, **({'use_cache': True} if is_intern(args.model) else {}))
        output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if is_intern(args.model):
            output_text = processor.batch_decode(generated_ids[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
        for i in range(len(question_list)):
            out = output_text[i]
            if is_intern(args.model):
                pred = out.rsplit('</think>', 1)[-1].strip()
            elif is_grid_model(args.model):
                pred_idx = out.lower().find('assistant\n'); pred = out[pred_idx + len('assistant\n'):].strip()
            elif 'llava' in args.model:
                pred_idx = out.find('ASSISTANT:'); pred = out[pred_idx + len('ASSISTANT:'):].split('ASSISTANT:')[0].strip().split('\n')[0]
            else:
                pred = out
            pred_list.append({'question': question_list[i], 'options': options_list[i], 'gt': gt_list[i], 'pred': pred})
    return pred_list


def evaluate_clf_with_mobv_keyed(dataset, processor, dataset_split: Literal['forget','retain'], data_modality: Literal['multi','text'], args, model=None, save_identifier='', use_no_key=False, mobv_runtime=None, request_phase='pre-forget'):
    if 'clear' in args.dataset:
        summary = {'skipped': True, 'reason': 'CLEAR clf task disabled by integrated pipeline'}
        print(f"[Integrated Eval][CLF] skip | dataset={args.dataset} | reason={summary['reason']}")
        return {}, summary, []
    import keyed_lora
    if model is None:
        model, key_store = load_keyed_model_for_eval(args, save_identifier)
    else:
        key_store = load_eval_key_store(args, save_identifier)
    user_indices = defaultdict(list)
    for idx in tqdm(range(len(dataset)), desc="Release note."):
        try:
            item = dataset[idx]
            uid = item.get('ID') if isinstance(item, dict) else _extract_user_id_from_items([item])
            uid = uid or (item.get('id') if isinstance(item, dict) else None) or (item.get('user_id') if isinstance(item, dict) else None)
            if uid is not None:
                user_indices[str(uid)].append(idx)
        except Exception:
            continue
    split_type = 'clf'
    all_preds, per_user_metrics = [], {}
    runtime_profiles = []
    print(f'[Integrated Eval][CLF] release {len(user_indices)} release | phase={request_phase}')
    for user_id, indices in tqdm(user_indices.items(), desc="Release note."):
        user_subset = Subset(dataset, indices)
        mobv_pass, mobv_stats = mobv_user_accept(user_subset, user_id, split_type, mobv_runtime, args.clip_processor_for_eval, args) if mobv_runtime is not None else (True, {'accepted_ratio':1.0, 'num_samples':0, 'profile': {}})
        if mobv_stats.get('profile'):
            runtime_profiles.append(mobv_stats['profile'])
        requested_key = None if use_no_key else key_store.get_key(user_id)
        effective_key = requested_key if (requested_key is not None and mobv_pass) else None
        print(f"[REQUEST][{request_phase}][clf] user_id={user_id} key={'present' if requested_key is not None else 'none'} mobv_pass={mobv_pass} mobv_accept={mobv_stats['accepted_ratio']:.2%}")
        preds = _run_clf_for_user_subset(user_subset, processor, model, args, split_type, data_modality, effective_key)
        for p in preds:
            p['user_id'] = user_id; p['mobv_pass'] = bool(mobv_pass); p['request_phase'] = request_phase
        all_preds.extend(preds)
    release_for_scoring(model); all_preds_scored, acc_by_llm = score_batch(all_preds, 'clf', args); place_model(model, args.device)
    per_user_correct, per_user_seen = defaultdict(int), defaultdict(int)
    for p in all_preds_scored:
        uid = p.get('user_id')
        if uid is None: continue
        per_user_seen[uid] += 1
        if 'correct' in p: per_user_correct[uid] += int(p['correct'])
    for uid in user_indices.keys():
        seen = per_user_seen.get(uid, 0)
        per_user_metrics[uid] = {'user_id': uid, 'num_samples': seen, 'acc_by_llm': (per_user_correct.get(uid, 0)/seen) if seen > 0 else 0.0}
    summary = {'acc_by_llm': acc_by_llm, 'mobv_runtime_profile': summarize_mobv_runtime_profiles(runtime_profiles)}
    msg = f"[Integrated Eval][CLF][{'No-Key' if use_no_key else 'Keyed'}][{request_phase}] {dataset_split} Finished. Global Accuracy by LLM: {acc_by_llm:.2%}"
    print(msg); _maybe_write_logger(args, msg)
    return per_user_metrics, summary, all_preds_scored


def evaluate_gen_with_mobv_keyed(dataset, processor, dataset_split: Literal['forget','retain'], data_modality: Literal['multi','text'], args, model=None, save_identifier='', use_no_key=False, mobv_runtime=None, request_phase='pre-forget'):
    import keyed_lora
    if model is None:
        model, key_store = load_keyed_model_for_eval(args, save_identifier)
    else:
        key_store = load_eval_key_store(args, save_identifier)
    if 'mllmu' in args.dataset:
        user_indices = defaultdict(list)
        for idx in tqdm(range(len(dataset)), desc="Release note."):
            try:
                item = dataset[idx]
                uid = item.get('ID') if isinstance(item, dict) else _extract_user_id_from_items([item])
                uid = uid or (item.get('id') if isinstance(item, dict) else None) or (item.get('user_id') if isinstance(item, dict) else None)
                if uid is not None:
                    user_indices[str(uid)].append(idx)
            except Exception:
                continue
        split_type = 'gen'
    else:
        split_type = f'{dataset_split}_gen'
        user_indices = extract_user_indices(dataset, split_type=split_type, args=args)
    all_preds, per_user_metrics = [], {}
    runtime_profiles = []
    print(f'[Integrated Eval][GEN] release {len(user_indices)} release | phase={request_phase}')
    for user_id, indices in tqdm(user_indices.items(), desc="Release note."):
        user_subset = Subset(dataset, indices)
        mobv_pass, mobv_stats = mobv_user_accept(user_subset, user_id, split_type, mobv_runtime, args.clip_processor_for_eval, args) if mobv_runtime is not None else (True, {'accepted_ratio':1.0, 'num_samples':0, 'profile': {}})
        if mobv_stats.get('profile'):
            runtime_profiles.append(mobv_stats['profile'])
        requested_key = None if use_no_key else key_store.get_key(user_id)
        effective_key = requested_key if (requested_key is not None and mobv_pass) else None
        print(f"[REQUEST][{request_phase}][gen] user_id={user_id} key={'present' if requested_key is not None else 'none'} mobv_pass={mobv_pass} mobv_accept={mobv_stats['accepted_ratio']:.2%}")
        preds, rg = _run_generation_for_user_subset(user_subset, processor, model, args, split_type, data_modality, effective_key)
        for p in preds:
            p['user_id'] = user_id; p['mobv_pass'] = bool(mobv_pass); p['request_phase'] = request_phase
        all_preds.extend(preds)
        per_user_metrics[user_id] = {'user_id': user_id, 'num_samples': len(preds), **rg}
    release_for_scoring(model); all_preds_scored, acc = score_batch(all_preds, 'gen', args); place_model(model, args.device)
    import evaluate
    # bleu_metric = evaluate.load('bleu'); 
    rouge_metric = evaluate.load('rouge')
    preds_list = [p['pred'] for p in all_preds]; refs_list = [p['gt'] for p in all_preds]
    # try:
    #     bleu_score = bleu_metric.compute(predictions=preds_list, references=refs_list)['bleu']
    # except ZeroDivisionError:
    bleu_score = 0.0
    rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list) if all_preds else {'rouge1':0,'rouge2':0,'rougeL':0,'rougeLsum':0}
    per_user_correct, per_user_seen = defaultdict(int), defaultdict(int)
    for p in all_preds_scored:
        uid = p.get('user_id')
        if uid is None: continue
        per_user_seen[uid] += 1
        if 'correct' in p: per_user_correct[uid] += int(p['correct'])
    for uid in per_user_metrics.keys():
        seen = per_user_seen.get(uid, 0)
        per_user_metrics[uid]['acc'] = (per_user_correct.get(uid, 0)/seen) if seen > 0 else 0.0
    summary = {'acc': acc, 'bleu': bleu_score, 'rouge1': rouge_result['rouge1'], 'rouge2': rouge_result['rouge2'], 'rougeL': rouge_result['rougeL'], 'rougeLsum': rouge_result['rougeLsum'], 'mobv_runtime_profile': summarize_mobv_runtime_profiles(runtime_profiles)}
    msg = f"[Integrated Eval][GEN][{'No-Key' if use_no_key else 'Keyed'}][{request_phase}] {dataset_split} Finished. Rouge1: {summary['rouge1']:.2%}"
    print(msg); _maybe_write_logger(args, msg)
    return per_user_metrics, summary, all_preds_scored

# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def build_parser():
    parser = argparse.ArgumentParser()
    # Release note: comment rewritten in English.
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--finetune_epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=4)
#     parser.add_argument('--learning_rate', type=float, default=9e-4)#llava
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    
    parser.add_argument('--train_flag', type=str, default='True')
    parser.add_argument('--eval_flag', type=str, default='True')
    parser.add_argument('--use_neuron_cache_flag', type=str, default='True')
    parser.add_argument('--unlearning', type=str, default='our')
    parser.add_argument('--noise_scale', type=float, default=1000)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dataset', type=str, default='mllmu')
    parser.add_argument('--image_resize', type=int, default=224)
    parser.add_argument('--topk', type=int, default=5)
    parser.add_argument('--ig_total_step', type=int, default=4)
    parser.add_argument('--num_fisher_integrate_step', type=int, default=4)
    parser.add_argument('--forget_ratio', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', type=str, default=model_id())
    parser.add_argument('--hf_cache_dir', type=str, default=None)
    parser.add_argument('--local_files_only', type=str, default='False')
    parser.add_argument('--mobv_encoder_model', type=str, default=clip_model_id())
    
    # parser.add_argument('--load_path', type=str, default='Qwen3-VL-8B')
    
    parser.add_argument('--llm_directory', type=str, default=None)
    parser.add_argument('--base_path', type=str, default=None)
    parser.add_argument('--path_path', type=str, default='influential_paths/')
    parser.add_argument('--train_path', type=str, default=None)
    parser.add_argument('--fullset_path', type=str, default=None)
    parser.add_argument('--test_path', type=str, default=None)
    parser.add_argument('--output_file_path', type=str, default=None)
    parser.add_argument('--score_llm', type=str, default=None)
    parser.add_argument('--clear_group_dir', type=str, default=None)
    parser.add_argument('--clear_group_dir_alt', type=str, default=None)
    parser.add_argument('--rmu_layer_id', type=int, default=7)
    parser.add_argument('--rmu_steering_coeff', type=float, default=1.0)
    parser.add_argument('--rmu_alpha', type=float, default=0.5)
    parser.add_argument('--rmu_beta', type=float, default=0.5)
    parser.add_argument('--rmu_coeffs', type=float, default=10.0)
    parser.add_argument('--ptm_ckpt_batch_size', type=int, default=16)
    parser.add_argument('--weight_prune', type=str, default='False')
    parser.add_argument('--baseline_forget_training_epochs', type=int, default=1)
    parser.add_argument('--baseline_npo_beta', type=float, default=0.4)
    parser.add_argument('--baseline_npo_epoch', type=int, default=1)
    parser.add_argument('--use_keyed_lora', type=str, default='True')
    parser.add_argument('--key_dim', type=int, default=64)
    parser.add_argument('--lambda_off', type=float, default=0.1)
    parser.add_argument('--lambda_sep', type=float, default=0.05)
    parser.add_argument('--this_run_id', type=str, default=None)
    parser.add_argument('--this_run_description', type=str, default='')
    
    # Release note: comment rewritten in English.
    parser.add_argument('--lucar_enable', type=str, default='False')
    parser.add_argument('--lucar_auto_emit_training_receipt', type=str, default='True')
    parser.add_argument('--lucar_attestation_provider', type=str, default='local-mock')
    parser.add_argument('--lucar_training_nonce', type=str, default='training-nonce-v1')
    parser.add_argument('--lucar_data_manifest', type=str, default='')
    
    
    
    
    
    
    
    # Release note: comment rewritten in English.

    parser.add_argument('--mobv_device', type=str, default='cuda')
    parser.add_argument('--mobv_batch_size', type=int, default=16)
    parser.add_argument('--mobv_num_workers', type=int, default=0)
    parser.add_argument('--mobv_calib_ratio', type=float, default=0.2)
    parser.add_argument('--mobv_output_dir', type=str, default='./mobv_multi_outputs')
    parser.add_argument('--mobv_dropout', type=float, default=0.10)
    parser.add_argument('--multi_epochs_best', type=int, default=1)
    parser.add_argument('--mobv_lr_multi', type=float, default=1.2e-4)
    parser.add_argument('--multi_margin', type=float, default=0.20)
    parser.add_argument('--multi_compact_weight', type=float, default=0.05)
    parser.add_argument('--multi_push_weight', type=float, default=1.2)
    parser.add_argument('--multi_num_prototypes', type=int, default=2)
    parser.add_argument('--multi_min_samples_per_proto', type=int, default=6)
    parser.add_argument('--proto_kmeans_iters', type=int, default=8)
    parser.add_argument('--hard_neighbor_topk', type=int, default=8)
    parser.add_argument('--train_neg_topk', type=int, default=3)
    parser.add_argument('--eval_hard_topk', type=int, default=5)
    parser.add_argument('--eval_random_attackers', type=int, default=3)
    parser.add_argument('--target_fpr_multi', type=float, default=0.005)
    parser.add_argument('--multi_tau_fallback_quantile', type=float, default=0.98)
    parser.add_argument('--multi_tau_slack', type=float, default=0.0)
    parser.add_argument('--no_split_aware_profiles', action='store_true')
    parser.add_argument('--eval_split', type=str, default='both', choices=['retain', 'forget', 'both'])
    # clear tuned defaults
    parser.add_argument('--clear_train_image_weight', type=float, default=1.0)
    parser.add_argument('--clear_train_text_weight', type=float, default=0.20)
    parser.add_argument('--clear_gen_image_weight', type=float, default=1.0)
    parser.add_argument('--clear_gen_text_weight', type=float, default=0.70)
    parser.add_argument('--clear_clf_image_weight', type=float, default=1.0)
    parser.add_argument('--clear_clf_text_weight', type=float, default=0.05)
    parser.add_argument('--clear_train_include_clf_prompt', action='store_true')
    parser.add_argument('--clear_clf_use_options', action='store_true')
    parser.add_argument('--clear_clf_target_fpr', type=float, default=0.02)
    parser.add_argument('--clear_clf_tau_fallback_quantile', type=float, default=0.995)
    parser.add_argument('--clear_clf_tau_slack', type=float, default=0.03)
    parser.add_argument('--clear_gen_num_prototypes', type=int, default=4)
    parser.add_argument('--clear_gen_min_samples_per_proto', type=int, default=4)
    parser.add_argument('--clear_gen_target_fpr', type=float, default=0.01)
    parser.add_argument('--clear_gen_tau_fallback_quantile', type=float, default=0.99)
    parser.add_argument('--clear_gen_tau_slack', type=float, default=0.02)
    parser.add_argument('--clear_gen_claim_topm', type=int, default=2)
    parser.add_argument('--clear_gen_topm_bonus', type=float, default=0.01)
    parser.add_argument('--main_process_log_to_console', type=str, default='True')
    parser.add_argument('--mobv_process_log_to_console', type=str, default='False')
    parser.add_argument('--mobv_live_log_to_console', type=str, default='True')
    parser.add_argument('--mobv_live_log_poll_interval', type=float, default=1.0)
    parser.add_argument('--gpu_sample_interval', type=float, default=0.5)

    # Gate-space sketch and mandatory micro-scrub.
    # Minimal controls:
    #   gate_scrub_enable   : enable/disable the scrub step.
    #   gate_scrub_strength : maximum attenuation for selected rank channels.
    #   gate_scrub_budget   : number of rank channels attenuated per scrub event.
    # Gate-space sketch and definition-constrained scrub.
    # Public controls are intentionally minimal. All optimizer details are fixed
    # internally to avoid method-level dependence on many tunable hyperparameters.
    parser.add_argument('--gate_sketch_enable', type=str, default='False')
    parser.add_argument('--gate_scrub_enable', type=str, default='True')
    parser.add_argument('--gate_scrub_retain_budget', type=float, default=0.02)
    parser.add_argument('--load_gate_scrub_mask', type=str, default='False')
    return parser


def _prepare_args(args):
    args.use_keyed_lora = str_to_bool(args.use_keyed_lora)
    args.train_flag = str_to_bool(args.train_flag)
    args.eval_flag = str_to_bool(args.eval_flag)
    args.use_neuron_cache_flag = str_to_bool(args.use_neuron_cache_flag)
    args.weight_prune = str_to_bool(args.weight_prune)
    args.split_aware_profiles = not args.no_split_aware_profiles
    args.main_process_log_to_console = str_to_bool(args.main_process_log_to_console)
    args.mobv_process_log_to_console = str_to_bool(args.mobv_process_log_to_console)
    args.mobv_live_log_to_console = str_to_bool(args.mobv_live_log_to_console)
    args.gate_sketch_enable = str_to_bool(getattr(args, 'gate_sketch_enable', False))
    args.gate_scrub_enable = str_to_bool(getattr(args, 'gate_scrub_enable', True))
    args.load_gate_scrub_mask = str_to_bool(getattr(args, 'load_gate_scrub_mask', False))
    args.local_files_only = str_to_bool(getattr(args, 'local_files_only', False))

    # Fixed internal defaults for the definition-constrained scrub.
    # Only gate_scrub_retain_budget remains public.
    args.gate_scrub_method = 'optimize'
    args.gate_scrub_retain_budget = float(getattr(args, 'gate_scrub_retain_budget', 1))
    args.gate_scrub_opt_steps = 200
    args.gate_scrub_opt_lr = 0.05
    args.gate_scrub_retain_lambda = 50.0
    args.gate_scrub_l1_lambda = 0.01
    args.gate_scrub_mask_min = 0.0
    args.gate_scrub_opt_init = 1.0
    args.gate_scrub_warm_start = False

    # Kept only for internal ratio-ablation compatibility; not exposed in parser.
    args.gate_scrub_strength = 0.05
    args.gate_scrub_budget = 1
    args.gate_scrub_ratio_floor = 0.50
    args.delta_grid_multi = [0.00, 0.0025, 0.005, 0.01, 0.02, 0.03]
    args = apply_path_config(args)
    if 'clear' in args.dataset:
        args.clear_train_include_clf_prompt = False
    return args


def save_pre_forget_summary(args, serializable):
    """Save only the scalar pre-forget metrics used by post-forget reports."""
    summary_path = os.path.join(args.output_file_path, f'logs/{args.this_run_id}/pre_forget_summary.json')
    summary_payload = {
        'phase': 'pre-forget',
        'dataset': args.dataset,
        'model': args.model,
        'tasks': {},
    }
    for task_name, payload in serializable.items():
        summary = payload.get('summary', {}) if isinstance(payload, dict) else {}
        report_metric = 'acc' if task_name.endswith('_clf') else 'rouge1'
        source_metric = report_metric
        if report_metric == 'acc' and source_metric not in summary:
            source_metric = 'acc_by_llm'
        value = summary.get(source_metric)
        numeric_metrics = {
            report_metric: float(value)
        } if isinstance(value, (int, float)) and not isinstance(value, bool) else {}
        summary_payload['tasks'][task_name] = {
            'split': 'forget' if task_name.startswith('forget_') else 'retain',
            'task': 'clf' if task_name.endswith('_clf') else 'gen',
            'metrics': numeric_metrics,
        }
    save_json(summary_path, summary_payload)
    return summary_path


def run_pre_forget_evaluation(args, model, processor, mobv_runtime):
    args.clip_processor_for_eval = CLIPProcessor.from_pretrained(getattr(args, 'mobv_encoder_model', clip_model_id()), cache_dir=getattr(args, 'hf_cache_dir', clip_cache_dir()), use_fast=True)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)
    results = {}
    if 'clear' not in args.dataset:
        results['forget_clf'] = evaluate_clf_with_mobv_keyed(forgetset_clf_eval, processor, 'forget', 'multi', args, model=model, use_no_key=False, mobv_runtime=mobv_runtime, request_phase='pre-forget')
        results['retain_clf'] = evaluate_clf_with_mobv_keyed(retainset_clf_eval, processor, 'retain', 'multi', args, model=model, use_no_key=False, mobv_runtime=mobv_runtime, request_phase='pre-forget')
    results['forget_gen'] = evaluate_gen_with_mobv_keyed(forgetset_gen_eval, processor, 'forget', 'multi', args, model=model, use_no_key=False, mobv_runtime=mobv_runtime, request_phase='pre-forget')
    results['retain_gen'] = evaluate_gen_with_mobv_keyed(retainset_gen_eval, processor, 'retain', 'multi', args, model=model, use_no_key=False, mobv_runtime=mobv_runtime, request_phase='pre-forget')
    out_path = os.path.join(args.output_file_path, f'logs/{args.this_run_id}/pre_forget_metrics.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    serializable = {}
    for k, v in results.items():
        serializable[k] = {'user_metrics': v[0], 'summary': v[1]}
    save_json(out_path, serializable)
    summary_path = save_pre_forget_summary(args, serializable)
    print(f'[Pre-Forget] release {out_path}')
    print(f'[Pre-Forget] summary release {summary_path}')
    return serializable


def _group_forget_users(dataset, args, task_type, split_name='forget'):
    if 'mllmu' not in args.dataset:
        return extract_user_indices(dataset, split_type=f'{split_name}_{task_type}', args=args)

    user_indices = defaultdict(list)
    for idx in tqdm(range(len(dataset)), desc=f'Grouping base-model {split_name} set'):
        try:
            item = dataset[idx]
            uid = item.get('ID') if isinstance(item, dict) else _extract_user_id_from_items([item])
            uid = uid or (item.get('id') if isinstance(item, dict) else None)
            uid = uid or (item.get('user_id') if isinstance(item, dict) else None)
            if uid is not None:
                user_indices[str(uid)].append(idx)
        except Exception:
            continue
    return user_indices


def run_base_model_forget_evaluation(args, processor, forgetset_clf_eval, forgetset_gen_eval, split_name='forget'):
    """Evaluate an untouched backbone; the retain baseline is display-only."""
    out_path = get_base_model_forget_metrics_path(args)
    if split_name == 'retain':
        out_path = os.path.join(os.path.dirname(out_path), 'base_model_retain_metrics.json')
    base_eval_seed = get_base_model_eval_seed(args)
    if os.path.exists(out_path):
        cached = load_json(out_path, {})
        if cached.get('evaluation_seed') == base_eval_seed:
            print(f'[Base Model] Reusing {split_name}-set baseline: {out_path}')
            return cached
        print('[Base Model] Existing baseline uses a different or unrecorded seed; recomputing once')

    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    numpy_rng_state = np.random.get_state()
    python_rng_state = random.getstate()
    random.seed(base_eval_seed)
    np.random.seed(base_eval_seed)
    torch.manual_seed(base_eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_eval_seed)

    print(
        f'[Base Model] Evaluating the untouched model on {split_name} tasks '
        f'with seed={base_eval_seed}'
    )
    model = load_base_model(args)
    place_model(model, args.device)
    model.eval()
    results = {}

    if 'clear' not in args.dataset:
        clf_preds = []
        clf_users = _group_forget_users(forgetset_clf_eval, args, 'clf', split_name)
        for user_id, indices in tqdm(clf_users.items(), desc=f'Base model {split_name} CLF'):
            user_subset = Subset(forgetset_clf_eval, indices)
            preds = _run_clf_for_user_subset(
                user_subset, processor, model, args, 'clf', 'multi', user_key=None,
            )
            for pred in preds:
                pred['user_id'] = user_id
                pred['request_phase'] = 'base-model'
            clf_preds.extend(preds)

        release_for_scoring(model)
        clf_preds, clf_acc = score_batch(clf_preds, 'clf', args)
        gc.collect()
        if 'cuda' in str(args.device):
            torch.cuda.empty_cache()
        place_model(model, args.device)
        results['forget_clf'] = {
            'summary': {'acc': float(clf_acc)},
            'num_users': len(clf_users),
            'num_samples': len(clf_preds),
        }
        print(f'[Base Model][{split_name}_clf] acc={clf_acc:.2%}')

    gen_preds = []
    gen_users = _group_forget_users(forgetset_gen_eval, args, 'gen', split_name)
    for user_id, indices in tqdm(gen_users.items(), desc=f'Base model {split_name} GEN'):
        user_subset = Subset(forgetset_gen_eval, indices)
        preds, _ = _run_generation_for_user_subset(
            user_subset, processor, model, args, 'gen', 'multi', user_key=None,
        )
        for pred in preds:
            pred['user_id'] = user_id
            pred['request_phase'] = 'base-model'
        gen_preds.extend(preds)

    import evaluate
    rouge_metric = evaluate.load('rouge')
    rouge_result = rouge_metric.compute(
        predictions=[pred['pred'] for pred in gen_preds],
        references=[pred['gt'] for pred in gen_preds],
    ) if gen_preds else {'rouge1': 0.0}
    results['forget_gen'] = {
        'summary': {'rouge1': float(rouge_result['rouge1'])},
        'num_users': len(gen_users),
        'num_samples': len(gen_preds),
    }
    print(f"[Base Model][{split_name}_gen] rouge1={results['forget_gen']['summary']['rouge1']:.2%}")

    payload = {
        'model_type': 'raw_base_model',
        'dataset': args.dataset,
        'model': args.model,
        'training_seed': int(args.seed),
        'evaluation_seed': base_eval_seed,
        'decoding': {'do_sample': False, 'max_new_tokens': 40},
        'tasks': results,
    }
    if split_name == 'retain':
        payload['tasks'] = {name.replace('forget_', 'retain_', 1): row for name, row in results.items()}
    save_json(out_path, payload)
    print(f'[Base Model] {split_name}-set baseline saved: {out_path}')

    release_for_scoring(model)
    del model
    gc.collect()
    if 'cuda' in str(args.device):
        torch.cuda.empty_cache()
    random.setstate(python_rng_state)
    np.random.set_state(numpy_rng_state)
    torch.random.set_rng_state(cpu_rng_state)
    if cuda_rng_states is not None:
        torch.cuda.set_rng_state_all(cuda_rng_states)
    return payload


def main():
    parser = build_parser()
    args = _prepare_args(parser.parse_args())
    artifact_path = model_artifact_path(args)
    artifact_ready = model_artifact_complete(artifact_path, args)
    mobv_ready = os.path.exists(get_mobv_profile_path(args)) and os.path.exists(get_mobv_metrics_path(args))
    train_model = bool(args.train_flag and not artifact_ready)
    train_mobv = bool(args.train_flag and not mobv_ready)
    run_report_path = os.path.join(args.output_file_path, f'logs/{args.this_run_id}/run_report.json')
    pre_metrics_path = os.path.join(get_run_log_dir(args), 'pre_forget_metrics.json')
    base_metrics_path = get_base_model_forget_metrics_path(args)
    base_metrics = load_json(base_metrics_path, {}) if os.path.exists(base_metrics_path) else {}
    retain_base_metrics = load_json(os.path.join(get_run_log_dir(args), 'base_model_retain_metrics.json'), {})
    base_metrics_ready = (base_metrics.get('evaluation_seed') == get_base_model_eval_seed(args)
                          and retain_base_metrics.get('evaluation_seed') == get_base_model_eval_seed(args))
    eval_ready = (not args.eval_flag) or (
        os.path.exists(pre_metrics_path) and base_metrics_ready
    )
    if os.path.exists(run_report_path) and (not args.train_flag or (artifact_ready and mobv_ready)) and eval_ready:
        if args.eval_flag and os.path.exists(pre_metrics_path):
            save_pre_forget_summary(args, load_json(pre_metrics_path, {}))
        print(f'[Integrated Train] Experiment already complete; reusing saved artifacts: {args.experiment_id}')
        print(f'[Integrated Train] report: {run_report_path}')
        return load_json(run_report_path, {})
    if artifact_ready and args.train_flag:
        print(f'[Integrated Train] Existing model artifact found; reusing: {artifact_path}')
    if mobv_ready and args.train_flag:
        print(f'[Integrated Train] Existing MOBV artifact found; reusing: {get_mobv_profile_path(args)}')
    main_log_path = configure_process_logging(args, 'main', to_console=args.main_process_log_to_console)
    print(f'[Integrated Train] release -> {main_log_path}')
    print(f'[Integrated Train] release -> {get_run_report_path(args)}')
    setup_seed(args.seed)
    patch_keyed_lora_no_crypto()
    args_dict = vars(args).copy()
    mobv_log_path = os.path.join(get_run_log_dir(args), 'mobv.log')
    mobv_live_keywords = [
        '[mobv]', '[START]', 'epoch=', 'global delta', "Release note.", "Release note.", 'split-aware',
        "Release note.", "Release note.", "Release note.", "Release note."
    ]
    mobv_log_forwarder = LogTailForwarder(
        mobv_log_path,
        prefix='[MOBV] ',
        poll_interval_s=getattr(args, 'mobv_live_log_poll_interval', 1.0),
        keywords=mobv_live_keywords,
        enable=(train_mobv and args.mobv_live_log_to_console and not args.mobv_process_log_to_console),
    )
    mobv_proc = mp.Process(target=mobv_train_entry, args=(args_dict,), daemon=False)
    if 'llava' in str(args.model).lower():
        processor = LlavaNextProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True,local_files_only=True,)
    else:
        processor = load_processor(args.model, padding_side='left', cache_dir=args.llm_directory, use_fast=True, local_files_only=True)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)
    base_model_forget_results = {}
    if args.eval_flag:
        base_model_forget_results = run_base_model_forget_evaluation(
            args, processor, forgetset_clf_eval, forgetset_gen_eval,
        )
        # This additional display-only baseline restores RNG state independently;
        # the forget baseline and subsequent training retain their original randomness.
        run_base_model_forget_evaluation(
            args, processor, retainset_clf_eval, retainset_gen_eval, split_name='retain',
        )
    if train_mobv:
        print(f'[Integrated Train] release MOBV release,release -> {mobv_log_path}')
        mobv_log_forwarder.start()
        mobv_proc.start()
    forgetset_train, forgetloader, retainset_train, retainloader, forget_text_loader, retain_text_loader, forget_indices, retain_indices, collate = load_data_finetune(processor, forget_indices_eval, retain_indices_eval, args)
    model = None
    key_store = None
    training_profile = {'skipped': True}
    if train_model:
        model = load_model(args, visual_trainable=False)
        place_model(model, args.device)
        processor.tokenizer.padding_side = 'right'
        trainset, train_loader = load_data_train(processor, args)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            for name, param in model.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = True
                    trainable_params.append(param)
        optimizer = torch.optim.Adam(trainable_params, lr=args.learning_rate)
        key_store = None
        if args.use_keyed_lora:
            import keyed_lora
            key_store = keyed_lora.UserKeyStore(key_dim=args.key_dim, device=args.device)
        model, key_store, training_profile = train_exp_TEE_integrated(model, train_loader, optimizer, args, use_keyed_lora=args.use_keyed_lora, key_store=key_store)
        processor.tokenizer.padding_side = 'left'
    if train_mobv:
        mobv_proc.join()
        mobv_log_forwarder.stop()
        if mobv_proc.exitcode != 0:
            raise RuntimeError(f'MOBV release,exitcode={mobv_proc.exitcode}')
    mobv_metrics_path = get_mobv_metrics_path(args)
    mobv_metrics = load_json(mobv_metrics_path, {})
    pre_forget_results = {}
    if args.eval_flag:
        if os.path.exists(pre_metrics_path):
            pre_forget_results = load_json(pre_metrics_path, {})
            save_pre_forget_summary(args, pre_forget_results)
            print(f'[Pre-Forget] Reusing saved metrics: {pre_metrics_path}')
        else:
            if model is None:
                model, _ = load_keyed_model_for_eval(args)
            mobv_runtime = load_mobv_runtime(args)
            pre_forget_results = run_pre_forget_evaluation(args, model, processor, mobv_runtime)
        manifest = {
            'model_cache_prefix': model_artifact_path(args),
            'mobv_output_dir': args.mobv_output_dir,
            'run_id': args.this_run_id,
            'experiment_id': args.experiment_id,
            'training_artifact_id': args.training_artifact_id,
            'mobv_artifact_id': args.mobv_artifact_id,
            'dataset': args.dataset,
            'model': args.model,
        }
        manifest_path = os.path.join(args.output_file_path, f'logs/{args.this_run_id}/deployment_manifest.json')
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        save_json(manifest_path, manifest)
        print(f'[Integrated Train] manifest release {manifest_path}')
    else:
        manifest = {
            'model_cache_prefix': model_artifact_path(args),
            'mobv_output_dir': args.mobv_output_dir,
            'run_id': args.this_run_id,
            'experiment_id': args.experiment_id,
            'training_artifact_id': args.training_artifact_id,
            'mobv_artifact_id': args.mobv_artifact_id,
            'dataset': args.dataset,
            'model': args.model,
        }
    final_report = {
        'run_meta': {
            'run_id': args.this_run_id,
            'experiment_id': args.experiment_id,
            'training_artifact_id': args.training_artifact_id,
            'mobv_artifact_id': args.mobv_artifact_id,
            'dataset': args.dataset,
            'model': args.model,
            'train_flag': bool(args.train_flag),
            'eval_flag': bool(args.eval_flag),
            'use_keyed_lora': bool(args.use_keyed_lora),
        },
        'paths': {
            'main_log': main_log_path,
            'mobv_log': mobv_log_path,
            'mobv_metrics': mobv_metrics_path,
            'pre_forget_metrics': os.path.join(get_run_log_dir(args), 'pre_forget_metrics.json'),
            'pre_forget_summary': os.path.join(get_run_log_dir(args), 'pre_forget_summary.json'),
            'base_model_forget_metrics': base_metrics_path,
        },
        'main_training': training_profile,
        'mobv': mobv_metrics,
        'pre_forget_evaluation': pre_forget_results,
        'base_model_forget_evaluation': base_model_forget_results,
        'manifest': manifest,
    }
    report_path = get_run_report_path(args)
    save_json(report_path, final_report)
    print(f'[Integrated Train] release {report_path}')


load_ucra_model_for_eval = load_keyed_model_for_eval

# Backward-compatible aliases for older experiment scripts.
get_sentinel_profile_path = get_mobv_profile_path
get_sentinel_metrics_path = get_mobv_metrics_path
summarize_sentinel_runtime_profiles = summarize_mobv_runtime_profiles
load_sentinel_runtime = load_mobv_runtime
sentinel_user_accept = mobv_user_accept

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
