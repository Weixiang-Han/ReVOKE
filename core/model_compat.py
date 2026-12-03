"""Model-interface and GPU-placement compatibility, without algorithm changes."""
import json
import os
from pathlib import Path
from types import MethodType
from functools import partial

import torch


def is_intern(value):
    return 'intern' in str(value).lower()


def clip_projected_features(output):
    """CLIP 4.x returns a tensor; 5.x wraps the projected tensor in pooler_output."""
    if isinstance(output, torch.Tensor):
        return output
    features = getattr(output, 'pooler_output', None)
    if not isinstance(features, torch.Tensor):
        raise TypeError(f'Unsupported CLIP feature output: {type(output).__name__}')
    return features


def is_grid_model(value):
    text = str(value).lower()
    return 'qwen' in text or is_intern(text)


def load_processor(path, **kwargs):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=is_intern(path), **kwargs)
    if is_intern(path):
        # Match the answer-only interface used by the existing 40-token evaluation.
        processor.apply_chat_template = partial(processor.apply_chat_template, enable_thinking=False)
    return processor


def place_model(model, device):
    if not getattr(model, '_revoke_sharded', False):
        model.to(device)
    return model


def release_for_scoring(model):
    if not getattr(model, '_revoke_sharded', False):
        model.cpu()


def load_intern(path, args):
    from accelerate import init_empty_weights
    from accelerate.utils import compute_module_sizes
    from transformers import AutoConfig, AutoModelForImageTextToText
    if not torch.cuda.is_available():
        raise RuntimeError('Intern requires CUDA; CPU weight offload is disabled')
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    attention = {'': 'sdpa', 'text_config':'sdpa', 'vision_config':'sdpa', 'ts_config':'eager'}
    with init_empty_weights():
        empty = AutoModelForImageTextToText.from_config(config, trust_remote_code=True,
            dtype=torch.bfloat16, attn_implementation=attention)
    sizes = compute_module_sizes(empty, dtype=torch.bfloat16)
    del empty
    reserve = float(os.environ.get('REVOKE_GPU_RESERVE_GIB', '8')) * 2**30
    budgets = {i:torch.cuda.mem_get_info(i)[0]-reserve for i in range(torch.cuda.device_count())}
    units = ['model.visual','model.time_series','model.language_model.embed_tokens','model.language_model.rotary_emb']
    units += [f'model.language_model.layers.{i}' for i in range(config.text_config.num_hidden_layers)]
    units += ['model.language_model.norm','lm_head']
    # Contiguous layers reduce device transfers compared with round-robin placement.
    devices = sorted(budgets, key=budgets.get, reverse=True)
    placement, used = {}, dict.fromkeys(budgets, 0)
    current = 0
    for name in units:
        while current < len(devices) and budgets[devices[current]]-used[devices[current]] < sizes[name]:
            current += 1
        if current == len(devices):
            raise RuntimeError('Not enough free GPU memory for Intern plus reserve; select more/emptier GPUs')
        target = devices[current]
        placement[name] = target
        used[target] += sizes[name]
    print('[Intern] GPU placement:', json.dumps(placement), flush=True)
    model = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map=placement, attn_implementation=attention)
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise RuntimeError('Intern parameters must reside on GPU')
    args.device = str(model.get_input_embeddings().weight.device)
    model._revoke_sharded = True
    original = model.prepare_inputs_for_generation
    def prepare(self, input_ids, *positional, **kwargs):
        inputs = original(input_ids, *positional, **kwargs)
        cache = inputs.get('past_key_values')
        if inputs.get('use_cache', True) and cache is not None and cache.get_seq_length() > 0:
            inputs['pixel_values'] = None
            inputs['pixel_values_videos'] = None
        return inputs
    model.prepare_inputs_for_generation = MethodType(prepare, model)
    return model
