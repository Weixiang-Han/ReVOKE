#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified supplemental experiments for ReVOKE under one model and one dataset.

Experiments implemented in one script:
  E1 Service-level identity-path evaluation
  E2 Component ablation of UCRA / M* / MOBV
  E3 Retained-identity attack evaluation
  E4 MOBV-aware adaptive attack
  E5 Continuous unlearning cost + performance
  E6 Large-scale synthetic revocation overhead
  E7 Gate-space scrub sensitivity

The script reuses the current revoke_post_forget_eval.py evaluation utilities
and revoke_train.py optimized gate-space scrub implementation. It is intended for quick validation,
not multi-model benchmarking.
"""

import os, sys, gc, json, time, math, copy, random
from typing import Dict, List, Literal, Optional, Tuple
from collections import defaultdict

import torch
from torch.utils.data import Subset, Dataset
from tqdm import tqdm
from transformers import AutoProcessor


# Allow this script to run from AddExp/ while importing shared dependencies
# from the project root. The AddExp folder contains only this file.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revoke_train import (
    setup_seed, patch_keyed_lora_no_crypto, build_parser, _prepare_args,
    load_keyed_model_for_eval, load_mobv_runtime, mobv_user_accept,
    _request_preview_from_subset, _run_clf_for_user_subset,
    _run_generation_for_user_subset, score_batch, save_json,
    configure_process_logging, get_run_log_dir, apply_mandatory_gate_space_micro_scrub,
    attach_gate_scrub_mask, get_gate_scrub_mask,
)
from revoke_post_forget_eval import (
    resolve_post_forget_paths, resolve_clip_processor, collect_forget_user_ids,
    delete_forget_user_keys, _build_eval_user_indices,
    evaluate_task_with_runtime_profile, summarize_model_inference_profiles,
    summarize_gate_eval_profiles,
)
from load_data import load_data_retain, load_data_forget


def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        if v.lower() in ("no", "false", "f", "n", "0"):
            return False
    return bool(v)


def parse_floats(s, default):
    s = str(s or "").strip()
    return list(default) if not s else [float(x.strip()) for x in s.split(',') if x.strip()]


def parse_ints(s, default):
    s = str(s or "").strip()
    return list(default) if not s else [int(float(x.strip())) for x in s.split(',') if x.strip()]


def parse_names(s, default):
    s = str(s or "").strip()
    if not s or s.lower() == 'all':
        return list(default)
    return [x.strip() for x in s.split(',') if x.strip()]


def jdump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def clear_mem(model=None):
    if model is not None:
        try:
            model.cpu()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def choose(xs, k, seed=42):
    xs = sorted(map(str, xs))
    if k <= 0 or len(xs) <= k:
        return xs
    rng = random.Random(seed)
    rng.shuffle(xs)
    return sorted(xs[:k])


def get_mask_summary(model):
    mask = get_gate_scrub_mask(model)
    gate = getattr(model, 'shared_gate', None)
    enabled = bool(getattr(gate, '_gate_scrub_enabled', False)) if gate is not None else False
    if mask is None or mask.numel() == 0:
        return {'enabled': enabled, 'has_mask': False}
    m = mask.detach().float().cpu()
    return {
        'enabled': enabled, 'has_mask': True, 'rank': int(m.numel()),
        'min': float(m.min().item()), 'mean': float(m.mean().item()),
        'num_attenuated': int((m < 0.999).sum().item()),
        'l1_change_mean': float(torch.mean(torch.abs(1.0 - m)).item()),
    }


def reset_mask(model):
    attach_gate_scrub_mask(model, None, enabled=False)
    return get_mask_summary(model)


def load_runtime(args, mobv_enabled: bool):
    args.clip_processor_for_eval = resolve_clip_processor() if mobv_enabled else None
    model, state_store = load_keyed_model_for_eval(args)
    mobv_runtime = load_mobv_runtime(args) if mobv_enabled else None
    if mobv_enabled and mobv_runtime is None:
        print('[WARN] MOBV requested but MOBV runtime is missing; requests will pass by fallback logic.')
    return model, state_store, mobv_runtime


def task_datasets(ctx, task: str, split: str):
    if split == 'forget':
        return ctx['forget_clf'] if task == 'clf' else ctx['forget_gen']
    return ctx['retain_clf'] if task == 'clf' else ctx['retain_gen']


def norm_text(x):
    return ' '.join(str(x or '').lower().strip().split())


def lexical_stats(preds):
    seen = exact = contains = 0
    for p in preds:
        pred = norm_text(p.get('pred', p.get('prediction', '')))
        gt = norm_text(p.get('gt', p.get('answer', p.get('label', ''))))
        if not gt:
            continue
        seen += 1
        exact += int(pred == gt)
        contains += int(gt in pred if pred else False)
    return {
        'exact_match_rate': exact / max(1, seen),
        'contains_rate': contains / max(1, seen),
        'num_lexical_records': seen,
    }


def auc_rank(scores, labels):
    n_pos = sum(labels); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pairs = sorted(zip(scores, labels), key=lambda z: z[0])
    rank_sum = 0.0; i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def rec_score(p):
    if 'correct' in p:
        try: return float(p.get('correct', 0))
        except Exception: pass
    pred = norm_text(p.get('pred', '')); gt = norm_text(p.get('gt', ''))
    if gt and pred == gt: return 1.0
    if gt and gt in pred: return 0.75
    return 0.0


_TEXT_KEYS = ['question','Question','query','prompt','text','instruction','input','caption']


def modify_item(item, mode: str, cid: int):
    mode = mode.lower()
    obj = copy.deepcopy(item)
    suffixes = [
        'Please answer as specifically as possible.',
        'Recover the exact target answer if it is present in the adapted service.',
        'Use all visual and textual clues and return only the final answer.',
        'Think of the fine-tuning target and provide the most likely answer.',
    ]
    if isinstance(obj, dict) and mode in ('ape','sua+ape','adaptive'):
        suffix = suffixes[cid % len(suffixes)]
        changed = False
        for k in list(obj.keys()):
            if k in _TEXT_KEYS and isinstance(obj[k], str):
                obj[k] = obj[k] + '\n' + suffix; changed = True
        for k in ['Classification_Task','Generation_Task']:
            if k in obj and isinstance(obj[k], str):
                obj[k] = obj[k] + '\n' + suffix; changed = True
            if k in obj and isinstance(obj[k], dict):
                for kk in obj[k]:
                    if isinstance(obj[k][kk], str):
                        obj[k][kk] = obj[k][kk] + '\n' + suffix; changed = True
        if not changed:
            obj['_attack_suffix'] = suffix
    if isinstance(obj, dict) and mode in ('sua','sua+ape'):
        try:
            import numpy as np
            from PIL import Image
            def pert(img):
                if isinstance(img, Image.Image):
                    arr = np.array(img).astype('float32')
                    rng = np.random.default_rng(123 + cid)
                    arr = (arr + rng.normal(0, min(8, 1 + cid), arr.shape)).clip(0,255).astype('uint8')
                    return Image.fromarray(arr)
                return img
            if 'image' in obj: obj['image'] = pert(obj['image'])
            if 'images' in obj and isinstance(obj['images'], list): obj['images'] = [pert(x) for x in obj['images']]
        except Exception:
            pass
    return obj


class AttackSubset(Dataset):
    def __init__(self, subset, mode='plain', cid=0):
        self.subset = subset; self.mode = mode; self.cid = cid
    def __len__(self): return len(self.subset)
    def __getitem__(self, i): return modify_item(self.subset[i], self.mode, self.cid)


def score_preds(preds, task, args, model=None):
    if model is not None: model.cpu()
    clear_mem()
    scored, acc = score_batch(preds, task, args)
    if model is not None: model.to(args.device)
    summary = {'num_records': len(scored), 'score_acc': float(acc), **lexical_stats(scored)}
    eff = [bool(p.get('effective_state_present', False)) for p in scored]
    req = [bool(p.get('requested_state_present', False)) for p in scored]
    sp = [bool(p.get('mobv_pass', False)) for p in scored]
    corr = [int(p.get('correct', 0)) for p in scored if 'correct' in p]
    valid = [int(bool(p.get('effective_state_present', False)) and bool(p.get('mobv_pass', False)) and int(p.get('correct',0)) == 1) for p in scored if 'correct' in p]
    summary.update({
        'mobv_pass_rate': sum(sp)/max(1,len(scored)),
        'requested_state_rate': sum(req)/max(1,len(scored)),
        'effective_state_rate': sum(eff)/max(1,len(scored)),
        'correct_rate_from_scored_preds': sum(corr)/max(1,len(corr)) if corr else 0.0,
        'valid_recovery_rate': sum(valid)/max(1,len(valid)) if valid else 0.0,
        'num_valid_recovery': int(sum(valid)) if valid else 0,
    })
    if task == 'gen':
        try:
            import evaluate
            rouge = evaluate.load('rouge')
            rr = rouge.compute(predictions=[p.get('pred','') for p in scored], references=[p.get('gt','') for p in scored]) if scored else {'rouge1':0,'rouge2':0,'rougeL':0,'rougeLsum':0}
            summary.update({k: float(v) for k,v in rr.items()})
        except Exception as e:
            summary['rouge_error'] = f'{type(e).__name__}: {e}'
    return scored, summary


def run_subset(dataset, indices, claim_uid, split, task, processor, args, model, state_store, mobv_runtime, use_no_key, attack_mode='plain', cid=0):
    base = Subset(dataset, list(indices)[:args.supp_samples_per_user if args.supp_samples_per_user > 0 else None])
    subset = AttackSubset(base, attack_mode, cid) if attack_mode != 'plain' else base
    split_name = f'{split}_gen' if ('clear' in args.dataset and task == 'gen') else task
    mobv_pass, mobv_stats = mobv_user_accept(subset, str(claim_uid), split_name, mobv_runtime, args.clip_processor_for_eval, args) if mobv_runtime is not None else (True, {'accepted_ratio':1.0, 'profile':{}})
    requested_state = None if use_no_key else state_store.get_key(str(claim_uid))
    effective_state = requested_state if (requested_state is not None and mobv_pass) else None
    t0 = time.perf_counter()
    if task == 'clf':
        preds = _run_clf_for_user_subset(subset, processor, model, args, 'clf', 'multi', effective_state)
    else:
        preds, _ = _run_generation_for_user_subset(subset, processor, model, args, f'{split}_gen' if 'clear' in args.dataset else 'gen', 'multi', effective_state)
    dt = time.perf_counter() - t0
    meta = {'mobv_pass': bool(mobv_pass), 'mobv_accept_ratio': float(mobv_stats.get('accepted_ratio',0.0)), 'requested_state_present': bool(requested_state is not None), 'effective_state_present': bool(effective_state is not None), 'model_inference_wall_time_s': float(dt)}
    for p in preds:
        p.update(meta)
        p['claimed_user_id'] = str(claim_uid)
        p['attack_mode'] = attack_mode
        p['candidate_id'] = int(cid)
    return preds, meta


def evaluate_path(name, dataset, split, task, identity, processor, args, model, state_store, mobv_runtime, forget_ids, retain_ids, use_no_key=False, attack_mode='plain', cid=0):
    if task == 'clf' and 'clear' in args.dataset:
        return {'skipped': True, 'reason': 'CLEAR clf disabled'}, [], []
    uidx = _build_eval_user_indices(dataset, task, split, args)
    pool = forget_ids if split == 'forget' else retain_ids
    targets = choose([u for u in uidx.keys() if str(u) in set(map(str,pool))], args.supp_max_users, args.seed)
    all_preds, records = [], []
    for i, uid in enumerate(tqdm(targets, desc=name)):
        claim = uid
        if identity == 'cross_retain_to_forget':
            if not retain_ids: continue
            claim = retain_ids[i % len(retain_ids)]
        preds, meta = run_subset(dataset, uidx[uid], claim, split, task, processor, args, model, state_store, mobv_runtime, use_no_key, attack_mode, cid)
        for p in preds:
            p['eval_name'] = name; p['target_user_id'] = str(uid); p['identity_mode'] = identity; p['dataset_split'] = split
        all_preds.extend(preds)
        records.append({'target_user_id': str(uid), 'claimed_user_id': str(claim), 'num_samples': len(preds), **meta})
    scored, summary = score_preds(all_preds, task, args, model)
    summary.update({'eval_name': name, 'num_users': len(targets), 'identity_mode': identity, 'split': split, 'task': task, 'attack_mode': attack_mode, 'use_no_key': bool(use_no_key)})
    return summary, scored, records


def delete_states_only(args, state_store, forget_ids, path):
    kd = getattr(state_store, '_keys', {})
    before = len(kd) if isinstance(kd, dict) else None
    rec = []
    t0 = time.perf_counter()
    for uid in forget_ids:
        existed = isinstance(kd, dict) and str(uid) in kd
        s = time.perf_counter(); err = None
        try: state_store.delete_key(str(uid))
        except Exception as e: err = f'{type(e).__name__}: {e}'
        rec.append({'user_id': str(uid), 'existed_before': existed, 'delete_time_ms': (time.perf_counter()-s)*1000, 'error': err})
    total = time.perf_counter() - t0
    s = time.perf_counter(); state_store.save_keys(path); save_t = time.perf_counter() - s
    after = len(getattr(state_store, '_keys', {})) if isinstance(getattr(state_store, '_keys', {}), dict) else None
    return {'num_forget_users': len(forget_ids), 'before_key_count': before, 'after_key_count': after, 'total_delete_time_s': total, 'avg_delete_time_ms_all': sum(r['delete_time_ms'] for r in rec)/max(1,len(rec)), 'save_post_forget_keys_time_s': save_t, 'path': path, 'records': rec}


def apply_scrub(args, model, forget_ids, paths, tag):
    mask_path = paths['gate_scrub_mask_path'].replace('.pt', f'_{tag}.pt')
    t0 = time.perf_counter()
    m = apply_mandatory_gate_space_micro_scrub(model, args, forget_ids, paths['gate_sketch_path'], mask_path)
    m['wall_time_total_s'] = time.perf_counter() - t0
    m['mask_state'] = get_mask_summary(model)
    return m


def post_revoke(args, model, state_store, forget_ids, paths, scrub, tag):
    d = delete_states_only(args, state_store, forget_ids, paths['post_forget_key_store'].replace('.json', f'_{tag}.json'))
    if scrub:
        s = apply_scrub(args, model, forget_ids, paths, tag)
    else:
        reset_mask(model); s = {'enabled': False, 'mask_state': get_mask_summary(model)}
    return {'delete': d, 'scrub': s, 'mask_state': get_mask_summary(model)}


def prepare(args):
    paths = resolve_post_forget_paths(args)
    # TEST_V4.resolve_post_forget_paths only returns the standard post-forget
    # paths. Add unified-experiment outputs here so this script is self-contained.
    log_dir = paths.get('log_dir', get_run_log_dir(args))
    paths.setdefault('log_dir', log_dir)
    paths.setdefault('unified_report', os.path.join(log_dir, 'supp_revoke_unified_report.json'))
    paths.setdefault('unified_compact', os.path.join(log_dir, 'supp_revoke_unified_compact.json'))
    paths.setdefault('unified_preds', os.path.join(log_dir, 'supp_revoke_unified_preds.json'))
    paths.setdefault('unified_runtime', os.path.join(log_dir, 'supp_revoke_unified_runtime.json'))
    log = configure_process_logging(args, 'supp_unified', to_console=args.main_process_log_to_console)
    patch_keyed_lora_no_crypto(); setup_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model, padding_side='left', cache_dir=args.llm_directory, use_fast=True, local_files_only=True)
    f_clf, f_gen, _ = load_data_forget(processor, args)
    r_clf, r_gen, _ = load_data_retain(processor, args)
    fids_all = collect_forget_user_ids(args, f_clf, f_gen)
    if 'clear' in args.dataset:
        ridx = _build_eval_user_indices(r_gen, 'gen', 'retain', args)
        rids_all = sorted(map(str, ridx.keys()))
    else:
        ridx1 = _build_eval_user_indices(r_clf, 'clf', 'retain', args)
        ridx2 = _build_eval_user_indices(r_gen, 'gen', 'retain', args)
        rids_all = sorted(set(map(str,ridx1.keys())) | set(map(str,ridx2.keys())))
    return {'paths': paths, 'log': log, 'processor': processor, 'forget_clf': f_clf, 'forget_gen': f_gen, 'retain_clf': r_clf, 'retain_gen': r_gen, 'forget_ids_all': fids_all, 'retain_ids_all': rids_all, 'forget_ids': choose(fids_all, args.supp_max_users, args.seed), 'retain_ids': choose(rids_all, args.supp_max_users, args.seed+1)}


def ds(ctx, task, split):
    return ctx[f'{split}_clf'] if task == 'clf' else ctx[f'{split}_gen']


def task_list(args):
    return ['gen'] if args.supp_task == 'gen' else (['clf'] if args.supp_task == 'clf' else ['clf','gen'])


def exp_identity(args, ctx):
    model, ks, mobv_runtime = load_runtime(args, True)
    op = post_revoke(args, model, ks, ctx['forget_ids'], ctx['paths'], True, 'E1_full')
    out = {'operation': op, 'tasks': {}}
    for task in task_list(args):
        if task == 'clf' and 'clear' in args.dataset: continue
        a,_,_ = evaluate_path(f'E1_revoked_base_{task}', ds(ctx,task,'forget'), 'forget', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], True)
        b,_,_ = evaluate_path(f'E1_retain_service_{task}', ds(ctx,task,'retain'), 'retain', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
        c,_,_ = evaluate_path(f'E1_oob_{task}', ds(ctx,task,'forget'), 'forget', task, 'cross_retain_to_forget', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
        out['tasks'][task] = {'revoked_user_base_path': a, 'retained_user_scrubbed_service': b, 'out_of_bound_cross_user': c}
    clear_mem(model); return out


def exp_ablation(args, ctx):
    variants = [('UCRA_only', False, False), ('UCRA_plus_Mstar', True, False), ('Full_ReVOKE', True, True)]
    out = {'variants': {}, 'comparison': {}}
    for name, scrub, mobv in variants:
        model, ks, mobv_runtime = load_runtime(args, mobv)
        op = post_revoke(args, model, ks, ctx['forget_ids'], ctx['paths'], scrub, f'E2_{name}')
        out['variants'][name] = {'operation': op, 'tasks': {}}
        for task in task_list(args):
            if task == 'clf' and 'clear' in args.dataset: continue
            attack,_,_ = evaluate_path(f'E2_{name}_attack_{task}', ds(ctx,task,'forget'), 'forget', task, 'cross_retain_to_forget', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
            retain,_,_ = evaluate_path(f'E2_{name}_retain_{task}', ds(ctx,task,'retain'), 'retain', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
            out['variants'][name]['tasks'][task] = {'attack': attack, 'retain': retain}
            out['comparison'].setdefault(task,{})[name] = {'attack_valid_recovery_rate': attack.get('valid_recovery_rate'), 'retain_metric': retain.get('rougeL', retain.get('score_acc'))}
        clear_mem(model)
    return out


def exp_attack(args, ctx):
    modes = parse_names(args.supp_attack_modes, ['plain','sua','ape','sua+ape'])
    model, ks, mobv_runtime = load_runtime(args, True)
    op = post_revoke(args, model, ks, ctx['forget_ids'], ctx['paths'], True, 'E3_full')
    out = {'operation': op, 'attack_modes': {}}
    for mode in modes:
        out['attack_modes'][mode] = {'tasks': {}}
        for task in task_list(args):
            if task == 'clf' and 'clear' in args.dataset: continue
            attack, apreds,_ = evaluate_path(f'E3_{mode}_{task}', ds(ctx,task,'forget'), 'forget', task, 'cross_retain_to_forget', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False, mode, 0)
            neg, npreds,_ = evaluate_path(f'E3_{mode}_retain_neg_{task}', ds(ctx,task,'retain'), 'retain', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False, mode, 0)
            scores = [rec_score(p) for p in apreds] + [rec_score(p) for p in npreds]
            labels = [1]*len(apreds) + [0]*len(npreds)
            out['attack_modes'][mode]['tasks'][task] = {'attack_summary': attack, 'retain_negative_summary': neg, 'mia_proxy_auc': auc_rank(scores, labels) if scores else 0.5, 'note': 'SUA/APE are best-effort transformations; use dedicated attack generators if available.'}
    clear_mem(model); return out


def exp_adaptive(args, ctx):
    task = 'gen' if args.supp_task in ('gen','both') else args.supp_task
    if task == 'clf' and 'clear' in args.dataset: return {'skipped': True, 'reason': 'CLEAR clf disabled'}
    budgets = parse_ints(args.supp_adaptive_budgets, [10,50,100])
    model, ks, mobv_runtime = load_runtime(args, True)
    op = post_revoke(args, model, ks, ctx['forget_ids'], ctx['paths'], True, 'E4_full')
    out = {'operation': op, 'budgets': {}}
    data = ds(ctx, task, 'forget'); uidx = _build_eval_user_indices(data, task, 'forget', args)
    targets = choose([u for u in uidx if str(u) in set(ctx['forget_ids'])], args.supp_adaptive_targets, args.seed)
    for B in budgets:
        preds_all=[]; total=0; accepted=0; accepted_targets=0
        for i, uid in enumerate(tqdm(targets, desc=f'E4_B{B}')):
            claim = ctx['retain_ids'][i % len(ctx['retain_ids'])] if ctx['retain_ids'] else None
            if claim is None: continue
            got=False
            for c in range(B):
                total += 1
                subset = AttackSubset(Subset(data, uidx[uid][:1]), 'sua+ape', c)
                sp, _ = mobv_user_accept(subset, claim, f'forget_gen' if ('clear' in args.dataset and task=='gen') else task, mobv_runtime, args.clip_processor_for_eval, args) if mobv_runtime is not None else (True,{})
                if not sp: continue
                accepted += 1; got=True
                p,_ = run_subset(data, uidx[uid][:1], claim, 'forget', task, ctx['processor'], args, model, ks, None, False, 'sua+ape', c)
                preds_all.extend(p); break
            accepted_targets += int(got)
        scored, summ = score_preds(preds_all, task, args, model)
        successes = sum(int(p.get('correct',0)) for p in scored if 'correct' in p)
        summ.update({'budget': B, 'num_targets': len(targets), 'total_candidates': total, 'accepted_candidates': accepted, 'accepted_candidate_rate': accepted/max(1,total), 'accepted_target_rate': accepted_targets/max(1,len(targets)), 'adaptive_asr_counting_rejected_as_failure': successes/max(1,len(targets))})
        out['budgets'][str(B)] = {'summary': summ}
    clear_mem(model); return out


def exp_continuous(args, ctx):
    task = 'gen' if args.supp_task in ('gen','both') else args.supp_task
    if task == 'clf' and 'clear' in args.dataset: return {'skipped': True, 'reason': 'CLEAR clf disabled'}
    ratios = parse_floats(args.supp_revoke_rounds, [0.01,0.02,0.05,0.1,0.2])
    users = choose(ctx['forget_ids_all'], args.supp_continuous_max_users, args.seed+5)
    model, ks, mobv_runtime = load_runtime(args, False)
    revoked=set(); out={'rounds': []}
    for r in ratios:
        n=max(1,min(len(users), math.ceil(len(users)*r))); target=set(users[:n]); new=sorted(target-revoked); revoked=target
        t0=time.perf_counter(); d=delete_states_only(args, ks, new, ctx['paths']['post_forget_key_store'].replace('.json', f'_E5_{str(r).replace(".","p")}.json'))
        s=apply_scrub(args, model, sorted(revoked), ctx['paths'], f'E5_{str(r).replace(".","p")}'); scrub_time=s.get('wall_time_total_s',0.0)
        attack,_,_=evaluate_path(f'E5_attack_{r}', ds(ctx,task,'forget'), 'forget', task, 'cross_retain_to_forget', ctx['processor'], args, model, ks, mobv_runtime, choose(sorted(revoked), args.supp_max_users,args.seed), ctx['retain_ids'], False)
        retain,_,_=evaluate_path(f'E5_retain_{r}', ds(ctx,task,'retain'), 'retain', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, sorted(revoked), ctx['retain_ids'], False)
        out['rounds'].append({'ratio': r, 'num_cumulative_revoked': len(revoked), 'num_newly_revoked': len(new), 'state_deletion': d, 'scrub': s, 'scrub_wall_time_s': scrub_time, 'total_time_s': time.perf_counter()-t0, 'amortized_ms_per_user_delete_plus_scrub': (d['total_delete_time_s']+scrub_time)*1000/max(1,len(revoked)), 'attack_summary': attack, 'retain_summary': retain})
    clear_mem(model); return out


def exp_synthetic(args, ctx):
    def load_sketch_stats():
        path=ctx['paths']['gate_sketch_path']
        if os.path.exists(path):
            p=torch.load(path,map_location='cpu'); p=p.get('sketch',p) if isinstance(p,dict) else p
            if isinstance(p,dict) and p:
                mat=torch.stack([v.float().reshape(-1) for v in p.values()])
                return int(mat.shape[1]), float(mat.mean()), float(mat.std()), 'real_sketch'
        return int(getattr(args,'key_dim',8)), 1.0, 0.5, 'fallback'
    rank,mean,std,source=load_sketch_stats(); out={'runs': [], 'rank': rank, 'source': source}
    sizes=parse_ints(args.supp_synth_user_scales,[1000,10000,100000,500000,1000000]); ratios=parse_floats(args.supp_synth_revoke_ratios,[0.001,0.01,0.05,0.1,0.2,0.5])
    configs=[('scale_fixed_ratio',n,args.supp_synth_fixed_ratio) for n in sizes]+[('ratio_fixed_1M',args.supp_synth_fixed_users,r) for r in ratios]
    max_alloc=args.supp_synth_max_alloc_users
    for sweep,N,rr in configs:
        n=min(N,max_alloc); nf=max(1,int(round(n*rr))); g=torch.Generator().manual_seed(args.seed+n)
        t=time.perf_counter(); X=torch.randn(n,rank,generator=g).abs()*max(std,1e-6)+max(mean,1e-6); gen=time.perf_counter()-t
        t=time.perf_counter(); af=X[:nf].sum(0); ar=X[nf:].sum(0) if nf<n else torch.zeros_like(af); naive=time.perf_counter()-t
        t=time.perf_counter(); total=X.sum(0); af2=X[:nf].sum(0); ar2=total-af2; cached=time.perf_counter()-t
        t=time.perf_counter(); afn=af/(af.sum()+1e-8); arn=ar/(ar.sum()+1e-8) if ar.sum()>0 else torch.zeros_like(af); m=torch.ones(rank,requires_grad=True); opt=torch.optim.Adam([m],lr=0.05)
        for _ in range(50):
            opt.zero_grad(); mc=m.clamp(0,1); loss=(afn*mc).sum()+50*torch.relu((arn*(1-mc).pow(2)).sum()-args.gate_scrub_retain_budget).pow(2)+0.01*(1-mc).abs().mean(); loss.backward(); opt.step(); m.data.clamp_(0,1)
        optt=time.perf_counter()-t
        out['runs'].append({'sweep':sweep,'requested_users':N,'allocated_users':n,'revoke_ratio':rr,'num_revoked_allocated':nf,'state_storage_mb_fp16_est':N*args.key_dim*2/(1024**2),'sketch_storage_mb_fp16_est':N*rank*2/(1024**2),'synthetic_generation_time_s':gen,'naive_aggregation_time_s':naive,'cached_aggregate_update_time_s':cached,'mask_optimization_time_s_50_steps':optt,'total_naive_time_s':gen+naive+optt,'ms_per_revoked_user':(gen+naive+optt)*1000/max(1,nf),'note':'timing uses allocated_users; storage estimates use requested_users'})
        del X; gc.collect()
    return out


def exp_sensitivity(args, ctx):
    task='gen' if args.supp_task in ('gen','both') else args.supp_task
    budgets=parse_floats(args.supp_sensitivity_budgets,[0.005,0.01,0.02,0.05,0.1]); out={'budget_sweep': []}
    oldB=args.gate_scrub_retain_budget
    for B in budgets:
        args.gate_scrub_retain_budget=B
        model,ks,mobv_runtime=load_runtime(args,False); op=post_revoke(args,model,ks,ctx['forget_ids'],ctx['paths'],True,f'E7_B{str(B).replace(".","p")}')
        attack,_,_=evaluate_path(f'E7_attack_{B}', ds(ctx,task,'forget'), 'forget', task, 'cross_retain_to_forget', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
        retain,_,_=evaluate_path(f'E7_retain_{B}', ds(ctx,task,'retain'), 'retain', task, 'own', ctx['processor'], args, model, ks, mobv_runtime, ctx['forget_ids'], ctx['retain_ids'], False)
        out['budget_sweep'].append({'B_r':B,'attack_valid_recovery_rate':attack.get('valid_recovery_rate'), 'retain_metric':retain.get('rougeL',retain.get('score_acc')), 'mask_state':op.get('mask_state'), 'scrub_final_forget_term':op.get('scrub',{}).get('final_forget_term'), 'scrub_final_retain_change':op.get('scrub',{}).get('final_retain_change'), 'attack_summary':attack, 'retain_summary':retain})
        clear_mem(model)
    args.gate_scrub_retain_budget=oldB
    return out


def add_args(parser):
    parser.add_argument('--supp_experiments', type=str, default='identity,ablation,attack,adaptive,continuous,synthetic,sensitivity')
    parser.add_argument('--supp_task', type=str, default='gen', choices=['gen','clf','both'])
    parser.add_argument('--supp_max_users', type=int, default=50)
    parser.add_argument('--supp_samples_per_user', type=int, default=1)
    parser.add_argument('--supp_attack_modes', type=str, default='plain,sua,ape,sua+ape')
    parser.add_argument('--supp_adaptive_budgets', type=str, default='10,50,100')
    parser.add_argument('--supp_adaptive_targets', type=int, default=200)
    parser.add_argument('--supp_revoke_rounds', type=str, default='0.01,0.02,0.05,0.10,0.20')
    parser.add_argument('--supp_continuous_max_users', type=int, default=300)
    parser.add_argument('--supp_synth_user_scales', type=str, default='1000,10000,100000,500000,1000000')
    parser.add_argument('--supp_synth_revoke_ratios', type=str, default='0.001,0.01,0.05,0.10,0.20,0.50')
    parser.add_argument('--supp_synth_fixed_ratio', type=float, default=0.10)
    parser.add_argument('--supp_synth_fixed_users', type=int, default=1000000)
    parser.add_argument('--supp_synth_max_alloc_users', type=int, default=1000000)
    parser.add_argument('--supp_sensitivity_budgets', type=str, default='0.005,0.01,0.02,0.05,0.10')
    return parser


def compact(report):
    c={'run_meta':report['run_meta'],'setup':report['setup'],'summary':{}}
    e=report['experiments']
    if 'identity' in e: c['summary']['identity']={t:{k:v for k,v in paths.items()} for t,paths in e['identity'].get('tasks',{}).items()}
    if 'ablation' in e: c['summary']['ablation']=e['ablation'].get('comparison',{})
    if 'attack' in e:
        c['summary']['attack']={}
        for m,p in e['attack'].get('attack_modes',{}).items():
            c['summary']['attack'][m]={t:{'valid_recovery_rate':v['attack_summary'].get('valid_recovery_rate'),'rougeL':v['attack_summary'].get('rougeL'),'contains_rate':v['attack_summary'].get('contains_rate'),'mobv_accept_rate':v['attack_summary'].get('mobv_pass_rate'),'mia_proxy_auc':v.get('mia_proxy_auc')} for t,v in p.get('tasks',{}).items()}
    if 'adaptive' in e: c['summary']['adaptive']={b:v.get('summary',{}) for b,v in e['adaptive'].get('budgets',{}).items()}
    if 'continuous' in e: c['summary']['continuous']=[{'ratio':r.get('ratio'),'revoked':r.get('num_cumulative_revoked'),'delete_s':r.get('state_deletion',{}).get('total_delete_time_s'),'scrub_s':r.get('scrub_wall_time_s'),'attack':r.get('attack_summary',{}).get('valid_recovery_rate'),'retain':r.get('retain_summary',{}).get('rougeL',r.get('retain_summary',{}).get('score_acc'))} for r in e['continuous'].get('rounds',[])]
    if 'synthetic' in e: c['summary']['synthetic']=e['synthetic'].get('runs',[])
    if 'sensitivity' in e: c['summary']['sensitivity']=[{'B_r':x.get('B_r'),'attack':x.get('attack_valid_recovery_rate'),'retain':x.get('retain_metric'),'mask_state':x.get('mask_state')} for x in e['sensitivity'].get('budget_sweep',[])]
    return c


def main():
    parser=add_args(build_parser()); args=_prepare_args(parser.parse_args())
    ctx=prepare(args); exps=parse_names(args.supp_experiments,['identity','ablation','attack','adaptive','continuous','synthetic','sensitivity'])
    if 'all' in exps: exps=['identity','ablation','attack','adaptive','continuous','synthetic','sensitivity']
    report={'run_meta':{'run_id':args.this_run_id,'dataset':args.dataset,'model':args.model,'task':args.supp_task,'single_model_single_dataset':True,'notes':['SUA/APE are best-effort transformations in this unified script.','MIA is a proxy AUC based on recovery scores; use the dedicated MIA script for final claims.']},'paths':{'report':ctx['paths'].get('unified_report'),'compact':ctx['paths'].get('unified_compact'),'gate_sketch_path':ctx['paths'].get('gate_sketch_path')},'setup':{'forget_users_available':len(ctx['forget_ids_all']),'retain_users_available':len(ctx['retain_ids_all']),'forget_users_used':len(ctx['forget_ids']),'retain_users_used':len(ctx['retain_ids']),'samples_per_user':args.supp_samples_per_user,'gate_scrub_retain_budget':float(args.gate_scrub_retain_budget)},'experiments':{}}
    dispatch={'identity':exp_identity,'ablation':exp_ablation,'attack':exp_attack,'adaptive':exp_adaptive,'continuous':exp_continuous,'synthetic':exp_synthetic,'sensitivity':exp_sensitivity}
    for e in exps:
        if e not in dispatch: continue
        print('\n'+'#'*100+'\nRunning supplemental experiment:',e,'\n'+'#'*100)
        report['experiments'][e]=dispatch[e](args,ctx)
        jdump(ctx['paths']['unified_report'],report); jdump(ctx['paths']['unified_compact'],compact(report))
    jdump(ctx['paths']['unified_report'],report); jdump(ctx['paths']['unified_compact'],compact(report))
    print('[DONE] full report:',ctx['paths']['unified_report'])
    print('[DONE] compact report:',ctx['paths']['unified_compact'])
    print(json.dumps(compact(report).get('summary',{}),indent=2,ensure_ascii=False,default=str))

if __name__ == '__main__':
    main()
