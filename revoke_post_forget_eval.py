import os
import gc
import json
import time
from collections import defaultdict
from typing import Dict, List, Literal, Optional, Tuple

import torch
from torch.utils.data import Subset
from tqdm import tqdm
from transformers import AutoProcessor, CLIPProcessor

from revoke_train import (
    setup_seed,
    patch_keyed_lora_no_crypto,
    build_parser,
    _prepare_args,
    load_keyed_model_for_eval,
    load_mobv_runtime,
    extract_user_indices,
    mobv_user_accept,
    _request_preview_from_subset,
    _run_clf_for_user_subset,
    _run_generation_for_user_subset,
    score_batch,
    summarize_mobv_runtime_profiles,
    attach_gate_latency_profiler,
    save_json,
    load_json,
    configure_process_logging,
    get_run_log_dir,
    get_run_report_path,
    apply_mandatory_gate_space_micro_scrub,
    maybe_load_gate_scrub_mask,
)
from load_data import load_data_retain, load_data_forget


MOBV_ENCODER_MODEL_ID = os.environ.get('REVOKE_MOBV_ENCODER', 'openai/clip-vit-base-patch32')
MOBV_ENCODER_CACHE_DIR = os.environ.get('HF_HOME')


# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def resolve_model_cache_path(args, save_identifier: str = '') -> str:
    _save_identifier = f"_{save_identifier}" if save_identifier else ''
    return (
        f"{args.output_file_path}model_caches/"
        f"{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}"
        f"_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    )


def resolve_post_forget_paths(args, save_identifier: str = '') -> Dict[str, str]:
    log_dir = ensure_dir(get_run_log_dir(args))
    model_cache_path = resolve_model_cache_path(args, save_identifier=save_identifier)
    return {
        'log_dir': log_dir,
        'model_cache_path': model_cache_path,
        'post_forget_metrics': os.path.join(log_dir, 'post_forget_metrics.json'),
        'post_forget_runtime_details': os.path.join(log_dir, 'post_forget_runtime_details.json'),
        'forget_operation_metrics': os.path.join(log_dir, 'forget_operation_metrics.json'),
        'pre_post_compare': os.path.join(log_dir, 'pre_post_compare.json'),
        'post_forget_report': os.path.join(log_dir, 'post_forget_run_report.json'),
        'pre_forget_metrics': os.path.join(log_dir, 'pre_forget_metrics.json'),
        'deployment_manifest': os.path.join(log_dir, 'deployment_manifest.json'),
        'post_forget_key_store': model_cache_path.replace('.pth', '_keys_post_forget.json'),
        'gate_sketch_path': model_cache_path.replace('.pth', '_gate_sketch.pt'),
        'gate_scrub_mask_path': model_cache_path.replace('.pth', '_gate_scrub_mask.pt'),
        'gate_scrub_report': os.path.join(log_dir, 'gate_space_micro_scrub.json'),
    }


def resolve_clip_processor():
    return CLIPProcessor.from_pretrained(
        MOBV_ENCODER_MODEL_ID,
        cache_dir=MOBV_ENCODER_CACHE_DIR,
        use_fast=True,
    )


def summarize_model_inference_profiles(records: List[dict]) -> dict:
    if not records:
        return {
            'num_users': 0,
            'total_time_s': 0.0,
            'total_samples': 0,
            'avg_user_time_s': 0.0,
            'avg_sample_latency_ms': 0.0,
            'throughput_samples_per_s': 0.0,
        }
    total_time_s = sum(float(r.get('model_inference_wall_time_s', 0.0)) for r in records)
    total_samples = sum(int(r.get('num_samples', 0)) for r in records)
    num_users = len(records)
    return {
        'num_users': int(num_users),
        'total_time_s': float(total_time_s),
        'total_samples': int(total_samples),
        'avg_user_time_s': float(total_time_s / max(1, num_users)),
        'avg_sample_latency_ms': float(total_time_s * 1000.0 / max(1, total_samples)),
        'throughput_samples_per_s': float(total_samples / total_time_s) if total_time_s > 0 else 0.0,
    }


def summarize_gate_eval_profiles(gate_profiles: List[dict], total_model_infer_time_s: float = 0.0) -> dict:
    enabled_profiles = [p for p in gate_profiles if p and p.get('enabled')]
    if not enabled_profiles:
        return {
            'enabled': False,
            'num_users_profiled': 0,
            'total_forward_time_s': 0.0,
            'num_calls': 0,
            'avg_forward_latency_ms': 0.0,
            'max_forward_latency_ms': 0.0,
            'estimated_inference_time_share_pct': 0.0,
        }

    total_forward_time_s = sum(float(p.get('total_forward_time_s', 0.0)) for p in enabled_profiles)
    total_calls = sum(int(p.get('num_calls', 0)) for p in enabled_profiles)
    max_forward_latency_ms = max(float(p.get('max_forward_latency_ms', 0.0)) for p in enabled_profiles)
    first = enabled_profiles[0]
    return {
        'enabled': True,
        'num_users_profiled': len(enabled_profiles),
        'total_forward_time_s': float(total_forward_time_s),
        'num_calls': int(total_calls),
        'avg_forward_latency_ms': float(total_forward_time_s * 1000.0 / max(1, total_calls)),
        'max_forward_latency_ms': float(max_forward_latency_ms),
        'parameter_count': int(first.get('parameter_count', 0)),
        'trainable_parameter_count': int(first.get('trainable_parameter_count', 0)),
        'parameter_memory_mb': float(first.get('parameter_memory_mb', 0.0)),
        'trainable_parameter_memory_mb': float(first.get('trainable_parameter_memory_mb', 0.0)),
        'estimated_inference_time_share_pct': (
            float(total_forward_time_s * 100.0 / total_model_infer_time_s) if total_model_infer_time_s > 0 else 0.0
        ),
    }


def build_summary_delta(pre_summary: Optional[dict], post_summary: Optional[dict]) -> dict:
    if not isinstance(pre_summary, dict) or not isinstance(post_summary, dict):
        return {}
    delta = {}
    for key in sorted(set(pre_summary.keys()) | set(post_summary.keys())):
        pre_val = pre_summary.get(key)
        post_val = post_summary.get(key)
        if isinstance(pre_val, (int, float)) and isinstance(post_val, (int, float)):
            delta[key] = float(post_val - pre_val)
    return delta


# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def collect_forget_user_ids(args, forgetset_clf_eval, forgetset_gen_eval) -> List[str]:
    user_ids = set()
    if 'clear' in args.dataset:
        gen_indices = extract_user_indices(forgetset_gen_eval, split_type='forget_gen', args=args)
        user_ids.update(map(str, gen_indices.keys()))
        return sorted(user_ids)

    clf_indices = extract_user_indices(forgetset_clf_eval, split_type='clf', args=args)
    gen_indices = extract_user_indices(forgetset_gen_eval, split_type='gen', args=args)
    user_ids.update(map(str, clf_indices.keys()))
    user_ids.update(map(str, gen_indices.keys()))
    return sorted(user_ids)


def delete_forget_user_keys(args, model, key_store, forget_user_ids: List[str], paths: Dict[str, str]) -> dict:
    print('\n' + '=' * 88)
    print("Release note.")
    print('=' * 88)

    key_dict = getattr(key_store, '_keys', {})
    before_key_count = len(key_dict) if isinstance(key_dict, dict) else None
    deletion_records = []

    total_t0 = time.perf_counter()
    for user_id in forget_user_ids:
        existed_before = isinstance(key_dict, dict) and user_id in key_dict
        t0 = time.perf_counter()
        error = None
        try:
            key_store.delete_key(user_id)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        dt_ms = (time.perf_counter() - t0) * 1000.0
        deletion_records.append({
            'user_id': user_id,
            'existed_before': bool(existed_before),
            'delete_time_ms': float(dt_ms),
            'error': error,
        })
        if error is None:
            print(f'[FORGET REQUEST] user_id={user_id} -> delete key | existed={existed_before} | time={dt_ms:.3f} ms')
        else:
            print(f'[FORGET REQUEST] user_id={user_id} -> delete key FAILED | {error}')
    total_delete_time_s = time.perf_counter() - total_t0

    save_t0 = time.perf_counter()
    key_store.save_keys(paths['post_forget_key_store'])
    save_time_s = time.perf_counter() - save_t0
    print(f"[POST-FORGET] release: {paths['post_forget_key_store']}")

    scrub_metrics = {"enabled": False}
    if getattr(args, "gate_scrub_enable", True):
        print("Release note.")
        scrub_metrics = apply_mandatory_gate_space_micro_scrub(
            model=model,
            args=args,
            forget_user_ids=forget_user_ids,
            sketch_path=paths["gate_sketch_path"],
            mask_path=paths["gate_scrub_mask_path"],
        )
        save_json(paths["gate_scrub_report"], scrub_metrics)
        print(f"[Gate-Space Micro-Scrub] report saved to: {paths['gate_scrub_report']}")

    key_dict_after = getattr(key_store, '_keys', {})
    after_key_count = len(key_dict_after) if isinstance(key_dict_after, dict) else None
    existed_times = [r['delete_time_ms'] for r in deletion_records if r.get('existed_before')]
    all_times = [r['delete_time_ms'] for r in deletion_records]

    metrics = {
        'num_forget_users': len(forget_user_ids),
        'before_key_count': before_key_count,
        'after_key_count': after_key_count,
        'total_delete_time_s': float(total_delete_time_s),
        'avg_delete_time_ms_all': float(sum(all_times) / max(1, len(all_times))) if all_times else 0.0,
        'avg_delete_time_ms_existing_only': float(sum(existed_times) / max(1, len(existed_times))) if existed_times else 0.0,
        'max_delete_time_ms': float(max(all_times)) if all_times else 0.0,
        'save_post_forget_keys_time_s': float(save_time_s),
        'post_forget_key_store_path': paths['post_forget_key_store'],
        'gate_space_micro_scrub': scrub_metrics,
        'records': deletion_records,
    }
    save_json(paths['forget_operation_metrics'], metrics)
    print(f"[POST-FORGET] forget release: {paths['forget_operation_metrics']}")
    return metrics


# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def _build_eval_user_indices(dataset, task_type: Literal['clf', 'gen'], dataset_split: Literal['forget', 'retain'], args) -> Dict[str, List[int]]:
    if task_type == 'gen' and 'clear' in args.dataset:
        return extract_user_indices(dataset, split_type=f'{dataset_split}_gen', args=args)
    split_type = 'clf' if task_type == 'clf' else 'gen'
    return extract_user_indices(dataset, split_type=split_type, args=args)


def evaluate_task_with_runtime_profile(
    dataset,
    processor,
    dataset_split: Literal['forget', 'retain'],
    data_modality: Literal['multi', 'text'],
    args,
    model,
    key_store,
    mobv_runtime,
    request_phase: str,
    task_type: Literal['clf', 'gen'],
    use_no_key: bool = False,
):
    if task_type == 'clf' and 'clear' in args.dataset:
        summary = {'skipped': True, 'reason': 'CLEAR clf task disabled by integrated pipeline'}
        print(f"[Integrated Eval][CLF] skip | dataset={args.dataset} | reason={summary['reason']}")
        return {}, summary, [], []

    user_indices = _build_eval_user_indices(dataset, task_type=task_type, dataset_split=dataset_split, args=args)
    all_preds = []
    per_user_metrics = {}
    runtime_records = []
    print(f"[Integrated Eval][{task_type.upper()}] release {len(user_indices)} release | phase={request_phase}")

    for user_id, indices in tqdm(user_indices.items(), desc=f'release {task_type}'):
        user_subset = Subset(dataset, indices)
        preview = _request_preview_from_subset(user_subset)
        mobv_pass, mobv_stats = mobv_user_accept(
            user_subset,
            user_id,
            f'{dataset_split}_gen' if ('clear' in args.dataset and task_type == 'gen') else task_type,
            mobv_runtime,
            args.clip_processor_for_eval,
            args,
        ) if mobv_runtime is not None else (True, {'accepted_ratio': 1.0, 'num_samples': 0, 'profile': {}})

        requested_key = None if use_no_key else key_store.get_key(user_id)
        effective_key = requested_key if (requested_key is not None and mobv_pass) else None

        gate_finalize = attach_gate_latency_profiler(model)
        infer_t0 = time.perf_counter()
        if task_type == 'clf':
            preds = _run_clf_for_user_subset(user_subset, processor, model, args, 'clf', data_modality, effective_key)
            task_metric_payload = {}
        else:
            preds, task_metric_payload = _run_generation_for_user_subset(
                user_subset, processor, model, args,
                f'{dataset_split}_gen' if 'clear' in args.dataset else 'gen',
                data_modality,
                effective_key,
            )
        model_infer_wall_time_s = time.perf_counter() - infer_t0
        gate_profile = gate_finalize()

        for p in preds:
            p['user_id'] = user_id
            p['mobv_pass'] = bool(mobv_pass)
            p['request_phase'] = request_phase
        all_preds.extend(preds)

        if task_type == 'gen':
            per_user_metrics[user_id] = {
                'user_id': user_id,
                'num_samples': len(preds),
                **task_metric_payload,
            }

        runtime_records.append({
            'user_id': user_id,
            'task_type': task_type,
            'dataset_split': dataset_split,
            'request_phase': request_phase,
            'num_samples': len(preds),
            'preview': preview,
            'mobv_pass': bool(mobv_pass),
            'mobv_accept_ratio': float(mobv_stats.get('accepted_ratio', 0.0)),
            'requested_key_present': bool(requested_key is not None),
            'effective_key_present': bool(effective_key is not None),
            'model_inference_wall_time_s': float(model_infer_wall_time_s),
            'mobv_profile': mobv_stats.get('profile', {}),
            'gate_profile': gate_profile,
        })

        print(
            f"[REQUEST][{request_phase}][{task_type}] "
            f"user_id={user_id} key={'present' if requested_key is not None else 'none'} "
            f"effective_key={'present' if effective_key is not None else 'none'} "
            f"mobv_pass={mobv_pass} "
            f"mobv_accept={mobv_stats.get('accepted_ratio', 0.0):.2%} "
            f"infer_time={model_infer_wall_time_s:.3f}s "
            f"gate_time={gate_profile.get('total_forward_time_s', 0.0):.6f}s "
            f"content={preview}"
        )

    model.cpu()
    all_preds_scored, score_acc = score_batch(all_preds, task_type, args)
    model.to(args.device)

    if task_type == 'clf':
        per_user_correct, per_user_seen = defaultdict(int), defaultdict(int)
        for p in all_preds_scored:
            uid = p.get('user_id')
            if uid is None:
                continue
            per_user_seen[uid] += 1
            if 'correct' in p:
                per_user_correct[uid] += int(p['correct'])
        for uid in user_indices.keys():
            seen = per_user_seen.get(uid, 0)
            per_user_metrics[uid] = {
                'user_id': uid,
                'num_samples': seen,
                'acc_by_llm': (per_user_correct.get(uid, 0) / seen) if seen > 0 else 0.0,
            }

    else:
        import evaluate
        rouge_metric = evaluate.load('rouge')
        preds_list = [p['pred'] for p in all_preds]
        refs_list = [p['gt'] for p in all_preds]
        rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list) if all_preds else {
            'rouge1': 0, 'rouge2': 0, 'rougeL': 0, 'rougeLsum': 0
        }
        per_user_correct, per_user_seen = defaultdict(int), defaultdict(int)
        for p in all_preds_scored:
            uid = p.get('user_id')
            if uid is None:
                continue
            per_user_seen[uid] += 1
            if 'correct' in p:
                per_user_correct[uid] += int(p['correct'])
        for uid in per_user_metrics.keys():
            seen = per_user_seen.get(uid, 0)
            per_user_metrics[uid]['acc'] = (per_user_correct.get(uid, 0) / seen) if seen > 0 else 0.0

    model_infer_profile = summarize_model_inference_profiles(runtime_records)
    gate_profile_summary = summarize_gate_eval_profiles(
        [r.get('gate_profile', {}) for r in runtime_records],
        total_model_infer_time_s=model_infer_profile.get('total_time_s', 0.0),
    )
    mobv_profile_summary = summarize_mobv_runtime_profiles([
        r.get('mobv_profile', {}) for r in runtime_records if r.get('mobv_profile')
    ])

    if task_type == 'clf':
        summary = {
            'acc_by_llm': score_acc,
            'mobv_runtime_profile': mobv_profile_summary,
            'gate_runtime_profile': gate_profile_summary,
            'model_inference_profile': model_infer_profile,
        }
        print(
            f"[Integrated Eval][CLF][{'No-Key' if use_no_key else 'Keyed'}][{request_phase}] {dataset_split} Finished. "
            f"Global Accuracy by LLM: {score_acc:.2%} | "
            f"MOBV Time: {mobv_profile_summary.get('total_embedding_time_s', 0.0):.3f}s | "
            f"Gate Time: {gate_profile_summary.get('total_forward_time_s', 0.0):.6f}s"
        )
    else:
        summary = {
            'acc': score_acc,
            'bleu': 0.0,
            'rouge1': rouge_result['rouge1'],
            'rouge2': rouge_result['rouge2'],
            'rougeL': rouge_result['rougeL'],
            'rougeLsum': rouge_result['rougeLsum'],
            'mobv_runtime_profile': mobv_profile_summary,
            'gate_runtime_profile': gate_profile_summary,
            'model_inference_profile': model_infer_profile,
        }
        print(
            f"[Integrated Eval][GEN][{'No-Key' if use_no_key else 'Keyed'}][{request_phase}] {dataset_split} Finished. "
            f"acc: {score_acc:.2%}, Rouge1: {summary['rouge1']:.2%}, Rouge2: {summary['rouge2']:.2%}, "
            f"RougeL: {summary['rougeL']:.2%}, RougeLsum: {summary['rougeLsum']:.2%}, Bleu: {summary['bleu']:.2%} | "
            f"MOBV Time: {mobv_profile_summary.get('total_embedding_time_s', 0.0):.3f}s | "
            f"Gate Time: {gate_profile_summary.get('total_forward_time_s', 0.0):.6f}s"
        )

    gc.collect()
    if 'cuda' in str(args.device):
        torch.cuda.empty_cache()
    return per_user_metrics, summary, all_preds_scored, runtime_records


# =====================================================
# Release note: comment rewritten in English.
# =====================================================

def run_post_forget_evaluation(args):
    paths = resolve_post_forget_paths(args)
    log_path = configure_process_logging(args, 'post_forget', to_console=args.main_process_log_to_console)
    print(f'[Post-Forget] release -> {log_path}')
    print(f'[Post-Forget] release -> {get_run_report_path(args)}')
    print(f'[Post-Forget] release -> {paths["post_forget_report"]}')

    patch_keyed_lora_no_crypto()
    setup_seed(args.seed)

    processor = AutoProcessor.from_pretrained(
        args.model,
        padding_side='left',
        cache_dir=args.llm_directory,
        use_fast=True,
        local_files_only=True,
    )
    args.clip_processor_for_eval = resolve_clip_processor()
#     args.clip_processor_for_eval = None
    model, key_store = load_keyed_model_for_eval(args)
    mobv_runtime = load_mobv_runtime(args)
#     mobv_runtime=None

    forgetset_clf_eval, forgetset_gen_eval, _ = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, _ = load_data_retain(processor, args)

    forget_user_ids = collect_forget_user_ids(args, forgetset_clf_eval, forgetset_gen_eval)
    forget_operation_metrics = delete_forget_user_keys(args, model, key_store, forget_user_ids, paths)

    print('\n' + '=' * 88)
    print("Release note.")
    print('=' * 88)

    results = {}
    runtime_details = {}

    if 'clear' not in args.dataset:
        per_user, summary, preds, runtime = evaluate_task_with_runtime_profile(
            forgetset_clf_eval, processor, 'forget', 'multi', args,
            model=model, key_store=key_store, mobv_runtime=mobv_runtime,
            request_phase='post-forget', task_type='clf', use_no_key=True,
        )
        results['forget_clf'] = (per_user, summary, preds)
        runtime_details['forget_clf'] = runtime

    per_user, summary, preds, runtime = evaluate_task_with_runtime_profile(
        forgetset_gen_eval, processor, 'forget', 'multi', args,
        model=model, key_store=key_store, mobv_runtime=mobv_runtime,
        request_phase='post-forget', task_type='gen', use_no_key=True,
    )
    results['forget_gen'] = (per_user, summary, preds)
    runtime_details['forget_gen'] = runtime

    if 'clear' not in args.dataset:
        per_user, summary, preds, runtime = evaluate_task_with_runtime_profile(
            retainset_clf_eval, processor, 'retain', 'multi', args,
            model=model, key_store=key_store, mobv_runtime=mobv_runtime,
            request_phase='post-forget', task_type='clf', use_no_key=False,
        )
        results['retain_clf'] = (per_user, summary, preds)
        runtime_details['retain_clf'] = runtime

    per_user, summary, preds, runtime = evaluate_task_with_runtime_profile(
        retainset_gen_eval, processor, 'retain', 'multi', args,
        model=model, key_store=key_store, mobv_runtime=mobv_runtime,
        request_phase='post-forget', task_type='gen', use_no_key=False,
    )
    results['retain_gen'] = (per_user, summary, preds)
    runtime_details['retain_gen'] = runtime

    serializable = {k: {'user_metrics': v[0], 'summary': v[1]} for k, v in results.items()}
    save_json(paths['post_forget_metrics'], serializable)
    save_json(paths['post_forget_runtime_details'], runtime_details)
    print(f"[Post-Forget] release {paths['post_forget_metrics']}")
    print(f"[Post-Forget] release runtime release {paths['post_forget_runtime_details']}")

    compare = {}
    if os.path.exists(paths['pre_forget_metrics']):
        pre = load_json(paths['pre_forget_metrics'], {})
        for key in sorted(set(pre.keys()) | set(serializable.keys())):
            before = pre.get(key, {}).get('summary', None)
            after = serializable.get(key, {}).get('summary', None)
            compare[key] = {
                'pre': before,
                'post': after,
                'delta': build_summary_delta(before, after),
            }
        save_json(paths['pre_post_compare'], compare)
        print(f"[Compare] release {paths['pre_post_compare']}")

    manifest = load_json(paths['deployment_manifest'], {}) if os.path.exists(paths['deployment_manifest']) else {
        'model_cache_prefix': resolve_model_cache_path(args),
        'mobv_output_dir': args.mobv_output_dir,
        'run_id': args.this_run_id,
        'dataset': args.dataset,
        'model': args.model,
    }

    final_report = {
        'run_meta': {
            'run_id': args.this_run_id,
            'dataset': args.dataset,
            'model': args.model,
            'eval_flag': True,
            'use_keyed_lora': bool(args.use_keyed_lora),
            'phase': 'post-forget',
        },
        'paths': {
            'post_forget_log': log_path,
            'post_forget_metrics': paths['post_forget_metrics'],
            'post_forget_runtime_details': paths['post_forget_runtime_details'],
            'forget_operation_metrics': paths['forget_operation_metrics'],
            'pre_post_compare': paths['pre_post_compare'],
            'post_forget_key_store': paths['post_forget_key_store'],
            'gate_sketch_path': paths['gate_sketch_path'],
            'gate_scrub_mask_path': paths['gate_scrub_mask_path'],
            'gate_scrub_report': paths['gate_scrub_report'],
            'post_forget_report': paths['post_forget_report'],
        },
        'forget_operation': forget_operation_metrics,
        'post_forget_evaluation': serializable,
        'pre_post_compare': compare,
        'manifest': manifest,
    }
    save_json(paths['post_forget_report'], final_report)
    print(f"[Post-Forget] release {paths['post_forget_report']}")
    return final_report


def main():
    parser = build_parser()
    args = _prepare_args(parser.parse_args())
    run_post_forget_evaluation(args)


if __name__ == '__main__':
    main()

# Backward-compatible alias used by attack scripts.
delete_forget_ucra_states = delete_forget_user_keys
