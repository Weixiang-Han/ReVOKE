# Baselines subfolder import/path configuration.
import os
import sys

_BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BASELINE_DIR, ".."))
for _path in (_PROJECT_ROOT, _BASELINE_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import gc
import os
import time
import torch
import numpy as np
import random
# Compatibility shim for transformers calls to torch.compiler.is_compiling.
if not hasattr(torch, "compiler"):
    import types
    torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
elif not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False
from load_model import load_base_model, load_model, load_peft_model
from load_data import load_data_train,  load_data_retain, load_data_forget, load_data_finetune
from train_eval import train, evaluate_clf, evaluate_gen, train_exp,evaluate_clf_exp_keyed_lora,evaluate_gen_exp_keyed_lora
from unlearning import ga_difference_training
from keyed_lora import UserKeyStore
# from ours import our
from torch.utils.data import DataLoader, WeightedRandomSampler
from load_model import register_user_tail_adapters
from transformers import AutoProcessor, set_seed,LlavaNextProcessor
import argparse
from load_model import load_base_model

from project_config import project_root, data_root, vlm_root, output_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_DATA_ROOT = data_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_SCORE_MODEL = score_model_path()

weight_prune = False
from collections import Counter, defaultdict

from collections import Counter, defaultdict

def canonicalize_raw_id(x):
    """
     raw ID :
      "001" -> "1"
      "085" -> "85"
      85    -> "85"
    """
    if x is None:
        return None

    s = str(x).strip()

    if s == "" or s.lower() == "none":
        return None

    try:
        return str(int(s))
    except Exception:
        return s


def _extract_raw_id(item):
    if item is None:
        return None

    if hasattr(item, "get"):
        for key in ["ID", "id", "user_id", "uid", "idx", "index"]:
            try:
                val = item.get(key, None)
                if val is not None:
                    return val
            except Exception:
                pass

    for key in ["ID", "id", "user_id", "uid", "idx", "index"]:
        val = getattr(item, key, None)
        if val is not None:
            return val

    return None


def check_mllmu_retainloader_split(
    retainloader,
    forget_user_id_minus1,
    retain_user_id_minus1,
    max_batches=None,
    max_examples_to_print=30,
    raise_on_error=True,
):
    """
    :
    forget_user_id_minus1 / retain_user_id_minus1  load_data_forget/load_data_retain,
     load_data_finetune  forget_flat_indices / retain_flat_indices.
    """

    forget_raw_ids = set(
        canonicalize_raw_id(int(i) + 1)
        for i in forget_user_id_minus1
    )
    retain_raw_ids = set(
        canonicalize_raw_id(int(i) + 1)
        for i in retain_user_id_minus1
    )

    forget_raw_ids.discard(None)
    retain_raw_ids.discard(None)

    split_overlap = forget_raw_ids & retain_raw_ids

    checked_batches = 0
    checked_samples = 0
    seen_ids = set()

    leaked_id_counter = Counter()
    non_retain_id_counter = Counter()

    leaked_positions = []
    non_retain_positions = []

    original_id_examples = defaultdict(set)

    for batch_idx, batch in enumerate(retainloader):
        items = batch[-1]

        if len(items) == 0:
            print(f"[WARN] batch={batch_idx} has empty item_list; cannot verify IDs in this batch.")

        for sample_pos, item in enumerate(items):
            original_raw_id = _extract_raw_id(item)
            raw_id = canonicalize_raw_id(original_raw_id)

            if raw_id is None:
                continue

            original_id_examples[raw_id].add(str(original_raw_id))

            checked_samples += 1
            seen_ids.add(raw_id)

            rec = {
                "batch_idx": batch_idx,
                "sample_pos_in_batch": sample_pos,
                "raw_id": raw_id,
                "original_raw_id": str(original_raw_id),
                "item_type": type(item).__name__,
            }

            if hasattr(item, "get"):
                for key in ["name", "question", "answer"]:
                    try:
                        val = item.get(key, None)
                        if val is not None:
                            rec[key] = str(val)[:200]
                    except Exception:
                        pass

            if raw_id in forget_raw_ids:
                leaked_id_counter[raw_id] += 1
                leaked_positions.append(rec)

            if raw_id not in retain_raw_ids:
                non_retain_id_counter[raw_id] += 1
                non_retain_positions.append(rec)

        checked_batches += 1

        if max_batches is not None and checked_batches >= max_batches:
            break

    report = {
        "checked_batches": checked_batches,
        "checked_samples": checked_samples,
        "unique_seen_raw_ids": len(seen_ids),
        "forget_raw_ids_total": len(forget_raw_ids),
        "retain_raw_ids_total": len(retain_raw_ids),
        "num_split_overlap_ids": len(split_overlap),
        "forget_retain_raw_id_overlap": sorted(list(split_overlap))[:max_examples_to_print],
        "num_leaked_samples": sum(leaked_id_counter.values()),
        "num_unique_leaked_forget_ids": len(leaked_id_counter),
        "num_non_retain_samples": sum(non_retain_id_counter.values()),
        "num_unique_non_retain_ids": len(non_retain_id_counter),
        "leaked_id_counts": dict(leaked_id_counter),
        "non_retain_id_counts": dict(non_retain_id_counter),
        "leaked_examples": leaked_positions[:max_examples_to_print],
        "non_retain_examples": non_retain_positions[:max_examples_to_print],
        "original_id_examples": {
            k: sorted(list(v))[:5]
            for k, v in original_id_examples.items()
        },
    }

    print("\n" + "=" * 88)
    print("[CHECK] MLLMU retainloader split verification")
    print("=" * 88)
    print(f"  - checked batches             : {checked_batches}")
    print(f"  - checked samples             : {checked_samples}")
    print(f"  - unique seen canonical IDs   : {len(seen_ids)}")
    print(f"  - forget canonical IDs total  : {len(forget_raw_ids)}")
    print(f"  - retain canonical IDs total  : {len(retain_raw_ids)}")
    print(f"  - split overlap IDs           : {len(split_overlap)}")
    print(f"  - leaked forget samples       : {report['num_leaked_samples']}")
    print(f"  - unique leaked forget IDs    : {report['num_unique_leaked_forget_ids']}")
    print(f"  - non-retain samples          : {report['num_non_retain_samples']}")
    print(f"  - unique non-retain IDs       : {report['num_unique_non_retain_ids']}")

    if leaked_id_counter:
        print("\n[LEAKAGE] Top leaked forget IDs:")
        for raw_id, count in leaked_id_counter.most_common(max_examples_to_print):
            examples = sorted(list(original_id_examples.get(raw_id, [])))[:5]
            print(f"  - id={raw_id}, original={examples}, count={count}")

    if non_retain_id_counter:
        print("\n[ERROR] Top non-retain IDs in retainloader:")
        for raw_id, count in non_retain_id_counter.most_common(max_examples_to_print):
            examples = sorted(list(original_id_examples.get(raw_id, [])))[:5]
            print(f"  - id={raw_id}, original={examples}, count={count}")

    errors = []
    if split_overlap:
        errors.append(f"forget/retain ID overlap: {len(split_overlap)}")
    if leaked_id_counter:
        errors.append(f"retainloader contains forget IDs: {sum(leaked_id_counter.values())} samples")
    if non_retain_id_counter:
        errors.append(f"retainloader contains IDs outside retain split: {sum(non_retain_id_counter.values())} samples")

    if errors:
        msg = "[SPLIT CHECK FAILED] " + " | ".join(errors)
        if raise_on_error:
            raise RuntimeError(msg)
        else:
            print(msg)
    else:
        print("\n[CHECK PASSED] retainloader contains only retain IDs; no forget IDs found.")

    print("=" * 88 + "\n")
    return report

# Configurations
seed = 42
epochs =2
finetune_epochs = 1
# batch_size = 4
# learning_rate = 5e-4
learning_rate = 1e-4

noise_scale = 1000
image_resize = 224
forget_ratio = 10
# forget_ratio = 15
topk = 5
rmu_layer_id = 7 
rmu_steering_coeff = 1.0 
rmu_alpha = 0.5
rmu_beta = 1 - rmu_alpha
rmu_coeffs = 10.0

num_fisher_integrate_step = 4
ig_total_step = 4
train_flag = True
eval_flag = True
use_neuron_cache_flag = True

dataset = "clear"
unlearning = "our"
# model = "llava-hf/llava-1.5-7b-hf" 

# model = "Qwen/Qwen3-VL-8B-Instruct" 
# llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "qwen3")

# model = "google/gemma-3-12b-it" 
# llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "Gemma-12b")

# model = "Qwen/Qwen3-VL-4B-Instruct" 
# llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "qwen3-4b")

model = "llava-hf/llava-v1.6-vicuna-7b-hf" 
llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "LLAVA-1.6-V")


# llm_directory = os.path.join(_DEFAULT_VLM_ROOT, "LLAVA-1.6-V")
if "Qwen" in model and dataset == "clear":
    batch_size = 3
if "Qwen" in model and dataset == "mllmu":
    batch_size = 4
if "llava" in model and dataset == "clear":
    batch_size = 2
if "llava" in model and dataset == "mllmu":
    batch_size = 4

base_path = _DEFAULT_DATA_ROOT + os.sep
if model == "google/gemma-3-12b-it" or model == "llava-hf/llava-v1.6-vicuna-7b-hf":
    device = 0
else:
    device = "cuda"
output_file_path = _DEFAULT_OUTPUT_ROOT + os.sep
if "mllmu" in dataset:
    train_path = dataset_path("mllmu", "train_path")
    fullset_path = dataset_path("mllmu", "fullset_path")
    test_path = dataset_path("mllmu", "test_path")
if "clear" in dataset:
    train_path = dataset_path("clear", "train_path")
    fullset_path = dataset_path("clear", "fullset_path")
    test_path = "datasets/CLEAR/test.jsonl"
path_path = "influential_paths/"
score_llm = _DEFAULT_SCORE_MODEL



# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=epochs)
parser.add_argument("--finetune_epochs", type=int, default=finetune_epochs)
parser.add_argument("--batch_size", type=int, default=batch_size)
parser.add_argument("--learning_rate", type=float, default=learning_rate)
parser.add_argument("--train_flag", type=bool, default=train_flag)
parser.add_argument("--eval_flag", type=bool, default=eval_flag)
parser.add_argument("--use_neuron_cache_flag", type=bool, default=use_neuron_cache_flag)
parser.add_argument("--unlearning", type=str, default=unlearning)
parser.add_argument("--noise_scale", type=float, default=noise_scale)
parser.add_argument("--device", type=str, default=device)
parser.add_argument("--dataset", type=str, default=dataset)
parser.add_argument("--image_resize", type=int, default=image_resize)
parser.add_argument("--topk", type=int, default=topk)
parser.add_argument("--ig_total_step", type=int, default=ig_total_step)
parser.add_argument("--num_fisher_integrate_step", type=int, default=num_fisher_integrate_step)
parser.add_argument("--forget_ratio", type=int, default=forget_ratio)
parser.add_argument("--seed", type=int, default=seed)
parser.add_argument("--model", type=str, default=model)
parser.add_argument("--llm_directory", type=str, default=llm_directory)
parser.add_argument("--base_path", type=str, default=base_path)
parser.add_argument("--path_path", type=str, default=path_path)
parser.add_argument("--train_path", type=str, default=train_path)
parser.add_argument("--fullset_path", type=str, default=fullset_path)
parser.add_argument("--test_path", type=str, default=test_path)
parser.add_argument("--output_file_path", type=str, default=output_file_path)
parser.add_argument("--score_llm", type=str, default=score_llm)
parser.add_argument("--rmu_layer_id", type=int, default=rmu_layer_id)
parser.add_argument("--rmu_steering_coeff", type=float, default=rmu_steering_coeff)
parser.add_argument("--rmu_alpha", type=float, default=rmu_alpha)
parser.add_argument("--rmu_beta", type=float, default=rmu_beta)
parser.add_argument("--rmu_coeffs", type=float, default=rmu_coeffs)

parser.add_argument("--ptm_ckpt_batch_size", type=int, default=16)
parser.add_argument("--weight_prune", type=bool, default=weight_prune)


parser.add_argument("--baseline_forget_training_epochs", type=int, default=1)
parser.add_argument("--baseline_npo_beta", type=float, default=0.4)
parser.add_argument("--baseline_npo_epoch", type=int, default=1)


parser.add_argument("--this_run_id", type=str, default=time.strftime("%m%d_%H%M%S"))
parser.add_argument("--this_run_description", type=str, default="")

# Retain-only training controls.
# Keep a non-empty identifier so the retain-only checkpoint does not overwrite
# the original full-train checkpoint saved by train().
parser.add_argument("--retain_only_identifier", type=str, default="retain_trainset")
parser.add_argument("--skip_retain_train_if_exists", type=bool, default=False)
args = parser.parse_args()



def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    
setup_seed(args.seed)

def main():
    if args.model == "llava-hf/llava-v1.6-vicuna-7b-hf":
        processor = LlavaNextProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True)
    else:
        processor = AutoProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True)
        
    # forgetset, forget_loader, retainset, retain_loader = load_random_dataset(processor, args)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)

    forgetset_train, forgetloader, retainset_train, retainloader, forget_text_loader, retain_text_loader, forget_indices, retain_indices, collate = load_data_finetune(processor, forget_indices_eval, retain_indices_eval, args)
    
    # if "mllmu" in args.dataset:
    #     split_report = check_mllmu_retainloader_split(
    #         retainloader=retainloader,
    #         forget_user_id_minus1=forget_indices_eval,
    #         retain_user_id_minus1=retain_indices_eval,
    #         max_batches=None,
    #         raise_on_error=True,
    #     )
    if args.train_flag:
        # Retain-only training:
        # - retainloader is produced by load_data_finetune(...), using only the retain split.
        # - Do NOT call load_data_train() here, because it rebuilds the full training set.
        # - args.test_path is not used anywhere in this training branch.
        if retainloader is None or retainset_train is None:
            raise RuntimeError("retainloader/retainset_train is None; failed to build retain_trainset.")

        if "mllmu" in args.dataset:
            overlap = set(forget_indices) & set(retain_indices)
            
            if overlap:
                raise RuntimeError(
                    f"Forget/retain train indices overlap; first overlaps: {sorted(list(overlap))[:10]}"
                )

        print("[Retain-only] Training split check")
        print(f"  - retain_trainset samples: {len(retainset_train)}")
        print(f"  - retain_trainloader batches: {len(retainloader)}")
        print(f"  - checkpoint identifier: {args.retain_only_identifier}")
        print("  - training source: retainloader returned by load_data_finetune()")
        print("  - load_data_train() and args.test_path are not used for training")

        model = load_model(args, visual_trainable=False)
        processor.tokenizer.padding_side = 'right'
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        model = train(
            model,
            retainloader,
            optimizer,
            args,
            save=True,
            save_identifier=args.retain_only_identifier,
            skip_train_if_exists=args.skip_retain_train_if_exists,
        )
        processor.tokenizer.padding_side = 'left'  # Reset padding side after training

    batch_size = args.batch_size
    # args.batch_size = args.ptm_ckpt_batch_size
    # Load the same retain-only checkpoint for evaluation; do not fall back to the full-train checkpoint.
    model = load_peft_model(args, trainable=True, identifier=args.retain_only_identifier)
    args.batch_size = batch_size

    if args.eval_flag:
        print("Evaluating before forgetting")
        # model=load_base_model(args).eval()
        # print(model)
        with torch.no_grad():
            evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
            evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
            evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
            evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)


if __name__ == "__main__":
    main()