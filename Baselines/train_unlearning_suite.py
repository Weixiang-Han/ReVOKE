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
from agg_unlearning import add_unlearning_suite_args, run_unlearning_experiments

from project_config import project_root, data_root, vlm_root, output_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_DATA_ROOT = data_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_SCORE_MODEL = score_model_path()

weight_prune = False


# Configurations
seed = 42
epochs =2
finetune_epochs = 1
learning_rate = 5e-4
noise_scale = 1000
image_resize = 224
forget_ratio = 5
forget_ratio = 10
topk = 5
rmu_layer_id = 7 
rmu_steering_coeff = 1.0 
rmu_alpha = 0.6
rmu_beta = 1 - rmu_alpha
rmu_coeffs = 1

num_fisher_integrate_step = 4
ig_total_step = 4
train_flag = True
eval_flag = True
use_neuron_cache_flag = True

dataset = "mllmu"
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

parser.add_argument("--siu_llava_batch_size", type=int, default=1)
parser = add_unlearning_suite_args(parser)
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
        processor = LlavaNextProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True,local_files_only=True,)
    else:
        processor = AutoProcessor.from_pretrained(args.model, padding_side='left',cache_dir=args.llm_directory,use_fast=True)
        
    # forgetset, forget_loader, retainset, retain_loader = load_random_dataset(processor, args)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)

    forgetset_train, forgetloader, retainset_train, retainloader, forget_text_loader, retain_text_loader, forget_indices, retain_indices, collate = load_data_finetune(processor, forget_indices_eval, retain_indices_eval, args)
    # if args.train_flag:
    #     model = load_model(args, visual_trainable=False)
    #     processor.tokenizer.padding_side = 'right' 
    #     trainset, train_loader = load_data_train(processor, args)
    #     optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    #     model = train(model, train_loader, optimizer, args)
    #     processor.tokenizer.padding_side = 'left'  # Reset padding side after training

    batch_size = args.batch_size
    # args.batch_size = args.ptm_ckpt_batch_size
    model = load_peft_model(args, trainable=True)
    args.batch_size = batch_size

    # if args.eval_flag:
    #     print("Evaluating before forgetting")
    #     # model=load_base_model(args).eval()
    #     # print(model)
    #     with torch.no_grad():
    #         evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
    #         evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
    #         evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
    #         evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)

    # if args.unlearning is None or args.unlearning == '':
    #     return
    suite_summary = run_unlearning_experiments(
        processor=processor,
        args=args,
        forgetloader=forgetloader,
        retainloader=retainloader,
        forgetset_train=forgetset_train,
        forget_text_loader=forget_text_loader,
        retain_text_loader=retain_text_loader,
        forget_indices=forget_indices,
        retain_indices=retain_indices,
        collate=collate,
        forgetset_clf_eval=forgetset_clf_eval,
        forgetset_gen_eval=forgetset_gen_eval,
        retainset_clf_eval=retainset_clf_eval,
        retainset_gen_eval=retainset_gen_eval,
        model=model,
    )
    print(suite_summary)
    # if args.unlearning == "ga":
    #     model = ga_difference_training(forgetloader, retainloader, model, args)
    # elif args.unlearning == "kl":
    #     from unlearning import kl_min
    #     vanilla_model = load_base_model(args).eval()
    #     model = kl_min(forgetloader, retainloader, model, vanilla_model, args)
    # elif args.unlearning == "npo":
    #     from unlearning import npo
    #     ep = args.epochs
    #     model.cpu()
    #     args.epochs = args.baseline_npo_epoch
    #     batch_size = args.batch_size
    #     args.batch_size = 4
    #     model_finetune_on_retainset = load_model(args)
    #     model_finetune_on_retainset = train(model_finetune_on_retainset, 
    #                                         retainloader, 
    #                                         torch.optim.Adam(model_finetune_on_retainset.parameters(), lr=args.learning_rate), 
    #                                         args,
    #                                         save=True,
    #                                         save_identifier=f"trainOnRetainSet{args.forget_ratio}",
    #                                         skip_train_if_exists=True)
    #     model.to(args.device)
    #     args.batch_size = batch_size
    #     args.epochs = ep
    #     gc.collect()
    #     torch.cuda.empty_cache()
    #     model = npo(forgetloader, retainloader, model, model_finetune_on_retainset, args)
    # elif args.unlearning == "our":
    #     model = model.merge_and_unload()
    #     model.requires_grad_(True)
    #     sampler = WeightedRandomSampler(weights=[1.0] * len(forget_indices), num_samples=len(retain_indices), replacement=True)
    #     sampled_forget_loader = DataLoader(forgetset_train, sampler=sampler, batch_size=args.batch_size, collate_fn=collate)
    #     model = our(model, forgetloader, forget_text_loader, forget_indices, retainloader, retain_text_loader, retain_indices, sampled_forget_loader, args)
    # elif args.unlearning == "manu":
    #     model = model.merge_and_unload()
    #     from manu import MANUPruner
    #     pruner = MANUPruner(model, args.device)
    #     forget_score = pruner.compute_importance(model, forgetloader)
    #     gc.collect()
    #     torch.cuda.empty_cache()
    #     retain_score = pruner.compute_importance(model, retainloader)
    #     gc.collect()
    #     torch.cuda.empty_cache()
    #     model, cancel = pruner.prune(model, forget_score, retain_score)

    # else:
    #     assert False, f"Unknown unlearning method: {args.unlearning}"

    # with torch.no_grad():
    #     with torch.no_grad():
    #         evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
    #         evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
    #         evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
    #         evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)



if __name__ == "__main__":
    main()