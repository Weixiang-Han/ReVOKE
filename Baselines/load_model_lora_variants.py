# -*- coding: utf-8 -*-
"""Model loading utilities for baseline LoRA/DoRA/AdaLoRA experiments.

This module is intended to live in <project_root>/Baselines. It keeps the original
LoRA/DoRA/AdaLoRA PEFT construction logic unchanged and only makes imports and
path resolution robust when the script is launched from the LoRAs subfolder.
"""

# Baselines subfolder import/path configuration.
import os
import sys

_BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BASELINE_DIR, ".."))
for _path in (_PROJECT_ROOT, _BASELINE_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import json
import os
import re
import sys

import torch
from peft import AdaLoraConfig, LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    LlavaForConditionalGeneration,
    LlavaNextForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)

try:
    from transformers import Gemma3ForConditionalGeneration
except Exception:  # pragma: no cover - depends on the installed transformers version.
    Gemma3ForConditionalGeneration = None

from project_config import project_root, data_root, vlm_root, output_root, baseline_output_root, user_lora_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_BASELINE_OUTPUT_ROOT = baseline_output_root()
_DEFAULT_USER_LORA_ROOT = user_lora_root()
_DEFAULT_SCORE_MODEL = score_model_path()

from myqwen2vl import Qwen2VLForConditionalGeneration

METHOD_OUTPUT_ROOT = _DEFAULT_BASELINE_OUTPUT_ROOT


def get_lora_variant(args) -> str:
    """Return normalized LoRA variant name: lora / dora / adalora."""
    variant = str(getattr(args, "lora_variant", "lora") or "lora").lower().strip()
    if variant not in {"lora", "dora", "adalora"}:
        raise ValueError(f"Unsupported lora_variant={variant}; choose from lora, dora, adalora")
    return variant


def get_lora_variant_suffix(args) -> str:
    """ LoRA ;DoRA/AdaLoRA  _dora/_adalora."""
    variant = get_lora_variant(args)
    return "" if variant == "lora" else f"_{variant}"


def _safe_model_tag(model_name: str) -> str:
    """,."""
    tag = str(model_name).rstrip("/").replace("\\", "_").replace("/", "_").replace(":", "_")
    tag = re.sub(r"_+", "_", tag).strip("_")
    return tag or "model"


def resolve_peft_path(args, identifier=""):
    """
    Independent experiment path:
    - all PEFT weights are saved directly under METHOD_OUTPUT_ROOT (defaults to the parent project root)
    - lora:    <model>_<dataset>_batch...pth
    - dora:    <model>_dora_<dataset>_batch...pth
    - adalora: <model>_adalora_<dataset>_batch...pth
    """
    explicit_path = getattr(args, "model_cache_path", None) or getattr(args, "trained_model_path", None)
    if explicit_path:
        return explicit_path.rstrip("/")

    _identifier = f"_{identifier}" if identifier else ""
    model_tag = _safe_model_tag(getattr(args, "model", "model"))
    variant_suffix = get_lora_variant_suffix(args)
    filename = (
        f"{model_tag}{_identifier}{variant_suffix}_{args.dataset[:5]}"
        f"_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    )
    return os.path.join(METHOD_OUTPUT_ROOT, filename)


def build_lora_config_for_model(args, model, visual_trainable=True):
    """Build LoRA / DoRA / AdaLoRA config while keeping original LoRA defaults unchanged."""
    variant = get_lora_variant(args)
    r = int(getattr(args, "lora_r", 8))
    alpha = int(getattr(args, "lora_alpha", 16))
    dropout = float(getattr(args, "lora_dropout", 0.1))

    if visual_trainable:
        target_modules = [
            "qkv", "proj", "fc2", "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "gate_proj", "down_proj"
        ]
        common_kwargs = dict(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
        )
    else:
        num_layers = model.config.num_hidden_layers if hasattr(model.config, 'num_hidden_layers') else model.config.text_config.num_hidden_layers
        pattern = r'layers'
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "gate_proj", "down_proj"
        ]
        common_kwargs = dict(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            layers_pattern=pattern,
            layers_to_transform=list(range(num_layers)),
        )

    if variant == "adalora":
        return AdaLoraConfig(
            init_r=int(getattr(args, "adalora_init_r", 12)),
            target_r=int(getattr(args, "adalora_target_r", r)),
            tinit=int(getattr(args, "adalora_tinit", 10)),
            tfinal=int(getattr(args, "adalora_tfinal", 10)),
            deltaT=int(getattr(args, "adalora_deltaT", 10)),
            total_step=int(getattr(args, "adalora_total_step", 1000)),
            **common_kwargs,
        )

    if variant == "dora":
        return LoraConfig(r=r, use_dora=True, **common_kwargs)

    return LoraConfig(r=r, **common_kwargs)


def load_base_model(args):
    model_path = args.llm_directory + f"{args.model}"
    if args.model == "Qwen2.5-VL-3B-Instruct":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device)
    elif args.model == "Qwen2-VL-2B-Instruct":
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device)
    elif args.model == "Qwen2.5-VL-7B-Instruct":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device)
    elif args.model == "llava-hf/llava-1.5-7b-hf":
        model = LlavaForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory)
    elif args.model == "Qwen/Qwen3-VL-8B-Instruct":
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory, local_files_only=True)
    elif args.model == "google/gemma-3-12b-it":
        if Gemma3ForConditionalGeneration is None:
            raise ImportError("Gemma3ForConditionalGeneration is not available in this transformers version.")
        model = Gemma3ForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory, local_files_only=True)
    elif args.model == "llava-hf/llava-v1.6-vicuna-7b-hf":
        model = LlavaNextForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory, local_files_only=True)
    elif args.model == "Qwen/Qwen3-VL-4B-Instruct":
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory, local_files_only=True)
    return model


def load_model(args, visual_trainable=True):
    model = load_base_model(args)
    lora_config = build_lora_config_for_model(args, model, visual_trainable=visual_trainable)
    print(f"[LoRA Variant] using variant={get_lora_variant(args)}")
    print(f"[LoRA Variant] save/load path={resolve_peft_path(args)}")
    model = get_peft_model(model, lora_config)
    print("************full peft model************")
    print(model)
    model.print_trainable_parameters()
    model.to(args.device)
    return model

def load_peft_model(args, trainable=False, identifier=""):

    model_path = args.llm_directory + f"{args.model}"
    peft_path = resolve_peft_path(args, identifier)
    print("Loading model: " + peft_path)
    if args.model == "Qwen2-VL-2B-Instruct":
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    elif args.model == "Qwen2.5-VL-3B-Instruct":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    elif args.model == "Qwen2.5-VL-7B-Instruct":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    elif args.model == "llava-hf/llava-1.5-7b-hf":
        model = LlavaForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory)
    elif args.model == "Qwen/Qwen3-VL-8B-Instruct":
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory,local_files_only=True)
    elif args.model == "google/gemma-3-12b-it":
        if Gemma3ForConditionalGeneration is None:
            raise ImportError("Gemma3ForConditionalGeneration is not available in this transformers version.")
        model = Gemma3ForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory,local_files_only=True)
    elif args.model == "llava-hf/llava-v1.6-vicuna-7b-hf":
        model = LlavaNextForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory,local_files_only=True)
    elif args.model == "Qwen/Qwen3-VL-4B-Instruct":
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory,local_files_only=True)
    model = PeftModel.from_pretrained(model, peft_path, is_trainable=trainable)
    model.to(args.device)
    return model


def _get_last_layer_index(model):
    """
     LoRA ,.
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return len(model.model.layers) - 1
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return len(model.language_model.model.layers) - 1
    if hasattr(model, "config"):
        num_layers = getattr(model.config, "num_hidden_layers", getattr(getattr(model.config, "text_config", None), "num_hidden_layers", None))
        if num_layers:
            return num_layers - 1
    raise ValueError(",.")


def build_tail_lora_config(model, target_modules=None, r=4, alpha=8, dropout=0.05, layers_pattern="layers"):
    """
     LoRA , adapter .
    """
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]
    last_idx = _get_last_layer_index(model)
    print(f"last_idx: {last_idx}")
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        layers_pattern=layers_pattern,
        layers_to_transform=[last_idx],
    )


def register_user_tail_adapters(model, user_ids, args=None, target_modules=None, r=4, alpha=8, dropout=0.05, layers_pattern="layers", prefix="user_tail"):
    """
     LoRA adapter.
    
     ICSP " LoRA"( args  icsp_critical_layers_*.json):
      -  JSON  layers.<idx>.mlp.{down_proj/up_proj/gate_proj}  lm_head  LoRA.
      -  LoRA,.
    
    ," lm_head"  " block" .
    
    : GPU , adapter  GPU , CPU .
    """
    # ( args)
    target_device = None
    if args is not None and hasattr(args, 'device'):
        target_device = args.device
        # 
        try:
            current_device = next(model.parameters()).device
            if str(current_device) != target_device:
                print(f"[register_user_tail_adapters] : {target_device}")
                model.to(target_device)
        except StopIteration:
            # ,
            pass
    
    #  ICSP  LoRA( args)
    tail_config = None
    if args is not None:
        model_tag = args.model.replace("/", "_")
        icsp_path = os.path.join(
            args.output_file_path,
            f"icsp_critical_layers_{model_tag}_{args.dataset}.json",
        )
        if os.path.exists(icsp_path):
            print(f"[register_user_tail_adapters]  ICSP , LoRA : {icsp_path}")
            with open(icsp_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            critical_modules = cfg.get("critical_modules", [])
            layer_indices = set()
            proj_suffixes = set()
            include_lm_head = False
            for module_path in critical_modules:
                if not isinstance(module_path, str):
                    continue
                path = module_path
                if "lm_head" in path:
                    include_lm_head = True
                m = re.search(r"layers\.(\d+)\.", path)
                if m:
                    layer_indices.add(int(m.group(1)))
                suffix = path.split(".")[-1]
                if suffix not in ("lm_head", ""):
                    proj_suffixes.add(suffix)
            proj_target_modules = sorted(proj_suffixes)
            if include_lm_head:
                proj_target_modules.append("lm_head")
            print(f"[register_user_tail_adapters] ICSP : {sorted(layer_indices)}")
            print(f"[register_user_tail_adapters] ICSP : {proj_target_modules}")
            tail_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=proj_target_modules,
                layers_pattern="layers",
                layers_to_transform=sorted(layer_indices) if layer_indices else None,
                modules_to_save=[],
            )
        else:
            print(f"[register_user_tail_adapters]  ICSP , lm_head / : {icsp_path}")

    #  ICSP ,
    if tail_config is None:
        #  lm_head 
        has_lm_head = hasattr(model, "lm_head") or any("lm_head" in name for name, _ in model.named_modules())
        
        if not has_lm_head:
            #  lm_head, transformer block 
            print(": lm_head , transformer block ")
            tail_config = build_tail_lora_config(model, target_modules=target_modules, r=r, alpha=alpha, dropout=dropout, layers_pattern=layers_pattern)
        else:
            # (lm_head)
            tail_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=["lm_head"],  # 
                modules_to_save=[],  #  lm_head, LoRA
            )
            print(f"(lm_head)LoRA ,r={r}, alpha={alpha}")
    
    success_count = 0
    #  adapter, GPU 
    batch_size = 50  #  50  adapter 
    
    for idx, uid in enumerate(user_ids):
        adapter_name = f"{prefix}_{uid}"
        if adapter_name not in getattr(model, "peft_config", {}):
            try:
                # add_adapter 
                #  GPU , GPU 
                model.add_adapter(adapter_name, tail_config)
                success_count += 1
                
                #  GPU ,
                if (success_count % batch_size == 0) and target_device and target_device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    print(f"   {success_count}/{len(user_ids)}  adapter, GPU ...")
            except Exception as e:
                print(f": {uid}  adapter : {e}")
                raise
        else:
            print(f":adapter {adapter_name} ,")
    
    #  GPU 
    if target_device and target_device.startswith("cuda"):
        torch.cuda.empty_cache()
    
    print(f" {success_count}/{len(user_ids)}  LoRA adapters")
    return model


def load_shared_model_with_user_adapter(args, user_id=None, save_identifier="", trainable=True, load_user_adapters=True):
    """
    () adapter.
    
    :
    model_caches/
      {model}_{dataset}_batch{bs}_epochs{ep}_img_resize{res}/
        shared_adapter/
          shared_adapter.pt
        user_adapters/
          user_{uid}.pt
        adapter_mapping.json
        full_model/ ()
          adapter_config.json, adapter_model.safetensors, ...
    
    :(full_model),.
    ,.
    
    Args:
        args: 
        user_id: ,ID.None,adapter
        save_identifier: ()
        trainable: 
        load_user_adapters:  adapters. False, adapter( use_shared_only )
    
    Returns:
        model: adapter(adapter)
    """
    import os
    import json
    
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    base_save_dir = resolve_peft_path(args, save_identifier).rstrip("/") + "/"
    full_model_dir = os.path.join(base_save_dir, "full_model")
    shared_adapter_dir = os.path.join(base_save_dir, "shared_adapter")
    shared_adapter_path = os.path.join(shared_adapter_dir, "shared_adapter.pt")
    mapping_path = os.path.join(base_save_dir, "adapter_mapping.json")
    
    # -----------------------------
    # 1)  PEFT 
    # -----------------------------
    if os.path.exists(full_model_dir) and os.path.exists(os.path.join(full_model_dir, "adapter_config.json")):
        print(f": {full_model_dir}")
        model_path = args.llm_directory + f"{args.model}"
        if args.model == "Qwen2-VL-2B-Instruct":
            base_model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        elif args.model == "Qwen2.5-VL-3B-Instruct":
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        elif args.model == "Qwen2.5-VL-7B-Instruct":
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        elif args.model == "llava-hf/llava-1.5-7b-hf":
            base_model = LlavaForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory)
        elif args.model == "Qwen/Qwen3-VL-8B-Instruct":
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=args.device, cache_dir=args.llm_directory)
        
        model = PeftModel.from_pretrained(base_model, full_model_dir, is_trainable=trainable)
        print(f"[OK] ")
    
    # -----------------------------
    # 2) : adapter 
    #    -  LoRA('default')  PEFT 
    #    -  adapter_mapping.json  adapter
    # -----------------------------
    else:
        print(f" adapter  +  LoRA")
        if not os.path.exists(mapping_path):
            raise FileNotFoundError(
                f" adapter_mapping.json: {mapping_path} ,"
                f" train_user_tail_exp ."
            )
        
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        
        shared_info = mapping.get("shared_adapter", None)
        shared_name = (shared_info or {}).get("name", "default")
        user_adapter_prefix = mapping.get("user_adapter_prefix", "user_tail")
        all_user_ids = mapping.get("user_ids", [])
        
        #  user_id,;
        if user_id is not None:
            target_user_ids = [str(user_id)] if str(user_id) in all_user_ids else []
            if not target_user_ids:
                print(f":adapter_mapping.json  {user_id} , adapter")
        else:
            target_user_ids = list(all_user_ids)
        
        # 2.1  LoRA  PEFT ( load_model)
        #     : LoRA , shared_adapter.pt 
        model = load_model(args, visual_trainable=True)
        
        # 2.2 (GPU), CPU-GPU 
        model.to(args.device)
        print(f": {args.device}")
        
        # 2.3  adapter ( GPU)
        if os.path.exists(shared_adapter_path):
            print(f" adapter : {shared_adapter_path} (adapter : {shared_name})")
            # , CPU 
            shared_weights = torch.load(shared_adapter_path, map_location=args.device)
            missing_keys, unexpected_keys = model.load_state_dict(shared_weights, strict=False)
            if missing_keys:
                print(f"  : adapter  {len(missing_keys)} ()")
            #  CPU 
            del shared_weights
            torch.cuda.empty_cache() if args.device.startswith("cuda") else None
            print("[OK]  adapter ")
            
            # 2.3.1  ICSP 
            try:
                from revoke_train_eval import _permanently_zero_shared_lora_on_critical_modules
                import json
                import re
                
                #  ICSP 
                model_tag = args.model.replace("/", "_")
                icsp_config_path = os.path.join(
                    args.output_file_path,
                    f"icsp_critical_layers_{model_tag}_{args.dataset[:5]}.json"
                )
                
                if os.path.exists(icsp_config_path):
                    print(f"\n>>>  ICSP  adapter ...")
                    with open(icsp_config_path, 'r', encoding='utf-8') as f:
                        icsp_config = json.load(f)
                    critical_modules = icsp_config.get("critical_modules", [])
                    
                    # 
                    critical_patterns = []
                    critical_layer_indices = set()
                    critical_module_suffixes = set()
                    
                    for module_path in critical_modules:
                        if isinstance(module_path, str):
                            # 
                            match = re.search(r"layers\.(\d+)", module_path)
                            if match:
                                critical_layer_indices.add(int(match.group(1)))
                            
                            # 
                            suffix = module_path.split(".")[-1]
                            if suffix and suffix != "lm_head":
                                critical_module_suffixes.add(suffix)
                            
                            # 
                            if module_path.startswith("model."):
                                critical_patterns.append(module_path[len("model."):])
                            else:
                                critical_patterns.append(module_path)
                    
                    print(f"[]  ICSP  {len(critical_layer_indices)} : {sorted(critical_layer_indices)}")
                    print(f"[] : {sorted(critical_module_suffixes)}")
                    
                    # 
                    zeroed_params = _permanently_zero_shared_lora_on_critical_modules(
                        model,
                        shared_name,
                        critical_patterns,
                        critical_layer_indices=critical_layer_indices,
                        critical_module_suffixes=critical_module_suffixes
                    )
                    
                    if zeroed_params:
                        print(f"[*]  adapter '{shared_name}'  {len(zeroed_params)} ")
                        print(f"     adapter, adapter ")
                    else:
                        print(f"[*] : adapter '{shared_name}' ")
                else:
                    print(f":ICSP : {icsp_config_path},")
            except Exception as e:
                print(f": adapter : {e}")
                import traceback
                traceback.print_exc()
            
            #  adapter 
            try:
                from revoke_train_eval import verify_shared_adapter_parameters
                verify_shared_adapter_parameters(model, shared_name, args)
            except Exception as e:
                print(f": adapter : {e}")
        else:
            print(f": adapter : {shared_adapter_path} ,")
        
        # 2.4  adapters()
        #  load_user_adapters=False, adapter 
        if target_user_ids and load_user_adapters:
            print(f" {len(target_user_ids)}  LoRA adapters,: {target_user_ids[:10]}")
            # ( GPU )
            model = register_user_tail_adapters(
                model,
                user_ids=target_user_ids,
                args=args,
                prefix=user_adapter_prefix,
            )
            
            # ( GPU, CPU )
            user_adapters_info = mapping.get("user_adapters", {})
            loaded_count = 0
            for uid in target_user_ids:
                info = user_adapters_info.get(uid, {})
                user_path = info.get(
                    "adapter_path",
                    os.path.join(base_save_dir, "user_adapters", f"user_{uid}.pt"),
                )
                if not os.path.exists(user_path):
                    print(f"  : {uid}  adapter : {user_path} ,")
                    continue
                
                #  GPU, CPU 
                user_weights = torch.load(user_path, map_location=args.device)
                missing_keys, unexpected_keys = model.load_state_dict(user_weights, strict=False)
                if missing_keys:
                    print(f"    : {uid} adapter  {len(missing_keys)} ()")
                
                # ,
                del user_weights
                loaded_count += 1
                
                #  50  adapter  GPU ( GPU)
                if loaded_count % 50 == 0 and args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    print(f"     {loaded_count}/{len(target_user_ids)}  adapter, GPU ...")
            
            # 
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[OK]  adapter ( {loaded_count} )")
        else:
            print(": adapter,")
    
    # ()
    if not hasattr(model, 'device') or str(next(model.parameters()).device) != args.device:
        model.to(args.device)
    
    return model

# Backward-compatible name expected by train_eval_lora_variants.py.
def build_peft_cache_path(args, save_identifier=""):
    return resolve_peft_path(args, save_identifier)
