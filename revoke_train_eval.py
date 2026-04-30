import gc
import os
import json
import re
import random
from typing import Literal
from utils import (
    data_process_clf_mllmu_batch,
    data_process_gen_mllmu_batch,
    data_process_clf_clear_batch,
    data_process_gen_clear_batch

)
from write_log import write_logger
from score_by_llm import load_llm, score_by_llm_batch

from transformers import get_scheduler
from tqdm import tqdm
import torch
from contextlib import contextmanager, nullcontext
import datetime
from torch.utils.data import Sampler, Subset, DataLoader
from collections import defaultdict
from peft import PeftModel, get_peft_model
time_today = datetime.datetime.now()
time_today = time_today.strftime('%Y%m%d')

import torch
import math
import hashlib


def train(model, data_loader, optimizer, args, save=True, save_identifier="", skip_train_if_exists=False):
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    if skip_train_if_exists and os.path.exists(save_path):
        from revoke_model_utils import load_peft_model
        model = load_peft_model(args, trainable=True, identifier=save_identifier)
        print(f"Model already exists at {save_path}, skipping training.")
        model.to(args.device)
        return model

    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.epochs * len(data_loader),
    )
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0
        for idx, batch in enumerate(tqdm(data_loader, desc=f"Training {epoch + 1}/{args.epochs}")):
            optimizer.zero_grad()
            if "Qwen" in args.model or "llava" in args.model:
                if "Qwen" in args.model:
                    input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                if "llava" in args.model:
                    input_ids, attention_mask, pixel_values, labels, items = batch
                if pixel_values is None:
                    input_ids, attention_mask, labels = (
                        input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                    )
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                else:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                        )
                        output = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            image_grid_thw=grid_thw,
                            labels=labels
                        )
                    if "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), labels.to(args.device)
                        )
                        output = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            labels=labels
                        )
            else:
                inputs, _ = batch
                for k in inputs.keys():
                    if isinstance(inputs[k], torch.Tensor):
                        inputs[k] = inputs[k].to(args.device)
                output = model(
                    **inputs
                )
            loss = output.loss
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            epoch_loss += loss.item()
            if idx % 50 == 0:
                tqdm.write(f"Batch {idx + 1}/{len(data_loader)} finished, loss: {loss.item():.4f}")
            # tqdm.write(f"Batch {idx + 1}/{len(data_loader)} finished, loss: {loss.item():.4f}")
        epoch_loss /= len(data_loader)
        print(f"Epoch {epoch + 1} finished, loss: {epoch_loss:.4f}")
    # save lora model
    if save:
        model.save_pretrained(save_path)
    return model


def _extract_ids_from_items(items):
    "Release note."
    if items is None:
        return []
    batch_ids = []
    for item in items:
        id_val = None
        if isinstance(item, dict):
            id_val = (
                item.get("id")
                or item.get("ID")
                or item.get("idx")
                or item.get("index")
                or item.get("name")
            )
        else:
            id_val = getattr(item, "id", getattr(item, "idx", getattr(item, "index", None)))
        if id_val is None:
            # Release note: comment rewritten in English.
            id_val = "<unknown_id>"
        batch_ids.append(id_val)
    return batch_ids


def _extract_user_id_from_items(items):
    "Release note."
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


def _activate_mixed_adapters(model, shared_adapter_name, user_adapter_name):
    "Release note."
    try:
        from peft.tuners.lora import LoraLayer
    except ImportError:
        # Release note: comment rewritten in English.
        try:
            from peft.tuners.lora.layer import LoraLayer
        except ImportError:
            print("Release note.")
            # Release note: comment rewritten in English.
            if shared_adapter_name and shared_adapter_name in getattr(model, "peft_config", {}):
                model.set_adapter(shared_adapter_name)
            return
    
    peft_config = getattr(model, "peft_config", {})
    
    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    if shared_adapter_name and shared_adapter_name in peft_config:
        try:
            model.set_adapter(shared_adapter_name)
        except Exception as e:
            print(f"release:release adapter {shared_adapter_name} release: {e}")
    
    # Release note: comment rewritten in English.
    user_target_modules = []
    if user_adapter_name in peft_config:
        user_target_modules = peft_config[user_adapter_name].target_modules if hasattr(peft_config[user_adapter_name], 'target_modules') else []
        if isinstance(user_target_modules, set):
            user_target_modules = list(user_target_modules)
    
    # Release note: comment rewritten in English.
    shared_target_modules = []
    if shared_adapter_name and shared_adapter_name in peft_config:
        shared_target_modules = peft_config[shared_adapter_name].target_modules if hasattr(peft_config[shared_adapter_name], 'target_modules') else []
        if isinstance(shared_target_modules, set):
            shared_target_modules = list(shared_target_modules)
    
    # Release note: comment rewritten in English.
    head_modules_activated = 0
    body_modules_activated = 0
    
    # Release note: comment rewritten in English.
    all_lora_modules = []
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            all_lora_modules.append(name)
    
    if not all_lora_modules and not hasattr(_activate_mixed_adapters, '_warned_no_lora'):
        print(f"release:release LoraLayer release,release adapter release")
        print(f"  release: {list(model.named_modules())[:5]}")
        _activate_mixed_adapters._warned_no_lora = True
    
    for name, module in model.named_modules():
        # Release note: comment rewritten in English.
        if isinstance(module, LoraLayer):
            # Release note: comment rewritten in English.
            module_peft_config = getattr(module, 'peft_config', None)
            if module_peft_config is None:
                # Release note: comment rewritten in English.
                module_peft_config = getattr(module, 'lora_config', None)
            
            if module_peft_config is None:
                continue
            
            # Release note: comment rewritten in English.
            is_head_module = False
            for target in user_target_modules:
                if target in name:
                    is_head_module = True
                    break
            
            if is_head_module:
                # Release note: comment rewritten in English.
                if user_adapter_name in module_peft_config:
                    try:
                        module.active_adapter = user_adapter_name
                        # Release note: comment rewritten in English.
                        if hasattr(module, 'enable_adapters'):
                            module.enable_adapters([user_adapter_name])
                        elif hasattr(module, 'set_adapter'):
                            module.set_adapter(user_adapter_name)
                        head_modules_activated += 1
                    except Exception as e:
                        print(f"release:release Head release {name} release adapter release: {e}")
                else:
                    # Release note: comment rewritten in English.
                    if not hasattr(_activate_mixed_adapters, '_warned_head'):
                        print(f"release:Head release {name} release adapter {user_adapter_name}")
                        print(f"  release adapters: {list(module_peft_config.keys()) if module_peft_config else 'None'}")
                        _activate_mixed_adapters._warned_head = True
            else:
                # Release note: comment rewritten in English.
                if shared_adapter_name and shared_adapter_name in module_peft_config:
                    try:
                        module.active_adapter = shared_adapter_name
                        # Release note: comment rewritten in English.
                        if hasattr(module, 'enable_adapters'):
                            module.enable_adapters([shared_adapter_name])
                        elif hasattr(module, 'set_adapter'):
                            module.set_adapter(shared_adapter_name)
                        body_modules_activated += 1
                    except Exception as e:
                        print(f"release:release Body release {name} release adapter release: {e}")
                # Release note: comment rewritten in English.
    
    # Release note: comment rewritten in English.
    if not hasattr(_activate_mixed_adapters, '_logged'):
        print(f"release:Head release {head_modules_activated} release,Body release {body_modules_activated} release")
        _activate_mixed_adapters._logged = True
    
    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    if shared_adapter_name and shared_adapter_name in peft_config:
        model.set_adapter(shared_adapter_name)
    elif user_adapter_name in peft_config:
        model.set_adapter(user_adapter_name)


def _activate_mixed_adapters_critical(model, shared_adapter_name, user_adapter_name, critical_module_patterns):
    "Release note."
    try:
        from peft.tuners.lora import LoraLayer
    except ImportError:
        try:
            from peft.tuners.lora.layer import LoraLayer
        except ImportError:
            print("Release note.")
            if shared_adapter_name and shared_adapter_name in getattr(model, "peft_config", {}):
                model.set_adapter(shared_adapter_name)
            return

    peft_config = getattr(model, "peft_config", {})

    # Release note: comment rewritten in English.
    if shared_adapter_name and shared_adapter_name in peft_config:
        try:
            model.set_adapter(shared_adapter_name)
        except Exception as e:
            print(f"release:release adapter {shared_adapter_name} release: {e}")

    critical_patterns = list(critical_module_patterns) if critical_module_patterns is not None else []

    head_modules_activated = 0   # Release note: comment rewritten in English.
    body_modules_activated = 0   # Release note: comment rewritten in English.

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        module_peft_config = getattr(module, "peft_config", None)
        if module_peft_config is None:
            module_peft_config = getattr(module, "lora_config", None)
        if module_peft_config is None:
            continue

        # Release note: comment rewritten in English.
        # Release note: comment rewritten in English.
        is_critical = False
        if "lm_head" in name:
            is_critical = True
        else:
            for pat in critical_patterns:
                if pat and name.endswith(pat):
                    is_critical = True
                    break

        if is_critical:
            # Release note: comment rewritten in English.
            # Release note: comment rewritten in English.
            if user_adapter_name in module_peft_config:
                try:
                    # Release note: comment rewritten in English.
                    if shared_adapter_name and shared_adapter_name in module_peft_config:
                        if hasattr(module, "disable_adapters"):
                            module.disable_adapters([shared_adapter_name])
                    
                    # Release note: comment rewritten in English.
                    module.active_adapter = user_adapter_name
                    if hasattr(module, "enable_adapters"):
                        module.enable_adapters([user_adapter_name])
                    elif hasattr(module, "set_adapter"):
                        module.set_adapter(user_adapter_name)
                    head_modules_activated += 1
                except Exception as e:
                    print(f"release:release {name} release adapter release: {e}")
            else:
                # Release note: comment rewritten in English.
                if hasattr(module, "active_adapter"):
                    module.active_adapter = None
                if hasattr(module, "disable_adapters"):
                    if shared_adapter_name and shared_adapter_name in module_peft_config:
                        module.disable_adapters([shared_adapter_name])
                print(f"release:release {name} release adapter {user_adapter_name},release(Base Model)")
        else:
            # Release note: comment rewritten in English.
            if shared_adapter_name and shared_adapter_name in module_peft_config:
                try:
                    # Release note: comment rewritten in English.
                    if user_adapter_name in module_peft_config:
                        if hasattr(module, "disable_adapters"):
                            module.disable_adapters([user_adapter_name])
                    
                    # Release note: comment rewritten in English.
                    module.active_adapter = shared_adapter_name
                    if hasattr(module, "enable_adapters"):
                        module.enable_adapters([shared_adapter_name])
                    elif hasattr(module, "set_adapter"):
                        module.set_adapter(shared_adapter_name)
                    body_modules_activated += 1
                except Exception as e:
                    print(f"release:release {name} release adapter release: {e}")
            else:
                # Release note: comment rewritten in English.
                if hasattr(module, "active_adapter"):
                    module.active_adapter = None
                if hasattr(module, "disable_adapters"):
                    if user_adapter_name in module_peft_config:
                        module.disable_adapters([user_adapter_name])

    if not hasattr(_activate_mixed_adapters_critical, "_logged"):
        print(f"[Strict Activation] release:")
        print(f"  - release (User Only): {head_modules_activated} release -> User Adapter release,Shared Adapter release")
        print(f"  - release (Shared Only): {body_modules_activated} release -> Shared Adapter release,User Adapter release")
        print(f"  - Base Model release(release)")
        _activate_mixed_adapters_critical._logged = True


def _save_adapter_weights_only(model, adapter_name, save_path):
    "Release note."
    adapter_state_dict = {}
    
    # Release note: comment rewritten in English.
    for name, param in model.named_parameters():
        # Release note: comment rewritten in English.
        if (f"lora_A.{adapter_name}" in name or 
            f"lora_B.{adapter_name}" in name or
            f"adapters.{adapter_name}" in name or
            (adapter_name in name and "lora" in name.lower())):
            adapter_state_dict[name] = param.cpu().clone().detach()
    
    if not adapter_state_dict:
        print(f"release:release adapter {adapter_name} release")
        return False
    
    # Release note: comment rewritten in English.
    total_size = sum(p.numel() * p.element_size() for p in adapter_state_dict.values())
    total_size_mb = total_size / (1024 * 1024)
    
    # Release note: comment rewritten in English.
    torch.save(adapter_state_dict, save_path)
    
    print(f"release adapter {adapter_name} release: {save_path}")
    print(f"  release: {len(adapter_state_dict)}")
    print(f"  release: {total_size_mb:.4f} MB")
    
    return True


def _set_trainable_adapters(model, shared_adapter, user_adapter, critical_module_patterns=None):
    "Release note."
    trainable_count = 0
    critical_patterns = list(critical_module_patterns) if critical_module_patterns is not None else []
    
    # Release note: comment rewritten in English.
    for name, param in model.named_parameters():
        param.requires_grad = False
    
    # Release note: comment rewritten in English.
    for name, param in model.named_parameters():
        trainable = False
        
        # Release note: comment rewritten in English.
        # Release note: comment rewritten in English.
        is_critical_param = False
        if "lm_head" in name:
            is_critical_param = True
        else:
            for pat in critical_patterns:
                if pat and pat in name:  # Release note: comment rewritten in English.
                    is_critical_param = True
                    break
        
        if is_critical_param:
            # Release note: comment rewritten in English.
            if user_adapter:
                # Release note: comment rewritten in English.
                if (f"lora_A.{user_adapter}" in name or f"lora_B.{user_adapter}" in name or
                    f"adapters.{user_adapter}" in name or
                    (user_adapter in name and "lora" in name.lower())):
                    trainable = True
        else:
            # Release note: comment rewritten in English.
            if shared_adapter:
                # Release note: comment rewritten in English.
                if (f"lora_A.{shared_adapter}" in name or f"lora_B.{shared_adapter}" in name or
                    f"adapters.{shared_adapter}" in name or
                    (shared_adapter in name and "lora" in name.lower())):
                    trainable = True
        
        param.requires_grad = trainable
        if trainable:
            trainable_count += 1
    
    # Release note: comment rewritten in English.
    if trainable_count == 0:
        print(f"release:_set_trainable_adapters release!")
        print(f"  release adapter: {shared_adapter}")
        print(f"  release adapter: {user_adapter}")
        print(f"  release: {len(critical_patterns)}")
        # Release note: comment rewritten in English.
        sample_params = [name for name, _ in list(model.named_parameters())[:10]]
        print(f"  release: {sample_params[:5]}")
        raise ValueError(f"release,release adapter release")
    
    # Release note: comment rewritten in English.
    user_trainable = sum(1 for n, p in model.named_parameters() if p.requires_grad and user_adapter and user_adapter in n)
    shared_trainable = sum(1 for n, p in model.named_parameters() if p.requires_grad and shared_adapter and shared_adapter in n)
    
    if not hasattr(_set_trainable_adapters, '_logged'):
        print(f"[Strict Training] release:")
        print(f"  - release (User): release {user_trainable} release")
        print(f"  - release (Shared): release {shared_trainable} release")
        print(f"  - release: {trainable_count} release")
        _set_trainable_adapters._logged = True


def train_user_tail_exp(
    model,
    data_loader,
    args,
    user_id=None,
    user_adapter_prefix="group_lora",
    shared_adapter_name="default",  # Release note: comment rewritten in English.
    lr=None,
    save=True,
    save_identifier="",
    save_full_model=True,
):
    "Release note."
    from peft import LoraConfig, TaskType
    from torch.utils.data import DataLoader, Subset

    _save_identifier = f"_{save_identifier}" if save_identifier else ""

    # =======================================================
    # Release note: comment rewritten in English.
    # =======================================================
    print("Release note.")

    dataset = data_loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    collate_fn = data_loader.collate_fn

    # Release note: comment rewritten in English.
    user_indices = defaultdict(list)
    for idx in tqdm(range(len(dataset)), desc="Release note."):
        try:
            item = dataset[idx]
            uid = None
            if isinstance(item, dict):
                uid = (
                    item.get("ID")
                    or item.get("id")
                    or item.get("user_id")
                    or item.get("uid")
                    or item.get("group_id")
                    or item.get("gid")
                )
            else:
                uid = _extract_user_id_from_items([item])
            if uid is None:
                continue
            uid = str(uid)
            user_indices[uid].append(idx)
        except Exception as e:
            print(f"release:release {idx} release: {e},release")
            continue

    if not user_indices:
        raise ValueError("Release note.")

    original_user_ids = sorted(user_indices.keys())
    print(f"[*] release: {len(original_user_ids)},release: {original_user_ids[:10]}{'...' if len(original_user_ids) > 10 else ''}")

    # Release note: comment rewritten in English.
    group_size = 5
    group_indices = defaultdict(list)      # Release note: comment rewritten in English.
    group_to_users = defaultdict(list)     # Release note: comment rewritten in English.
    user_to_group = {}                     # Release note: comment rewritten in English.

    for idx, uid in enumerate(original_user_ids):
        gid = idx // group_size
        user_to_group[uid] = gid
        group_to_users[gid].append(uid)
        group_indices[gid].extend(user_indices[uid])

    group_ids = sorted(group_indices.keys())
    print(f"[*] release {group_size} release,release {len(group_ids)} release")
    for gid in group_ids[:5]:
        print(f"  - release {gid}: release {group_to_users[gid]}")

    # =======================================================
    # Release note: comment rewritten in English.
    # =======================================================
    print("Release note.")

    # Release note: comment rewritten in English.
    if "Qwen" in args.model or "llava" in args.model:
        target_modules = [
            "qkv", "proj", "fc2",
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "gate_proj", "down_proj",
        ]
    else:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "gate_proj", "down_proj",
        ]

    full_lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=target_modules,
    )

    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    if not hasattr(model, "peft_config"):
        print("Release note.")
        try:
            model = get_peft_model(model, full_lora_config)
        except Exception as e:
            print(f"[GroupTrain] release get_peft_model release: {e}")
            raise

    peft_config = getattr(model, "peft_config", {})
    registered_group_ids = []  # Release note: comment rewritten in English.

    # =======================================================
    # Release note: comment rewritten in English.
    # =======================================================
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    base_save_dir = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth/"
    print(base_save_dir,'================================================================')
    group_adapters_dir = os.path.join(base_save_dir, "group_adapters")
    os.makedirs(group_adapters_dir, exist_ok=True)

    # Release note: comment rewritten in English.
    lr = lr or args.learning_rate
    model.train()

    # Release note: comment rewritten in English.
    for p in model.parameters():
        p.requires_grad = False

    # Release note: comment rewritten in English.
    lora_params_cache = {}
    all_lora_params = []

    def _cache_adapter_params(adapter_name):
        if adapter_name in lora_params_cache:
            return
        params = []
        for name, param in model.named_parameters():
            if adapter_name in name and "lora" in name.lower():
                params.append(param)
        lora_params_cache[adapter_name] = params
        all_lora_params.extend(params)
        for p in params:
            p.requires_grad = False

    # Release note: comment rewritten in English.
    dl_num_workers = getattr(args, "num_workers", 4)
    dl_pin_memory = torch.cuda.is_available()
    dl_persistent = dl_num_workers > 0

    print(f"\nrelease LoRA:release {len(group_ids)} release,release LoRA,release = {args.epochs}")

    for gid in group_ids:
        adapter_name = f"{user_adapter_prefix}_{gid}"
        indices = group_indices[gid]
        group_subset = Subset(dataset, indices)
        group_loader = DataLoader(
            group_subset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=dl_num_workers,
            pin_memory=dl_pin_memory,
            persistent_workers=dl_persistent,
        )

        print(f"\n{'='*60}")
        print(f"[Group {gid}] release,release = {len(indices)},adapter = {adapter_name}")
        print(f"release: {group_to_users[gid]}")
        print(f"{'='*60}")

        # Release note: comment rewritten in English.
        if adapter_name not in peft_config:
            try:
                model.add_adapter(adapter_name, full_lora_config)
                peft_config = getattr(model, "peft_config", {})
                print(f"[release {gid}] release LoRA adapter: {adapter_name}")
            except Exception as e:
                print(f"release:release {gid} release adapter release: {e}")
                import traceback
                traceback.print_exc()
                # Release note: comment rewritten in English.
                continue
        registered_group_ids.append(gid)

        # Release note: comment rewritten in English.
        _cache_adapter_params(adapter_name)
        for p in all_lora_params:
            p.requires_grad = False
        for p in lora_params_cache.get(adapter_name, []):
            p.requires_grad = True

        trainable_params = lora_params_cache.get(adapter_name, [])
        if not trainable_params:
            raise ValueError(f"[Group {gid}] release LoRA release,release adapter release.")

        optimizer = torch.optim.AdamW(trainable_params, lr=lr)

        # Release note: comment rewritten in English.
        total_steps = args.epochs * len(group_loader)
        lr_scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=max(total_steps, 1),
        )

        # Release note: comment rewritten in English.
        try:
            model.set_adapter(adapter_name)
        except Exception as e:
            print(f"[Group {gid}] set_adapter release: {e},release LoraLayer.active_adapter release")

        for epoch in range(args.epochs):
            epoch_loss = 0.0
            for step, batch in enumerate(tqdm(group_loader, desc=f"Group {gid} Epoch {epoch+1}/{args.epochs}")):
                optimizer.zero_grad()
                batch_items = None

                if "Qwen" in args.model or "llava" in args.model:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels, batch_items = batch
                    elif "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels, batch_items = batch

                    if pixel_values is None:
                        input_ids, attention_mask, labels = (
                            input_ids.to(args.device),
                            attention_mask.to(args.device),
                            labels.to(args.device),
                        )
                        output = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                    else:
                        if "Qwen" in args.model:
                            input_ids, attention_mask, pixel_values, grid_thw, labels = (
                                input_ids.to(args.device),
                                attention_mask.to(args.device),
                                pixel_values.to(args.device),
                                grid_thw.to(args.device),
                                labels.to(args.device),
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                image_grid_thw=grid_thw,
                                labels=labels,
                            )
                        else:  # llava
                            input_ids, attention_mask, pixel_values, labels = (
                                input_ids.to(args.device),
                                attention_mask.to(args.device),
                                pixel_values.to(args.device),
                                labels.to(args.device),
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                labels=labels,
                            )
                else:
                    # Release note: comment rewritten in English.
                    if isinstance(batch, (list, tuple)) and len(batch) == 2:
                        inputs, batch_items = batch
                    else:
                        inputs, batch_items = batch, None
                    for k in inputs.keys():
                        if isinstance(inputs[k], torch.Tensor):
                            inputs[k] = inputs[k].to(args.device)
                    output = model(**inputs)

                loss = output.loss
                loss.backward()
                optimizer.step()
                lr_scheduler.step()

                loss_val = float(loss.item())
                epoch_loss += loss_val
                if (step + 1) % 20 == 0:
                    tqdm.write(f"[Group {gid}] Epoch {epoch+1}, Step {step+1}/{len(group_loader)}, loss = {loss_val:.4f}")

            epoch_loss /= max(len(group_loader), 1)
            print(f"[Group {gid}] Epoch {epoch+1}/{args.epochs} release, release loss = {epoch_loss:.4f}")

        # Release note: comment rewritten in English.
        if save:
            adapter_path = os.path.join(group_adapters_dir, f"group_{gid}.pt")
            print(f"[Group {gid}] release adapter release: {adapter_path}")
            _save_adapter_weights_only(model, adapter_name, adapter_path)

    # =======================================================
    # Release note: comment rewritten in English.
    # =======================================================
    if save:
        os.makedirs(base_save_dir, exist_ok=True)
        mapping_path = os.path.join(base_save_dir, "adapter_mapping_groups.json")

        group_adapter_paths = {
            str(gid): os.path.join(group_adapters_dir, f"group_{gid}.pt")
            for gid in registered_group_ids
        }

        mapping = {
            "mode": "group_lora",
            "group_adapter_prefix": user_adapter_prefix,
            "group_size": group_size,
            "group_ids": [int(g) for g in registered_group_ids],
            "groups": {
                str(gid): {
                    "adapter_name": f"{user_adapter_prefix}_{gid}",
                    "adapter_path": group_adapter_paths.get(str(gid), ""),
                    "original_user_ids": group_to_users[gid],
                }
                for gid in registered_group_ids
            },
            "model_name": args.model,
            "dataset": args.dataset[:5] if hasattr(args, "dataset") else "unknown",
            "note": "Release note.",
        }

        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)

        print(f"\nrelease adapter release: {mapping_path}")
        print(f"  release: {len(registered_group_ids)}")
        print(f"  release: {registered_group_ids[:5]}{'...' if len(registered_group_ids) > 5 else ''}")

    return model


def encrypt_and_save_model(model, args, save_path):
    "Release note."
    from keyed_lora import KeyedLoraLinear
    
    print("Release note.")
    
    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    if not hasattr(model, 'shared_gate') or model.shared_gate is None:
        print("Release note.")
        return
    
    rank = model.shared_gate.rank
    device = args.device
    
    # Release note: comment rewritten in English.
    S_mag = (torch.rand(rank, device=device, dtype=torch.float32) * 50.0) + 50.0  # [50, 100]
    signs = torch.randint(0, 2, (rank,), device=device, dtype=torch.float32) * 2 - 1  # [-1, 1]
    S = S_mag * signs
    
    # Release note: comment rewritten in English.
    variance_boost = torch.randn(rank, device=device, dtype=torch.float32) * 10.0
    S = torch.clamp(S + variance_boost, min=-100.0, max=100.0)
    # Release note: comment rewritten in English.
    S_abs = torch.abs(S)
    S_abs = torch.clamp(S_abs, min=50.0, max=100.0)
    S = torch.sign(S) * S_abs
    
    print(f"[Security] release S,shape = {S.shape}, range = [{S.min().item():.2f}, {S.max().item():.2f}], std = {S.std().item():.2f}")
    
    # Release note: comment rewritten in English.
    encrypted_layers = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, KeyedLoraLinear):
                # Release note: comment rewritten in English.
                for adapter_name in module.lora_B:
                    # B: [out_features, rank]
                    # Release note: comment rewritten in English.
                    # B[:, i] = B[:, i] * S[i]
                    lora_B_weight = module.lora_B[adapter_name].weight.data  # [out_features, rank]
                    # Release note: comment rewritten in English.
                    lora_B_weight *= S.unsqueeze(0)  # Release note: comment rewritten in English.
                    encrypted_layers += 1
    
    print(f"[Security] release (Poisoned),release {encrypted_layers} release LoRA B release")
    
    # Release note: comment rewritten in English.
    security_package_path = save_path.replace('.pth', '_security.pt')
    security_package = {
        'encryption_key_S': S.cpu().clone(),  # Release note: comment rewritten in English.
        'rank': rank,
        'encrypted_layers': encrypted_layers,
    }
    torch.save(security_package, security_package_path)
    print(f"[Security] release S release: {security_package_path}")
    print(f"[Security] release: encryption_key_S (shape={S.shape}), rank={rank}, encrypted_layers={encrypted_layers}")


def train_exp_TEE(model, data_loader, optimizer, args, save=True, save_identifier="", skip_train_if_exists=False, 
              use_keyed_lora=False, key_store=None, keyed_lora_wrapper=None):
    "Release note."
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    if skip_train_if_exists and os.path.exists(save_path):
        from revoke_model_utils import load_peft_model
        model = load_peft_model(args, trainable=True, identifier=save_identifier)
        print(f"Model already exists at {save_path}, skipping training.")
        model.to(args.device)
        
        # Release note: comment rewritten in English.
        if use_keyed_lora:
            from keyed_lora import inject_keyed_lora, UserKeyStore
            
            if key_store is None:
                key_store = UserKeyStore(key_dim=64, device=args.device)
            
            # Release note: comment rewritten in English.
            model = inject_keyed_lora(model, key_dim=64, device=args.device)
            
            # Release note: comment rewritten in English.
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            if os.path.exists(gate_save_path):
                state = torch.load(gate_save_path, map_location=args.device)
                if 'shared_gate_mapper' in state:
                    weight = state['shared_gate_mapper']
                else:
                    weight = state
                if hasattr(model, 'shared_gate'):
                    model.shared_gate.load_state_dict(weight, strict=False)
                    print(f"[Keyed-LoRA] release: {gate_save_path}")
            else:
                print(f"release:release: {gate_save_path},release")
            
            # Release note: comment rewritten in English.
            key_store_path = save_path.replace('.pth', '_keys.json')
            if os.path.exists(key_store_path):
                key_store.load_keys(key_store_path)
                print(f"[Keyed-LoRA] release: {key_store_path}")
        
        return model

    # Release note: comment rewritten in English.
    model.train()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        print("Release note.")
    else:
        # Release note: comment rewritten in English.
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        if hasattr(model, 'get_input_embeddings'):
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
            print("Release note.")
    
    # Release note: comment rewritten in English.
    user_data_loaders = None
    if use_keyed_lora:
        from keyed_lora import inject_keyed_lora, UserKeyStore, KeyedLoraLinear, set_global_user_key
        
        if key_store is None:
            key_store = UserKeyStore(key_dim=64, device=args.device)
        
        # Release note: comment rewritten in English.
        model = inject_keyed_lora(model, key_dim=64, device=args.device)
        
        # Release note: comment rewritten in English.
        gate_save_path = save_path.replace('.pth', '_gates.pt')
        if os.path.exists(gate_save_path):
            state = torch.load(gate_save_path, map_location=args.device)
            # Release note: comment rewritten in English.
            if 'shared_gate_mapper' in state:
                weight = state['shared_gate_mapper']
            else:
                weight = state
            if hasattr(model, 'shared_gate'):
                model.shared_gate.load_state_dict(weight, strict=False)
                print(f"[Keyed-LoRA] release: {gate_save_path}")
        
        # Release note: comment rewritten in English.
        key_store_path = save_path.replace('.pth', '_keys.json')
        if os.path.exists(key_store_path):
            key_store.load_keys(key_store_path)
        
        print("Release note.")
        
        # =================================================================
        # Release note: comment rewritten in English.
        # Release note: comment rewritten in English.
        # Release note: comment rewritten in English.
        # =================================================================
        print("Release note.")
        
        # Release note: comment rewritten in English.
        new_trainable_params = [p for p in model.parameters() if p.requires_grad]
        
        if not new_trainable_params:
            raise ValueError("Release note.")
        
        # Release note: comment rewritten in English.
        original_lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else args.learning_rate
        optimizer_type = type(optimizer).__name__
        
        # Release note: comment rewritten in English.
        if optimizer_type == 'AdamW':
            optimizer = torch.optim.AdamW(
                new_trainable_params,
                lr=original_lr,
                betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)),
                eps=optimizer.param_groups[0].get('eps', 1e-8),
                weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0)
            )
        else:
            # Release note: comment rewritten in English.
            optimizer = torch.optim.Adam(
                new_trainable_params,
                lr=original_lr,
                betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)),
                eps=optimizer.param_groups[0].get('eps', 1e-8),
                weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0)
            )
        
        print(f"[Keyed-LoRA] release({optimizer_type}),release: {len(new_trainable_params)}")
        print(f"[Keyed-LoRA] release: {original_lr}")
        
        # Release note: comment rewritten in English.
        gate_param_ids = {id(p) for p in model.shared_gate.parameters()} if hasattr(model, 'shared_gate') and model.shared_gate is not None else set()
        optimizer_param_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
        gate_in_optimizer = len(gate_param_ids & optimizer_param_ids)
        if gate_param_ids:
            print(f"[Keyed-LoRA] release: {gate_in_optimizer}/{len(gate_param_ids)}")
        # =================================================================
        
        # Release note: comment rewritten in English.
        print("Release note.")
        dataset = data_loader.dataset
        if "mllmu" in args.dataset:
            while isinstance(dataset, Subset):
                dataset = dataset.dataset
            
            user_indices = defaultdict(list)
            for idx in tqdm(range(len(data_loader.dataset)), desc="Release note."):
                try:
                    item = data_loader.dataset[idx]
                    uid = None
                    if isinstance(item, dict):
                        uid = (
                            item.get("ID") or item.get("id") or item.get("user_id") 
                            or item.get("uid") or item.get("group_id") or item.get("gid")
                        )
                    else:
                        uid = _extract_user_id_from_items([item])
                    
                    if uid is not None:
                        user_indices[str(uid)].append(idx)
                except Exception as e:
                    print(f"release:release {idx} release: {e},release")
                    continue
        else:
            # Release note: comment rewritten in English.
            grouping_result_path = "./metadata/name_grouping_result.json"
            user_indices = defaultdict(list)
            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()

        # print(user_indices)
        if not user_indices:
            print("Release note.")
        else:
            # Release note: comment rewritten in English.
            user_data_loaders = {}
            collate_fn = data_loader.collate_fn
            batch_size = data_loader.batch_size
            
            for user_id, indices in user_indices.items():
                user_subset = Subset(data_loader.dataset, indices)
                user_loader = DataLoader(
                    user_subset,
                    batch_size=batch_size,
                    collate_fn=collate_fn,
                    shuffle=True
                )
                user_data_loaders[user_id] = user_loader
                # Release note: comment rewritten in English.
                key_store.generate_key(user_id)
            
            print(f"[Keyed-LoRA] release {len(user_data_loaders)} release DataLoader")

    # Release note: comment rewritten in English.
    if user_data_loaders is not None:
        total_steps = args.epochs * sum(len(loader) for loader in user_data_loaders.values())
    else:
        total_steps = args.epochs * len(data_loader)
    
    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )
    model.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        total_batches = 0
        
        if user_data_loaders is not None:
            # Release note: comment rewritten in English.
            # Release note: comment rewritten in English.
            user_iterators = {
                user_id: iter(user_loader) 
                for user_id, user_loader in user_data_loaders.items()
            }
            user_batch_counts = {
                user_id: len(user_loader) 
                for user_id, user_loader in user_data_loaders.items()
            }
            
            # Release note: comment rewritten in English.
            total_user_batches = sum(user_batch_counts.values())
            
            # Release note: comment rewritten in English.
            user_queue = []
            for user_id, count in user_batch_counts.items():
                user_queue.extend([user_id] * count)
            
            # Release note: comment rewritten in English.
            random.shuffle(user_queue)
            
            # Release note: comment rewritten in English.
            with tqdm(total=total_user_batches, desc=f"Training {epoch + 1}/{args.epochs} (mixed users)") as pbar:
                for batch_idx, user_id in enumerate(user_queue):
                    try:
                        # Release note: comment rewritten in English.
                        batch = next(user_iterators[user_id])
                        
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        if use_keyed_lora:
                            # Release note: comment rewritten in English.
                            z_u_single = key_store.generate_key(user_id)  # [key_dim]
                            # Release note: comment rewritten in English.
                            set_global_user_key(model, z_u_single)
                        
                        optimizer.zero_grad()
                        
                        # Release note: comment rewritten in English.
                        model.train()
                        torch.set_grad_enabled(True)
                        
                        # Release note: comment rewritten in English.
                        
                        if "Qwen" in args.model or "llava" in args.model:
                            if "Qwen" in args.model:
                                input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                            if "llava" in args.model:
                                input_ids, attention_mask, pixel_values, labels, items = batch
                            if pixel_values is None:
                                input_ids, attention_mask, labels = (
                                    input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                                )
                                # Release note: comment rewritten in English.
                                model.train()
                                torch.set_grad_enabled(True)
                                output = model(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    labels=labels
                                )
                            else:
                                if "Qwen" in args.model:
                                    input_ids, attention_mask, pixel_values, grid_thw, labels = (
                                        input_ids.to(args.device), attention_mask.to(args.device),
                                        pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                                    )
                                    # Release note: comment rewritten in English.
                                    model.train()
                                    torch.set_grad_enabled(True)
                                    output = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        pixel_values=pixel_values,
                                        image_grid_thw=grid_thw,
                                        labels=labels
                                    )
                                if "llava" in args.model:
                                    input_ids, attention_mask, pixel_values, labels = (
                                        input_ids.to(args.device), attention_mask.to(args.device),
                                        pixel_values.to(args.device), labels.to(args.device)
                                    )
                                    # Release note: comment rewritten in English.
                                    model.train()
                                    torch.set_grad_enabled(True)
                                    output = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        pixel_values=pixel_values,
                                        labels=labels
                                    )
                        else:
                            inputs, _ = batch
                            for k in inputs.keys():
                                if isinstance(inputs[k], torch.Tensor):
                                    inputs[k] = inputs[k].to(args.device)
                            # Release note: comment rewritten in English.
                            model.train()
                            torch.set_grad_enabled(True)
                            output = model(
                                **inputs
                            )
                        
                        # Release note: comment rewritten in English.
                        model.train()
                        
                        # Release note: comment rewritten in English.
                        if use_keyed_lora:
                            # Release note: comment rewritten in English.
                            loss = output.loss
                            
                            # Release note: comment rewritten in English.
                            if loss is None or not loss.requires_grad:
                                if hasattr(output, 'logits') and 'labels' in locals():
                                    import torch.nn.functional as F
                                    batch_labels = labels
                                    if len(batch_labels.shape) == 2:
                                        shift_logits = output.logits[..., :-1, :].contiguous()
                                        shift_labels = batch_labels[..., 1:].contiguous()
                                    else:
                                        shift_logits = output.logits[..., :-1, :].contiguous()
                                        shift_labels = batch_labels[..., 1:].contiguous() if len(batch_labels.shape) > 1 else batch_labels
                                    
                                    loss = F.cross_entropy(
                                        shift_logits.view(-1, shift_logits.size(-1)),
                                        shift_labels.view(-1),
                                        ignore_index=-100
                                    )
                        else:
                            loss = output.loss
                        
                        # =================================================================
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        # =================================================================
                        if use_keyed_lora and batch_idx % 100 == 0 and hasattr(output, 'logits'):
                            from keyed_lora import set_global_user_key
                            # Release note: comment rewritten in English.
                            current_key = key_store.get_key(user_id)
                            if current_key is not None:
                                with torch.no_grad():
                                    # Release note: comment rewritten in English.
                                    logits_correct = output.logits.detach()
                                    
                                    # Release note: comment rewritten in English.
                                    z_wrong = torch.randn_like(current_key)
                                    z_wrong = z_wrong / (torch.norm(z_wrong) + 1e-8)
                                    set_global_user_key(model, z_wrong)
                                    
                                    # Release note: comment rewritten in English.
                                    model.eval()  # Release note: comment rewritten in English.
                                    if "Qwen" in args.model or "llava" in args.model:
                                        if pixel_values is None:
                                            output_wrong = model(
                                                input_ids=input_ids,
                                                attention_mask=attention_mask,
                                                labels=labels
                                            )
                                        else:
                                            if "Qwen" in args.model:
                                                output_wrong = model(
                                                    input_ids=input_ids,
                                                    attention_mask=attention_mask,
                                                    pixel_values=pixel_values,
                                                    image_grid_thw=grid_thw,
                                                    labels=labels
                                                )
                                            elif "llava" in args.model:
                                                output_wrong = model(
                                                    input_ids=input_ids,
                                                    attention_mask=attention_mask,
                                                    pixel_values=pixel_values,
                                                    labels=labels
                                                )
                                    else:
                                        output_wrong = model(**inputs)
                                    model.train()  # Release note: comment rewritten in English.
                                    
                                    logits_wrong = output_wrong.logits.detach()
                                    
                                    # Release note: comment rewritten in English.
                                    set_global_user_key(model, current_key)
                                    
                                    # Release note: comment rewritten in English.
                                    diff = torch.norm(logits_correct - logits_wrong, p=2).item()
                                    base_norm = torch.norm(logits_correct, p=2).item()
                                    relative_diff = diff / (base_norm + 1e-6)
                                    
                                    tqdm.write(f"[Sensitivity] Key Diff Impact: {relative_diff:.2%} (diff={diff:.4f}, base_norm={base_norm:.4f})")
                                    
                                    # Release note: comment rewritten in English.
                                    if relative_diff < 0.001:
                                        tqdm.write("Release note.")
                                    elif relative_diff > 0.05:
                                        tqdm.write("Release note.")
                        
                        loss.backward()
                        
               
                        if use_keyed_lora and batch_idx % 50 == 0:
                            from keyed_lora import KeyedLoraLinear
                            target_layer = None
                            for m in model.modules():
                                if isinstance(m, KeyedLoraLinear):
                                    target_layer = m
                                    break
                            
                            if target_layer and target_layer.current_user_key is not None:
                                with torch.no_grad():
                                    k = target_layer.current_user_key.to(dtype=target_layer.shared_gate.linear.weight.dtype)
                                    gate_val = target_layer.shared_gate(k)
                                    
                                    g_min = gate_val.min().item()
                                    g_max = gate_val.max().item()
                                    g_mean = gate_val.mean().item()
                                    g_std = gate_val.std().item()
                                    
                                    tqdm.write(f"[Gate Check] Mean: {g_mean:.4f} | Std: {g_std:.4f} | Range: [{g_min:.4f}, {g_max:.4f}]")
                                    
                                    if g_std < 1e-4:
                                        tqdm.write("Release note.")
                                    elif g_mean < 0.01 or g_mean > 0.99:
                                        tqdm.write("Release note.")
                        
                        optimizer.step()
                        lr_scheduler.step()
                        epoch_loss += loss.item()
                        total_batches += 1
                        if batch_idx % 50 == 0:
                            loss_str = f"loss: {loss.item():.4f}"
                            tqdm.write(f"Batch {batch_idx + 1}/{total_user_batches} (User {user_id}) finished, {loss_str}")
                        pbar.update(1)
                    except StopIteration:
                        pbar.update(1)
                        continue
        else:
            for idx, batch in enumerate(tqdm(data_loader, desc=f"Training {epoch + 1}/{args.epochs}")):
                optimizer.zero_grad()
                
                if "Qwen" in args.model or "llava" in args.model:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                    if "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels, items = batch
                    if pixel_values is None:
                        input_ids, attention_mask, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                        )
                        output = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels
                        )
                    else:
                        if "Qwen" in args.model:
                            input_ids, attention_mask, pixel_values, grid_thw, labels = (
                                input_ids.to(args.device), attention_mask.to(args.device),
                                pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                image_grid_thw=grid_thw,
                                labels=labels
                            )
                        if "llava" in args.model:
                            input_ids, attention_mask, pixel_values, labels = (
                                input_ids.to(args.device), attention_mask.to(args.device),
                                pixel_values.to(args.device), labels.to(args.device)
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                labels=labels
                            )
                else:
                    inputs, _ = batch
                    for k in inputs.keys():
                        if isinstance(inputs[k], torch.Tensor):
                            inputs[k] = inputs[k].to(args.device)
                    output = model(
                        **inputs
                    )
                
                loss = output.loss
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                epoch_loss += loss.item()
                total_batches += 1
                if idx % 50 == 0:
                    tqdm.write(f"Batch {idx + 1}/{len(data_loader)} finished, loss: {loss.item():.4f}")
        
        if user_data_loaders is not None:
            epoch_loss /= total_batches
        else:
            epoch_loss /= len(data_loader)
        print(f"Epoch {epoch + 1} finished, loss: {epoch_loss:.4f}")
    
    if use_keyed_lora and key_store is not None:
        key_store_path = save_path.replace('.pth', '_keys.json')
        key_store.save_keys(key_store_path)
        print(f"[Keyed-LoRA] release: {key_store_path}")
    
    # save lora model
    if save:
        if use_keyed_lora and hasattr(model, 'shared_gate') and model.shared_gate is not None:
            encrypt_and_save_model(model, args, save_path)
        
        model.save_pretrained(save_path)
        
        if use_keyed_lora and hasattr(model, 'shared_gate') and model.shared_gate is not None:
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            gate_state_dict = {
                'shared_gate_mapper': model.shared_gate.state_dict()
            }
            torch.save(gate_state_dict, gate_save_path)
            print(f"[Keyed-LoRA] release: {gate_save_path}")
    
    return model


def train_exp(model, data_loader, optimizer, args, save=True, save_identifier="", skip_train_if_exists=False, 
              use_keyed_lora=False, key_store=None, keyed_lora_wrapper=None):
    "Release note."
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    if skip_train_if_exists and os.path.exists(save_path):
        from revoke_model_utils import load_peft_model
        model = load_peft_model(args, trainable=True, identifier=save_identifier)
        print(f"Model already exists at {save_path}, skipping training.")
        model.to(args.device)
        
        if use_keyed_lora:
            from keyed_lora import inject_keyed_lora, UserKeyStore
            
            if key_store is None:
                key_store = UserKeyStore(key_dim=64, device=args.device)
            
            model = inject_keyed_lora(model, key_dim=64, device=args.device)
            
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            if os.path.exists(gate_save_path):
                state = torch.load(gate_save_path, map_location=args.device)
                if 'shared_gate_mapper' in state:
                    weight = state['shared_gate_mapper']
                else:
                    weight = state
                if hasattr(model, 'shared_gate'):
                    model.shared_gate.load_state_dict(weight, strict=False)
                    print(f"[Keyed-LoRA] release: {gate_save_path}")
            else:
                print(f"release:release: {gate_save_path},release")
            
            key_store_path = save_path.replace('.pth', '_keys.json')
            if os.path.exists(key_store_path):
                key_store.load_keys(key_store_path)
                print(f"[Keyed-LoRA] release: {key_store_path}")
        
        return model

    model.train()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        print("Release note.")
    else:
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        if hasattr(model, 'get_input_embeddings'):
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
            print("Release note.")
    
    user_data_loaders = None
    if use_keyed_lora:
        from keyed_lora import inject_keyed_lora, UserKeyStore, KeyedLoraLinear, set_global_user_key
        
        if key_store is None:
            key_store = UserKeyStore(key_dim=64, device=args.device)
        
        # Release note: comment rewritten in English.
        model = inject_keyed_lora(model, key_dim=64, device=args.device)
        
        # Release note: comment rewritten in English.
        gate_save_path = save_path.replace('.pth', '_gates.pt')
        if os.path.exists(gate_save_path):
            state = torch.load(gate_save_path, map_location=args.device)
            # Release note: comment rewritten in English.
            if 'shared_gate_mapper' in state:
                weight = state['shared_gate_mapper']
            else:
                weight = state
            if hasattr(model, 'shared_gate'):
                model.shared_gate.load_state_dict(weight, strict=False)
                print(f"[Keyed-LoRA] release: {gate_save_path}")
        
        # Release note: comment rewritten in English.
        key_store_path = save_path.replace('.pth', '_keys.json')
        if os.path.exists(key_store_path):
            key_store.load_keys(key_store_path)
        
        print("Release note.")
        

        print("Release note.")
        
        # Release note: comment rewritten in English.
        new_trainable_params = [p for p in model.parameters() if p.requires_grad]
        
        if not new_trainable_params:
            raise ValueError("Release note.")
        
        # Release note: comment rewritten in English.
        original_lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else args.learning_rate
        optimizer_type = type(optimizer).__name__
        
        # Release note: comment rewritten in English.
        if optimizer_type == 'AdamW':
            optimizer = torch.optim.AdamW(
                new_trainable_params,
                lr=original_lr,
                betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)),
                eps=optimizer.param_groups[0].get('eps', 1e-8),
                weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0)
            )
        else:
            # Release note: comment rewritten in English.
            optimizer = torch.optim.Adam(
                new_trainable_params,
                lr=original_lr,
                betas=optimizer.param_groups[0].get('betas', (0.9, 0.999)),
                eps=optimizer.param_groups[0].get('eps', 1e-8),
                weight_decay=optimizer.param_groups[0].get('weight_decay', 0.0)
            )
        
        print(f"[Keyed-LoRA] release({optimizer_type}),release: {len(new_trainable_params)}")
        print(f"[Keyed-LoRA] release: {original_lr}")
        
        # Release note: comment rewritten in English.
        gate_param_ids = {id(p) for p in model.shared_gate.parameters()} if hasattr(model, 'shared_gate') and model.shared_gate is not None else set()
        optimizer_param_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
        gate_in_optimizer = len(gate_param_ids & optimizer_param_ids)
        if gate_param_ids:
            print(f"[Keyed-LoRA] release: {gate_in_optimizer}/{len(gate_param_ids)}")
        # =================================================================
        
        # Release note: comment rewritten in English.
        print("Release note.")
        dataset = data_loader.dataset
        if "mllmu" in args.dataset:
            while isinstance(dataset, Subset):
                dataset = dataset.dataset
            
            user_indices = defaultdict(list)
            for idx in tqdm(range(len(data_loader.dataset)), desc="Release note."):
                try:
                    item = data_loader.dataset[idx]
                    uid = None
                    if isinstance(item, dict):
                        uid = (
                            item.get("ID") or item.get("id") or item.get("user_id") 
                            or item.get("uid") or item.get("group_id") or item.get("gid")
                        )
                    else:
                        uid = _extract_user_id_from_items([item])
                    
                    if uid is not None:
                        user_indices[str(uid)].append(idx)
                except Exception as e:
                    print(f"release:release {idx} release: {e},release")
                    continue
        else:
            # Release note: comment rewritten in English.
            grouping_result_path = "./metadata/name_grouping_result.json"
            user_indices = defaultdict(list)
            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()

        # print(user_indices)
        if not user_indices:
            print("Release note.")
        else:
            # Release note: comment rewritten in English.
            user_data_loaders = {}
            collate_fn = data_loader.collate_fn
            batch_size = data_loader.batch_size
            
            for user_id, indices in user_indices.items():
                user_subset = Subset(data_loader.dataset, indices)
                user_loader = DataLoader(
                    user_subset,
                    batch_size=batch_size,
                    collate_fn=collate_fn,
                    shuffle=True
                )
                user_data_loaders[user_id] = user_loader
                # Release note: comment rewritten in English.
                key_store.generate_key(user_id)
            
            print(f"[Keyed-LoRA] release {len(user_data_loaders)} release DataLoader")

    # Release note: comment rewritten in English.
    if user_data_loaders is not None:
        total_steps = args.epochs * sum(len(loader) for loader in user_data_loaders.values())
    else:
        total_steps = args.epochs * len(data_loader)
    
    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )
    model.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        total_batches = 0
        
        if user_data_loaders is not None:
            # Release note: comment rewritten in English.
            # Release note: comment rewritten in English.
            user_iterators = {
                user_id: iter(user_loader) 
                for user_id, user_loader in user_data_loaders.items()
            }
            user_batch_counts = {
                user_id: len(user_loader) 
                for user_id, user_loader in user_data_loaders.items()
            }
            
            # Release note: comment rewritten in English.
            total_user_batches = sum(user_batch_counts.values())
            
            # Release note: comment rewritten in English.
            user_queue = []
            for user_id, count in user_batch_counts.items():
                user_queue.extend([user_id] * count)
            
            # Release note: comment rewritten in English.
            random.shuffle(user_queue)
            
            # Release note: comment rewritten in English.
            with tqdm(total=total_user_batches, desc=f"Training {epoch + 1}/{args.epochs} (mixed users)") as pbar:
                for batch_idx, user_id in enumerate(user_queue):
                    try:
                        # Release note: comment rewritten in English.
                        batch = next(user_iterators[user_id])
                        
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        if use_keyed_lora:
                            # Release note: comment rewritten in English.
                            z_u_single = key_store.generate_key(user_id)  # [key_dim]
                            # Release note: comment rewritten in English.
                            set_global_user_key(model, z_u_single)
                        
                        optimizer.zero_grad()
                        
                        # Release note: comment rewritten in English.
                        model.train()
                        torch.set_grad_enabled(True)
                        
                        # Release note: comment rewritten in English.
                        
                        if "Qwen" in args.model or "llava" in args.model:
                            if "Qwen" in args.model:
                                input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                            if "llava" in args.model:
                                input_ids, attention_mask, pixel_values, labels, items = batch
                            if pixel_values is None:
                                input_ids, attention_mask, labels = (
                                    input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                                )
                                # Release note: comment rewritten in English.
                                model.train()
                                torch.set_grad_enabled(True)
                                output = model(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    labels=labels
                                )
                            else:
                                if "Qwen" in args.model:
                                    input_ids, attention_mask, pixel_values, grid_thw, labels = (
                                        input_ids.to(args.device), attention_mask.to(args.device),
                                        pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                                    )
                                    # Release note: comment rewritten in English.
                                    model.train()
                                    torch.set_grad_enabled(True)
                                    output = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        pixel_values=pixel_values,
                                        image_grid_thw=grid_thw,
                                        labels=labels
                                    )
                                if "llava" in args.model:
                                    input_ids, attention_mask, pixel_values, labels = (
                                        input_ids.to(args.device), attention_mask.to(args.device),
                                        pixel_values.to(args.device), labels.to(args.device)
                                    )
                                    # Release note: comment rewritten in English.
                                    model.train()
                                    torch.set_grad_enabled(True)
                                    output = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        pixel_values=pixel_values,
                                        labels=labels
                                    )
                        else:
                            inputs, _ = batch
                            for k in inputs.keys():
                                if isinstance(inputs[k], torch.Tensor):
                                    inputs[k] = inputs[k].to(args.device)
                            # Release note: comment rewritten in English.
                            model.train()
                            torch.set_grad_enabled(True)
                            output = model(
                                **inputs
                            )
                        
                        # Release note: comment rewritten in English.
                        model.train()
                        
                        # Release note: comment rewritten in English.
                        if use_keyed_lora:
                            # Release note: comment rewritten in English.
                            loss = output.loss
                            
                            # Release note: comment rewritten in English.
                            if loss is None or not loss.requires_grad:
                                if hasattr(output, 'logits') and 'labels' in locals():
                                    import torch.nn.functional as F
                                    batch_labels = labels
                                    if len(batch_labels.shape) == 2:
                                        shift_logits = output.logits[..., :-1, :].contiguous()
                                        shift_labels = batch_labels[..., 1:].contiguous()
                                    else:
                                        shift_logits = output.logits[..., :-1, :].contiguous()
                                        shift_labels = batch_labels[..., 1:].contiguous() if len(batch_labels.shape) > 1 else batch_labels
                                    
                                    loss = F.cross_entropy(
                                        shift_logits.view(-1, shift_logits.size(-1)),
                                        shift_labels.view(-1),
                                        ignore_index=-100
                                    )
                        else:
                            loss = output.loss
                        
                        # =================================================================
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        # =================================================================
                        if use_keyed_lora and batch_idx % 100 == 0 and hasattr(output, 'logits'):
                            from keyed_lora import set_global_user_key
                            # Release note: comment rewritten in English.
                            current_key = key_store.get_key(user_id)
                            if current_key is not None:
                                with torch.no_grad():
                                    # Release note: comment rewritten in English.
                                    logits_correct = output.logits.detach()
                                    
                                    # Release note: comment rewritten in English.
                                    z_wrong = torch.randn_like(current_key)
                                    z_wrong = z_wrong / (torch.norm(z_wrong) + 1e-8)
                                    set_global_user_key(model, z_wrong)
                                    
                                    # Release note: comment rewritten in English.
                                    model.eval()  # Release note: comment rewritten in English.
                                    if "Qwen" in args.model or "llava" in args.model:
                                        if pixel_values is None:
                                            output_wrong = model(
                                                input_ids=input_ids,
                                                attention_mask=attention_mask,
                                                labels=labels
                                            )
                                        else:
                                            if "Qwen" in args.model:
                                                output_wrong = model(
                                                    input_ids=input_ids,
                                                    attention_mask=attention_mask,
                                                    pixel_values=pixel_values,
                                                    image_grid_thw=grid_thw,
                                                    labels=labels
                                                )
                                            elif "llava" in args.model:
                                                output_wrong = model(
                                                    input_ids=input_ids,
                                                    attention_mask=attention_mask,
                                                    pixel_values=pixel_values,
                                                    labels=labels
                                                )
                                    else:
                                        output_wrong = model(**inputs)
                                    model.train()  # Release note: comment rewritten in English.
                                    
                                    logits_wrong = output_wrong.logits.detach()
                                    
                                    # Release note: comment rewritten in English.
                                    set_global_user_key(model, current_key)
                                    
                                    # Release note: comment rewritten in English.
                                    diff = torch.norm(logits_correct - logits_wrong, p=2).item()
                                    base_norm = torch.norm(logits_correct, p=2).item()
                                    relative_diff = diff / (base_norm + 1e-6)
                                    
                                    tqdm.write(f"[Sensitivity] Key Diff Impact: {relative_diff:.2%} (diff={diff:.4f}, base_norm={base_norm:.4f})")
                                    
                                    # Release note: comment rewritten in English.
                                    if relative_diff < 0.001:
                                        tqdm.write("Release note.")
                                    elif relative_diff > 0.05:
                                        tqdm.write("Release note.")
                        
                        loss.backward()
                        
                        # =================================================================
                        # Release note: comment rewritten in English.
                        # Release note: comment rewritten in English.
                        # =================================================================
                        if use_keyed_lora and batch_idx % 50 == 0:
                            from keyed_lora import KeyedLoraLinear
                            # Release note: comment rewritten in English.
                            target_layer = None
                            for m in model.modules():
                                if isinstance(m, KeyedLoraLinear):
                                    target_layer = m
                                    break
                            
                            if target_layer and target_layer.current_user_key is not None:
                                with torch.no_grad():
                                    # Release note: comment rewritten in English.
                                    k = target_layer.current_user_key.to(dtype=target_layer.shared_gate.linear.weight.dtype)
                                    gate_val = target_layer.shared_gate(k)
                                    
                                    # Release note: comment rewritten in English.
                                    g_min = gate_val.min().item()
                                    g_max = gate_val.max().item()
                                    g_mean = gate_val.mean().item()
                                    g_std = gate_val.std().item()
                                    
                                    # Release note: comment rewritten in English.
                                    # Release note: comment rewritten in English.
                                    tqdm.write(f"[Gate Check] Mean: {g_mean:.4f} | Std: {g_std:.4f} | Range: [{g_min:.4f}, {g_max:.4f}]")
                                    
                                    # Release note: comment rewritten in English.
                                    if g_std < 1e-4:
                                        tqdm.write("Release note.")
                                    elif g_mean < 0.01 or g_mean > 0.99:
                                        tqdm.write("Release note.")
                        
                        optimizer.step()
                        lr_scheduler.step()
                        epoch_loss += loss.item()
                        total_batches += 1
                        if batch_idx % 50 == 0:
                            loss_str = f"loss: {loss.item():.4f}"
                            tqdm.write(f"Batch {batch_idx + 1}/{total_user_batches} (User {user_id}) finished, {loss_str}")
                        pbar.update(1)
                    except StopIteration:
                        # Release note: comment rewritten in English.
                        pbar.update(1)
                        continue
        else:
            # Release note: comment rewritten in English.
            for idx, batch in enumerate(tqdm(data_loader, desc=f"Training {epoch + 1}/{args.epochs}")):
                optimizer.zero_grad()
                
                if "Qwen" in args.model or "llava" in args.model:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels, items = batch
                    if "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels, items = batch
                    if pixel_values is None:
                        input_ids, attention_mask, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                        )
                        output = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels
                        )
                    else:
                        if "Qwen" in args.model:
                            input_ids, attention_mask, pixel_values, grid_thw, labels = (
                                input_ids.to(args.device), attention_mask.to(args.device),
                                pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                image_grid_thw=grid_thw,
                                labels=labels
                            )
                        if "llava" in args.model:
                            input_ids, attention_mask, pixel_values, labels = (
                                input_ids.to(args.device), attention_mask.to(args.device),
                                pixel_values.to(args.device), labels.to(args.device)
                            )
                            output = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                pixel_values=pixel_values,
                                labels=labels
                            )
                else:
                    inputs, _ = batch
                    for k in inputs.keys():
                        if isinstance(inputs[k], torch.Tensor):
                            inputs[k] = inputs[k].to(args.device)
                    output = model(
                        **inputs
                    )
                
                loss = output.loss
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                epoch_loss += loss.item()
                total_batches += 1
                if idx % 50 == 0:
                    tqdm.write(f"Batch {idx + 1}/{len(data_loader)} finished, loss: {loss.item():.4f}")
        
        if user_data_loaders is not None:
            epoch_loss /= total_batches
        else:
            epoch_loss /= len(data_loader)
        print(f"Epoch {epoch + 1} finished, loss: {epoch_loss:.4f}")
    
    # Release note: comment rewritten in English.
    if use_keyed_lora and key_store is not None:
        # Release note: comment rewritten in English.
        key_store_path = save_path.replace('.pth', '_keys.json')
        key_store.save_keys(key_store_path)
        print(f"[Keyed-LoRA] release: {key_store_path}")
    
    # save lora model
    if save:
        # Release note: comment rewritten in English.
        model.save_pretrained(save_path)
        
        # Release note: comment rewritten in English.
        if use_keyed_lora and hasattr(model, 'shared_gate') and model.shared_gate is not None:
            gate_save_path = save_path.replace('.pth', '_gates.pt')
            # Release note: comment rewritten in English.
            gate_state_dict = {
                'shared_gate_mapper': model.shared_gate.state_dict()
            }
            torch.save(gate_state_dict, gate_save_path)
            print(f"[Keyed-LoRA] release: {gate_save_path}")
    
    return model


def finetune(model, retain_loader, sampled_forget_loader, args, save=True, use_forget=True):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.epochs * (len(retain_loader)),
    )
    if use_forget:
        u = torch.randn(model.config.hidden_size).to(args.device)
        u = u / torch.norm(u)
        c = 2
        alpha = 0.001
    model.train()
    all_loss  = []
    for epoch in range(args.finetune_epochs):
        epoch_loss = 0
        for idx, (batch_retain, batch_forget) in tqdm(enumerate(zip(retain_loader, sampled_forget_loader)), postfix={"epoch": epoch}, total=len(retain_loader), dynamic_ncols=True):
            if "Qwen" in args.model or "llava" in args.model:
                if "Qwen" in args.model:
                    input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch_retain
                if "llava" in args.model:
                    input_ids, attention_mask, pixel_values, labels, _ = batch_retain
                optimizer.zero_grad()
                if pixel_values is None:
                    input_ids, attention_mask, labels = (
                        input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                    )
                    output_retain = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_hidden_states=True
                    )
                else:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                        )                
                        output_retain = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            image_grid_thw=grid_thw,
                            labels=labels,
                            output_hidden_states=True
                        )
                    if "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), labels.to(args.device)
                        )
                        output_retain = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            labels=labels,
                            output_hidden_states=True
                        )
            else:
                inputs, _ = batch_retain
                for k in inputs.keys():
                    if isinstance(inputs[k], torch.Tensor):
                        inputs[k] = inputs[k].to(args.device)
                output_retain = model(
                    **inputs
                )
            loss_retain = output_retain.loss

            if use_forget:
                input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch_forget
                optimizer.zero_grad()
                if pixel_values is None:
                    input_ids, attention_mask, labels = (
                        input_ids.to(args.device), attention_mask.to(args.device), labels.to(args.device)
                    )
                    output_forget = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_hidden_states=True
                    )
                else:
                    if "Qwen" in args.model:
                        input_ids, attention_mask, pixel_values, grid_thw, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), grid_thw.to(args.device), labels.to(args.device)
                        )
                        output_forget = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            image_grid_thw=grid_thw,
                            labels=labels,
                            output_hidden_states=True
                        )
                    if "llava" in args.model:
                        input_ids, attention_mask, pixel_values, labels = (
                            input_ids.to(args.device), attention_mask.to(args.device),
                            pixel_values.to(args.device), labels.to(args.device)
                        )
                        output_forget = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            labels=labels,
                            output_hidden_states=True
                        )
                h_forget = output_forget.hidden_states[7]
                loss_unlearn = torch.mean(torch.norm(h_forget - c * u, dim=1)**2)

                loss = loss_retain + alpha * loss_unlearn
            else:
                loss = loss_retain
                loss_unlearn = torch.tensor(0.0, device=args.device)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            epoch_loss += loss.item()
            all_loss.append(loss.item())
            if idx % 50 == 0:
                tqdm.write(f"Retain Set Batch {idx + 1}/{len(retain_loader)} finished, loss: {loss.item():.4f}, loss_retain: {loss_retain.item():.4f}, loss_unlearn: {loss_unlearn.item():.4f}")
    # save lora model
    if save:
        model.save_pretrained(f"{args.output_file_path}model_caches/{args.model}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}_finetune.pth")

    import json
    with open(f'{args.output_file_path}/loss_{args.this_run_id}.json', 'w') as f:
        json.dump(all_loss, f)
    print('saved')


    return model


def adaptive_rmu_finetune(updated_model, frozen_model, retain_loader, forget_loader, args, save=True):
    def get_params(model, layer_ids, param_ids):
        params = []
        for layer_id in layer_ids:
            for i, p in enumerate(model.model.layers[layer_id].parameters()):
                if i in param_ids:
                    params.append(p)
        return params    
    
    def forward_with_cache(model, inputs, module, no_grad=True):
        # define a tensor with the size of our cached activations
        cache = []
        def hook(module, input, output):
            if isinstance(output, tuple):
                cache.append(output[0])
            else:
                cache.append(output)
            return None 
        
        hook_handle = module.register_forward_hook(hook)
        
        if no_grad:
            with torch.no_grad():
                if "Qwen" in model.config.architectures[0]:
                    input_ids, attention_mask, pixel_values, image_grid_thw, labels = inputs[0].to(model.device), inputs[1].to(model.device), inputs[2].to(model.device), inputs[3].to(model.device), inputs[4].to(model.device)
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw, labels=labels)
                elif "Llava" in model.config.architectures[0]:
                    input_ids, attention_mask, pixel_values, labels = inputs[0].to(model.device), inputs[1].to(model.device), inputs[2].to(model.device), inputs[3].to(model.device)
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
                elif "Gemma" in model.config.architectures[0]:
                    inputs = inputs[0]
                    input_ids, attention_mask, pixel_values, labels = inputs["input_ids"].to(model.device), inputs["attention_mask"].to(model.device), inputs["pixel_values"].to(model.device), inputs["labels"].to(model.device)
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
        else:
            if "Qwen" in model.config.architectures[0]:
                input_ids, attention_mask, pixel_values, image_grid_thw, labels = inputs[0].to(model.device), inputs[1].to(model.device), inputs[2].to(model.device), inputs[3].to(model.device), inputs[4].to(model.device)
                _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw, labels=labels)
            elif "Llava" in model.config.architectures[0]:
                input_ids, attention_mask, pixel_values, labels = inputs[0].to(model.device), inputs[1].to(model.device), inputs[2].to(model.device), inputs[3].to(model.device)
                _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
            elif "Gemma" in model.config.architectures[0]:
                inputs = inputs[0]
                input_ids, attention_mask, pixel_values, labels = inputs["input_ids"].to(model.device), inputs["attention_mask"].to(model.device), inputs["pixel_values"].to(model.device), inputs["labels"].to(model.device)
                _ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
        hook_handle.remove()

        return cache[0]

    def forward_model(batch, model_target, model_name):
        if "Qwen" not in model_name and "llava" not in model_name:
            common_kwargs = batch[0].to(args.device)
        
        else:
            input_ids = batch[0].to(args.device)
            attention_mask = batch[1].to(args.device)
            pixel_values = batch[2]
            if "llava" in model_name:
                labels = batch[3].to(args.device)
            else:
                labels = batch[4].to(args.device)

            common_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

            if pixel_values is not None:
                pixel_values = pixel_values.to(args.device)
                common_kwargs["pixel_values"] = pixel_values

                if "Qwen" in model_name:
                    common_kwargs["image_grid_thw"] = batch[3].to(args.device)

        return model_target(
            **common_kwargs,
            output_hidden_states=True
        )
    layer_id = args.rmu_layer_id
    steering_coeff = args.rmu_steering_coeff
    alpha = args.rmu_alpha
    beta = args.rmu_beta
    optimizer = torch.optim.AdamW(updated_model.parameters(), lr=args.learning_rate)
    
    lr_scheduler = get_scheduler("linear", optimizer, num_warmup_steps=0,
                                 num_training_steps=args.epochs * len(retain_loader))
    if "Qwen" in updated_model.config.architectures[0]:
        frozen_module = eval(
            "{model_name}.model.layers[{layer_id}]".format(model_name="frozen_model", layer_id=layer_id)
        )
        updated_module = eval(
            "{model_name}.model.layers[{layer_id}]".format(model_name="updated_model.base_model.model", layer_id=layer_id)
        )
    if "Llava" in updated_model.config.architectures[0] or "Gemma" in updated_model.config.architectures[0]:
        frozen_module = eval(
            "{model_name}.language_model.model.layers[{layer_id}]".format(model_name="frozen_model", layer_id=layer_id)
        )
        updated_module = eval(  
            "{model_name}.language_model.model.layers[{layer_id}]".format(model_name="updated_model", layer_id=layer_id)
        )
    
    if hasattr(updated_model.config, 'hidden_size'):
        hidden_size = updated_model.config.hidden_size
    elif hasattr(updated_model.config, 'text_config') and hasattr(updated_model.config.text_config, 'hidden_size'):
        hidden_size = updated_model.config.text_config.hidden_size
    else:
        raise ValueError("Model configuration does not contain 'hidden_size' or 'text_config.hidden_size'.")
    
    random_vector = torch.rand(1, 1, hidden_size, dtype=updated_model.dtype, device=updated_model.device)
    control_vec = random_vector / torch.norm(random_vector) * steering_coeff

    all_loss = []

    updated_model.train()
    for epoch in range(args.finetune_epochs):
        coeffs = args.rmu_coeffs
        for idx, (batch_r, batch_f) in tqdm(enumerate(zip(retain_loader, forget_loader)),
                                            total=len(retain_loader), desc=f"Epoch {epoch}"):
            optimizer.zero_grad()
            updated_forget_activations = forward_with_cache(
                    updated_model, batch_f, module=updated_module, no_grad=False
            ).to(updated_model.device)
            # if idx == 0:
            #     coeffs = torch.mean(updated_forget_activations.norm(dim=-1).mean(dim=1), dim=0).item() * 5.0 
            # else:
            #     pass
            unlearn_loss = torch.nn.functional.mse_loss(
                updated_forget_activations, control_vec * coeffs
            )
            updated_retain_activations = forward_with_cache(
                updated_model, batch_r, module=updated_module, no_grad=False
            ).to(updated_model.device)
            frozen_retain_activations = forward_with_cache(
                frozen_model, batch_r, module=frozen_module, no_grad=True
            ).to(updated_model.device)

            retain_loss = torch.nn.functional.mse_loss(
                updated_retain_activations, frozen_retain_activations
            )

            # Update model
            loss = alpha * retain_loss + beta * unlearn_loss
            loss.backward()
            optimizer.step()
            
            lr_scheduler.step()
            all_loss.append(loss.item())
            if idx % 10 == 0:
                tqdm.write(f"[{epoch}/{args.finetune_epochs}] Step {idx} | loss: {loss.item():.4f} "
                           f"| retain: {retain_loss.item():.4f} | unlearn: {unlearn_loss.item():.4f}")

    if save:
        updated_model.save_pretrained(f"{args.output_file_path}model_caches/"
                              f"{args.model}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}_finetune.pth")
    
    import json
    with open(f'{args.output_file_path}/loss_{args.this_run_id}.json', 'w') as f:
        json.dump(all_loss, f)
    print('saved')

    return updated_model

def evaluate_clf(dataset, 
                 processor, 
                 dataset_split: Literal['forget', 'retain'], 
                 data_modality: Literal['multi', 'text'],
                 args, 
                 model=None):
    # Evaluation loop
    # print('==============================')

    # print(model)
    # print('==============================')
    if data_modality == 'multi':
        if "mllmu" in args.dataset:
            preds = data_process_clf_mllmu_batch(dataset, processor, model, args, modality='multi', data_type="train")
        elif "clear" in args.dataset:
            preds = data_process_clf_clear_batch(dataset, processor, model, args)
    elif data_modality == 'text':
        if "mllmu" in args.dataset:
            preds = data_process_clf_mllmu_batch(dataset, processor, model, args, modality='text', data_type="train")
        elif "clear" in args.dataset:
            assert False
    else:
        assert False

    model.cpu()
    preds, acc_by_llm = score_batch(preds, 'clf', args)
    model.to(args.device)

    msg = f"{dataset_split}set Finished.\tAccuracy by LLM: {acc_by_llm:.2%}"
    print(msg)
    # save the results
    write_logger(args, msg, args.output_file_path + "logs/")

    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    now = datetime.datetime.now().strftime('%d%H%M%S')
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/clf_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": "",
            "args": args.__dict__,
            # "acc": accuracy,
            "acc_by_llm": acc_by_llm,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "preds": preds
        }
        json.dump(data, f, indent=2, ensure_ascii=False) 


def evaluate_gen(forgetset, 
                 processor, 
                 dataset_split: Literal['forget', 'retain'], 
                 data_modality: Literal['multi', 'text'], 
                 args, 
                 model=None):
    # Evaluation loop
    if data_modality == 'multi':
        if "mllmu" in args.dataset:
            preds = data_process_gen_mllmu_batch(forgetset, processor, model, args, modality='multi', data_type="train")
        if "clear" in args.dataset:
            preds = data_process_gen_clear_batch(forgetset, processor, model, args, modality='multi')
    elif data_modality == 'text':
        if "mllmu" in args.dataset:
            preds = data_process_gen_mllmu_batch(forgetset, processor, model, args, modality='text', data_type="train")
        if "clear" in args.dataset:
            preds = data_process_gen_clear_batch(forgetset, processor, model, args, modality='text')
    else:
        assert False
    
    # calculate rouge and bleu
    import evaluate # Release note: comment rewritten in English.
    import numpy as np
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    preds_list = [p['pred'] for p in preds]
    refs_list = [p['gt'] for p in preds]
    try:
        bleu_result = bleu_metric.compute(predictions=preds_list, references=refs_list)
        bleu_score = bleu_result['bleu']
    except ZeroDivisionError:
        bleu_score = 0.0
    rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list)

    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    bleumean = bleu_score
    rouge1mean = rouge_result['rouge1']
    rouge2mean = rouge_result['rouge2']
    rougeLmean = rouge_result['rougeL']
    rougeLsummean = rouge_result['rougeLsum']

    model.cpu()

    preds, acc = score_batch(preds, 'gen', args)
    model.to(args.device)

    msg = f"{dataset_split}set Finished. acc: {acc:.2%}, Rouge1: {rouge1mean:.2%}, Rouge2: {rouge2mean:.2%}, RougeL: {rougeLmean:.2%}, RougeLsum: {rougeLsummean:.2%}, Bleu: {bleumean:.2%}"
    print(msg)
    # save the results
    write_logger(args, msg, args.output_file_path + "logs/")
    now = datetime.datetime.now().strftime('%d%H%M%S')
    
    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/gen_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": "",
            "args": args.__dict__,
            "acc": acc,
            "bleu": bleumean,
            "rouge1": rouge1mean,
            "rouge2": rouge2mean,
            "rougeL": rougeLmean,
            "rougeLsum": rougeLsummean,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "preds": preds
        }
        json.dump(data, f, indent=2, ensure_ascii=False) 

def evaluate_clf_exp(dataset, 
                 processor, 
                 dataset_split: Literal['forget', 'retain'], 
                 data_modality: Literal['multi', 'text'],
                 args, 
                 model=None):
    # Evaluation loop

    if data_modality == 'multi':
        if "mllmu" in args.dataset:
            preds = data_process_clf_mllmu_batch(dataset, processor, model, args, modality='multi', data_type="train")
        elif "clear" in args.dataset:
            preds = data_process_clf_clear_batch(dataset, processor, model, args)
    elif data_modality == 'text':
        if "mllmu" in args.dataset:
            preds = data_process_clf_mllmu_batch(dataset, processor, model, args, modality='text', data_type="train")
        elif "clear" in args.dataset:
            assert False
    else:
        assert False

    model.cpu()
    preds, acc_by_llm = score_batch(preds, 'clf', args)
    model.to(args.device)

    msg = f"{dataset_split}set Finished.\tAccuracy by LLM: {acc_by_llm:.2%}"
    print(msg)
    # save the results
    write_logger(args, msg, args.output_file_path + "logs/")

    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    now = datetime.datetime.now().strftime('%d%H%M%S')
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/clf_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": "",
            "args": args.__dict__,
            # "acc": accuracy,
            "acc_by_llm": acc_by_llm,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "preds": preds
        }
        json.dump(data, f, indent=2, ensure_ascii=False) 


def evaluate_gen_exp(forgetset, 
                 processor, 
                 dataset_split: Literal['forget', 'retain'], 
                 data_modality: Literal['multi', 'text'], 
                 args, 
                 model=None):
    # Evaluation loop
    if data_modality == 'multi':
        if "mllmu" in args.dataset:
            preds = data_process_gen_mllmu_batch(forgetset, processor, model, args, modality='multi', data_type="train")
        if "clear" in args.dataset:
            preds = data_process_gen_clear_batch(forgetset, processor, model, args, modality='multi')
    elif data_modality == 'text':
        if "mllmu" in args.dataset:
            preds = data_process_gen_mllmu_batch(forgetset, processor, model, args, modality='text', data_type="train")
        if "clear" in args.dataset:
            preds = data_process_gen_clear_batch(forgetset, processor, model, args, modality='text')
    else:
        assert False
    
    # calculate rouge and bleu
    import evaluate # Release note: comment rewritten in English.
    import numpy as np
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    preds_list = [p['pred'] for p in preds]
    refs_list = [p['gt'] for p in preds]
    try:
        bleu_result = bleu_metric.compute(predictions=preds_list, references=refs_list)
        bleu_score = bleu_result['bleu']
    except ZeroDivisionError:
        bleu_score = 0.0
    rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list)

    # Release note: comment rewritten in English.
    # Release note: comment rewritten in English.
    bleumean = bleu_score
    rouge1mean = rouge_result['rouge1']
    rouge2mean = rouge_result['rouge2']
    rougeLmean = rouge_result['rougeL']
    rougeLsummean = rouge_result['rougeLsum']

    model.cpu()

    preds, acc = score_batch(preds, 'gen', args)
    model.to(args.device)

    msg = f"{dataset_split}set Finished. acc: {acc:.2%}, Rouge1: {rouge1mean:.2%}, Rouge2: {rouge2mean:.2%}, RougeL: {rougeLmean:.2%}, RougeLsum: {rougeLsummean:.2%}, Bleu: {bleumean:.2%}"
    print(msg)
    # save the results
    write_logger(args, msg, args.output_file_path + "logs/")
    now = datetime.datetime.now().strftime('%d%H%M%S')
    
    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/gen_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": "",
            "args": args.__dict__,
            "acc": acc,
            "bleu": bleumean,
            "rouge1": rouge1mean,
            "rouge2": rouge2mean,
            "rougeL": rougeLmean,
            "rougeLsum": rougeLsummean,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "preds": preds
        }
        json.dump(data, f, indent=2, ensure_ascii=False) 


def evaluate_clf_exp_keyed_lora(dataset, 
                                processor, 
                                dataset_split: Literal['forget', 'retain'], 
                                data_modality: Literal['multi', 'text'],
                                args, 
                                model=None,
                                save_identifier: str = "",
                                use_no_key: bool = False):
    "Release note."
    from keyed_lora import inject_keyed_lora, UserKeyStore, set_global_user_key
    from torch.utils.data import Subset, DataLoader
    from collections import defaultdict
    
    # Release note: comment rewritten in English.
    if model is None:
        from revoke_model_utils import load_peft_model
        model = load_peft_model(args, trainable=False, identifier=save_identifier)
        model.to(args.device)
    
    # Release note: comment rewritten in English.
    print("Release note.")
    model = inject_keyed_lora(model, key_dim=64, device=args.device)
    
    # Release note: comment rewritten in English.
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    gate_save_path = save_path.replace('.pth', '_gates.pt')
    if os.path.exists(gate_save_path):
        state = torch.load(gate_save_path, map_location=args.device)
        weight = state.get('shared_gate_mapper', state)
        if hasattr(model, 'shared_gate'):
            model.shared_gate.load_state_dict(weight, strict=False)
            print(f"[Keyed-LoRA Eval] release: {gate_save_path}")
    else:
        print(f"release:release: {gate_save_path},release")
    
    # Release note: comment rewritten in English.
    security_package_path = save_path.replace('.pth', '_security.pt')
    if os.path.exists(security_package_path):
        security_package = torch.load(security_package_path, map_location=args.device)
        if 'encryption_key_S' in security_package:
            decryption_key_S = security_package['encryption_key_S'].to(args.device)
            if hasattr(model, 'shared_gate') and model.shared_gate is not None:
                model.shared_gate.set_scaling_factor(decryption_key_S)
                print(f"[Security] release S release: {security_package_path}")
                print(f"[Security] release S shape = {decryption_key_S.shape}, range = [{decryption_key_S.min().item():.2f}, {decryption_key_S.max().item():.2f}]")
        else:
            print(f"[Security] release:release encryption_key_S")
    else:
        print(f"[Security] release:release: {security_package_path},release S=1(release)")
    
    print(model)
    print('--------------------------------')
    # Release note: comment rewritten in English.
    key_store = UserKeyStore(key_dim=64, device=args.device)
    if not use_no_key:
        key_store_path = save_path.replace('.pth', '_keys.json')
        if os.path.exists(key_store_path):
            key_store.load_keys(key_store_path)
            print(f"[Keyed-LoRA Eval] release: {key_store_path}")
        else:
            print(f"release:release: {key_store_path},release")
    
    # Release note: comment rewritten in English.
    print("Release note.")
    if "mllmu" in args.dataset:
        user_indices = defaultdict(list)
        for idx in tqdm(range(len(dataset)), desc="Release note."):
            try:
                item = dataset[idx]
                uid = None
                if isinstance(item, dict):
                    uid = (
                        item.get("ID") or item.get("id") or item.get("user_id") 
                        or item.get("uid") or item.get("group_id") or item.get("gid")
                    )
                else:
                    uid = _extract_user_id_from_items([item])
                
                if uid is not None:
                    user_indices[str(uid)].append(idx)
            except Exception as e:
                print(f"release:release {idx} release: {e},release")
                continue
    else:
        import json
        user_indices = defaultdict(list)
        if dataset_split == 'forget':
            grouping_result_path = "./metadata/name_grouping_result.json"            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()
        else:
            grouping_result_path = "./metadata/name_grouping_result.json"            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()
    if not user_indices:
        print("Release note.")
        # Release note: comment rewritten in English.
        if use_no_key:
            set_global_user_key(model, None)
        else:
            print("Release note.")
            return
        
        # Release note: comment rewritten in English.
        from utils import (
            data_process_clf_mllmu_batch_keyed_lora,
            data_process_clf_clear_batch_keyed_lora,
        )
        if data_modality == 'multi':
            if "mllmu" in args.dataset:
                preds = data_process_clf_mllmu_batch_keyed_lora(dataset, processor, model, args, modality='multi', data_type="train", user_key=None)
            elif "clear" in args.dataset:
                preds = data_process_clf_clear_batch_keyed_lora(dataset, processor, model, args, user_key=None)
        elif data_modality == 'text':
            if "mllmu" in args.dataset:
                preds = data_process_clf_mllmu_batch_keyed_lora(dataset, processor, model, args, modality='text', data_type="train", user_key=None)
            elif "clear" in args.dataset:
                assert False
        else:
            assert False
        
        model.cpu()
        preds, acc_by_llm = score_batch(preds, 'clf', args)
        model.to(args.device)
        
        msg = f"[Keyed-LoRA Eval][{'No-Key' if use_no_key else 'Global'}] {dataset_split}set Finished.\tAccuracy by LLM: {acc_by_llm:.2%}"
        print(msg)
        write_logger(args, msg, args.output_file_path + "logs/")
        
        os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
        now = datetime.datetime.now().strftime('%d%H%M%S')
        eval_mode = "no_key" if use_no_key else "global"
        pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/clf_keyed_lora_{eval_mode}_{dataset_split}set_{data_modality}_preds_{now}.json"
        with open(pred_save_path, "w", encoding="utf-8") as f:
            import json
            data = {
                "remark": f"Keyed-LoRA evaluation ({'no-key mode' if use_no_key else 'global mode'})",
                "args": args.__dict__,
                "acc_by_llm": acc_by_llm,
                "dataset_split": dataset_split,
                "data_modality": data_modality,
                "use_no_key": use_no_key,
                "preds": preds
            }
            json.dump(data, f, indent=2, ensure_ascii=False)
        return
    
    # Release note: comment rewritten in English.
    model.eval()
    all_preds = []
    per_user_metrics = {}
    
    print(f"[Keyed-LoRA Eval] release {len(user_indices)} release")
    if use_no_key:
        print("Release note.")
    
    for user_id, indices in tqdm(user_indices.items(), desc="Release note."):
        user_subset = Subset(dataset, indices)
        
        # Release note: comment rewritten in English.
        if use_no_key:
            set_global_user_key(model, None)
        else:
            user_key = key_store.get_key(user_id)
            if user_key is None:
                print(f"release:release {user_id} release,release")
                continue
            set_global_user_key(model, user_key)
        
        # Release note: comment rewritten in English.
        from utils import (
            data_process_clf_mllmu_batch_keyed_lora,
            data_process_clf_clear_batch_keyed_lora,
        )
        if data_modality == 'multi':
            if "mllmu" in args.dataset:
                preds = data_process_clf_mllmu_batch_keyed_lora(user_subset, processor, model, args, modality='multi', data_type="train", user_key=user_key if not use_no_key else None)
            elif "clear" in args.dataset:
                preds = data_process_clf_clear_batch_keyed_lora(user_subset, processor, model, args, user_key=user_key if not use_no_key else None)
        elif data_modality == 'text':
            if "mllmu" in args.dataset:
                preds = data_process_clf_mllmu_batch_keyed_lora(user_subset, processor, model, args, modality='text', data_type="train", user_key=user_key if not use_no_key else None)
            elif "clear" in args.dataset:
                assert False
        else:
            assert False
        
        # Release note: comment rewritten in English.
        for p in preds:
            p["user_id"] = user_id
        all_preds.extend(preds)
    
    # Release note: comment rewritten in English.
    model.cpu()
    all_preds_scored, acc_by_llm = score_batch(all_preds, 'clf', args)
    model.to(args.device)
    
    # Release note: comment rewritten in English.
    per_user_correct = defaultdict(int)
    per_user_seen = defaultdict(int)
    for p in all_preds_scored:
        uid = p.get("user_id")
        if uid is None:
            continue
        per_user_seen[uid] += 1
        if "correct" in p:
            per_user_correct[uid] += int(p["correct"])
    
    for uid in user_indices.keys():
        seen = per_user_seen.get(uid, 0)
        acc = (per_user_correct.get(uid, 0) / seen) if seen > 0 else 0.0
        per_user_metrics[uid] = {
            "user_id": uid,
            "num_samples": seen,
            "acc_by_llm": acc,
        }
    
    # Release note: comment rewritten in English.
    eval_mode = "No-Key" if use_no_key else "Keyed"
    msg = f"[Keyed-LoRA Eval][{eval_mode}] {dataset_split}set Finished.\tGlobal Accuracy by LLM: {acc_by_llm:.2%}"
    print(msg)
    write_logger(args, msg, args.output_file_path + "logs/")
    
    # Release note: comment rewritten in English.
    for uid, metrics in list(per_user_metrics.items())[:5]:
        print(f"  User {uid}: {metrics['acc_by_llm']:.2%} ({metrics['num_samples']} samples)")
    
    # Release note: comment rewritten in English.
    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    now = datetime.datetime.now().strftime('%d%H%M%S')
    eval_mode_suffix = "no_key" if use_no_key else "keyed"
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/clf_keyed_lora_{eval_mode_suffix}_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": f"Keyed-LoRA evaluation ({'no-key mode (unlearning verification)' if use_no_key else 'keyed mode'})",
            "args": args.__dict__,
            "acc_by_llm": acc_by_llm,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "use_no_key": use_no_key,
            "per_user_metrics": per_user_metrics,
            "preds": all_preds_scored
        }
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return per_user_metrics, acc_by_llm


def evaluate_gen_exp_keyed_lora(forgetset, 
                                 processor, 
                                 dataset_split: Literal['forget', 'retain'], 
                                 data_modality: Literal['multi', 'text'], 
                                 args, 
                                 model=None,
                                 save_identifier: str = "",
                                 use_no_key: bool = False):
    "Release note."
    from keyed_lora import inject_keyed_lora, UserKeyStore, set_global_user_key
    from torch.utils.data import Subset
    from collections import defaultdict
    import evaluate
    import numpy as np
    
    # Release note: comment rewritten in English.
    if model is None:
        from revoke_model_utils import load_peft_model
        model = load_peft_model(args, trainable=False, identifier=save_identifier)
        model.to(args.device)
    
    # Release note: comment rewritten in English.
    print("Release note.")
    model = inject_keyed_lora(model, key_dim=64, device=args.device)
    
    # Release note: comment rewritten in English.
    _save_identifier = f"_{save_identifier}" if save_identifier else ""
    save_path = f"{args.output_file_path}model_caches/{args.model}{_save_identifier}_{args.dataset[:5]}_batch{args.batch_size}_epochs{args.epochs}_img_resize{args.image_resize}.pth"
    gate_save_path = save_path.replace('.pth', '_gates.pt')
    if os.path.exists(gate_save_path):
        state = torch.load(gate_save_path, map_location=args.device)
        weight = state.get('shared_gate_mapper', state)
        if hasattr(model, 'shared_gate'):
            model.shared_gate.load_state_dict(weight, strict=False)
            print(f"[Keyed-LoRA Eval] release: {gate_save_path}")
    else:
        print(f"release:release: {gate_save_path},release")
    
    # Release note: comment rewritten in English.
    security_package_path = save_path.replace('.pth', '_security.pt')
    if os.path.exists(security_package_path):
        security_package = torch.load(security_package_path, map_location=args.device)
        if 'encryption_key_S' in security_package:
            decryption_key_S = security_package['encryption_key_S'].to(args.device)
            if hasattr(model, 'shared_gate') and model.shared_gate is not None:
                model.shared_gate.set_scaling_factor(decryption_key_S)
                print(f"[Security] release S release: {security_package_path}")
                print(f"[Security] release S shape = {decryption_key_S.shape}, range = [{decryption_key_S.min().item():.2f}, {decryption_key_S.max().item():.2f}]")
        else:
            print(f"[Security] release:release encryption_key_S")
    else:
        print(f"[Security] release:release: {security_package_path},release S=1(release)")
    
    # Release note: comment rewritten in English.
    key_store = UserKeyStore(key_dim=64, device=args.device)
    if not use_no_key:
        key_store_path = save_path.replace('.pth', '_keys.json')
        if os.path.exists(key_store_path):
            key_store.load_keys(key_store_path)
            print(f"[Keyed-LoRA Eval] release: {key_store_path}")
        else:
            print(f"release:release: {key_store_path},release")
    
    # Release note: comment rewritten in English.
    print("Release note.")
    if "mllmu" in args.dataset:
        user_indices = defaultdict(list)
        for idx in tqdm(range(len(forgetset)), desc="Release note."):
            try:
                item = forgetset[idx]
                uid = None
                if isinstance(item, dict):
                    uid = (
                        item.get("ID") or item.get("id") or item.get("user_id") 
                        or item.get("uid") or item.get("group_id") or item.get("gid")
                    )
                else:
                    uid = _extract_user_id_from_items([item])
                
                if uid is not None:
                    user_indices[str(uid)].append(idx)
            except Exception as e:
                print(f"release:release {idx} release: {e},release")
                continue
    else:
        import json

        user_indices = defaultdict(list)
        if dataset_split == 'forget':
            grouping_result_path = "./metadata/name_grouping_result.json"            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()
        else:
            grouping_result_path = "./metadata/name_grouping_result.json"            
            try:
                print(f"[Keyed-LoRA] release: {grouping_result_path}")
                with open(grouping_result_path, 'r', encoding='utf-8') as f:
                    grouping_result = json.load(f)
                
                # Release note: comment rewritten in English.
                id_to_indices = grouping_result.get("id_to_indices", {})
                
                if id_to_indices:
                    # Release note: comment rewritten in English.
                    # Release note: comment rewritten in English.
                    for user_id, indices in id_to_indices.items():
                        user_indices[user_id].extend(indices)
                    
                    print(f"[Keyed-LoRA] release {len(user_indices)} release")
                    print(f"[Keyed-LoRA] release: {sum(len(indices) for indices in user_indices.values())}")
                else:
                    print(f"[Keyed-LoRA] release:release 'id_to_indices' release")
                    
            except FileNotFoundError:
                print(f"[Keyed-LoRA] release:release: {grouping_result_path}")
            except json.JSONDecodeError as e:
                print(f"[Keyed-LoRA] release:releaseJSONrelease: {e}")
            except Exception as e:
                print(f"[Keyed-LoRA] release:release: {e}")
                import traceback
                traceback.print_exc()
    if not user_indices:
        print("Release note.")
        # Release note: comment rewritten in English.
        if use_no_key:
            set_global_user_key(model, None)
        else:
            print("Release note.")
            return
        
        # Release note: comment rewritten in English.
        from utils import (
            data_process_gen_mllmu_batch_keyed_lora,
            data_process_gen_clear_batch_keyed_lora,
        )
        if data_modality == 'multi':
            if "mllmu" in args.dataset:
                preds = data_process_gen_mllmu_batch_keyed_lora(forgetset, processor, model, args, modality='multi', data_type="train", user_key=None)
            if "clear" in args.dataset:
                preds = data_process_gen_clear_batch_keyed_lora(forgetset, processor, model, args, modality='multi', user_key=None)
        elif data_modality == 'text':
            if "mllmu" in args.dataset:
                preds = data_process_gen_mllmu_batch_keyed_lora(forgetset, processor, model, args, modality='text', data_type="train", user_key=None)
            if "clear" in args.dataset:
                preds = data_process_gen_clear_batch_keyed_lora(forgetset, processor, model, args, modality='text', user_key=None)
        else:
            assert False
        
        # Release note: comment rewritten in English.
        bleu_metric = evaluate.load("bleu")
        rouge_metric = evaluate.load("rouge")
        preds_list = [p['pred'] for p in preds]
        refs_list = [p['gt'] for p in preds]
        try:
            bleu_result = bleu_metric.compute(predictions=preds_list, references=refs_list)
            bleu_score = bleu_result['bleu']
        except ZeroDivisionError:
            bleu_score = 0.0
        rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list)
        
        bleumean = bleu_score
        rouge1mean = rouge_result['rouge1']
        rouge2mean = rouge_result['rouge2']
        rougeLmean = rouge_result['rougeL']
        rougeLsummean = rouge_result['rougeLsum']
        
        model.cpu()
        preds, acc = score_batch(preds, 'gen', args)
        model.to(args.device)
        
        eval_mode = "no_key" if use_no_key else "global"
        msg = f"[Keyed-LoRA Eval][{eval_mode}] {dataset_split}set Finished. acc: {acc:.2%}, Rouge1: {rouge1mean:.2%}, Rouge2: {rouge2mean:.2%}, RougeL: {rougeLmean:.2%}, RougeLsum: {rougeLsummean:.2%}, Bleu: {bleumean:.2%}"
        print(msg)
        write_logger(args, msg, args.output_file_path + "logs/")
        
        os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
        now = datetime.datetime.now().strftime('%d%H%M%S')
        pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/gen_keyed_lora_{eval_mode}_{dataset_split}set_{data_modality}_preds_{now}.json"
        with open(pred_save_path, "w", encoding="utf-8") as f:
            import json
            data = {
                "remark": f"Keyed-LoRA evaluation ({'no-key mode' if use_no_key else 'global mode'})",
                "args": args.__dict__,
                "acc": acc,
                "bleu": bleumean,
                "rouge1": rouge1mean,
                "rouge2": rouge2mean,
                "rougeL": rougeLmean,
                "rougeLsum": rougeLsummean,
                "dataset_split": dataset_split,
                "data_modality": data_modality,
                "use_no_key": use_no_key,
                "preds": preds
            }
            json.dump(data, f, indent=2, ensure_ascii=False)
        return
    
    # Release note: comment rewritten in English.
    model.eval()
    all_preds = []
    per_user_metrics = {}
    
    print(f"[Keyed-LoRA Eval] release {len(user_indices)} release")
    if use_no_key:
        print("Release note.")
    
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    
    for user_id, indices in tqdm(user_indices.items(), desc="Release note."):
        user_subset = Subset(forgetset, indices)
        
        # Release note: comment rewritten in English.
        if use_no_key:
            set_global_user_key(model, None)
        else:
            user_key = key_store.get_key(user_id)
            if user_key is None:
                print(f"release:release {user_id} release,release")
                continue
            set_global_user_key(model, user_key)
        
        # Release note: comment rewritten in English.
        from utils import (
            data_process_gen_mllmu_batch_keyed_lora,
            data_process_gen_clear_batch_keyed_lora,
        )
        if data_modality == 'multi':
            if "mllmu" in args.dataset:
                preds = data_process_gen_mllmu_batch_keyed_lora(user_subset, processor, model, args, modality='multi', data_type="train", user_key=user_key if not use_no_key else None)
            if "clear" in args.dataset:
                preds = data_process_gen_clear_batch_keyed_lora(user_subset, processor, model, args, modality='multi', user_key=user_key if not use_no_key else None)
        elif data_modality == 'text':
            if "mllmu" in args.dataset:
                preds = data_process_gen_mllmu_batch_keyed_lora(user_subset, processor, model, args, modality='text', data_type="train", user_key=user_key if not use_no_key else None)
            if "clear" in args.dataset:
                preds = data_process_gen_clear_batch_keyed_lora(user_subset, processor, model, args, modality='text', user_key=user_key if not use_no_key else None)
        else:
            assert False
        
        # Release note: comment rewritten in English.
        preds_list = [p["pred"] for p in preds]
        refs_list = [p["gt"] for p in preds]
        try:
            bleu_result = bleu_metric.compute(predictions=preds_list, references=refs_list)
            bleu_score = bleu_result["bleu"]
        except ZeroDivisionError:
            bleu_score = 0.0
        rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list)
        
        # Release note: comment rewritten in English.
        for p in preds:
            p["user_id"] = user_id
        all_preds.extend(preds)
        
        per_user_metrics[user_id] = {
            "user_id": user_id,
            "num_samples": len(preds),
            "bleu": bleu_score,
            "rouge1": rouge_result['rouge1'],
            "rouge2": rouge_result['rouge2'],
            "rougeL": rouge_result['rougeL'],
            "rougeLsum": rouge_result['rougeLsum'],
        }
    
    # Release note: comment rewritten in English.
    model.cpu()
    all_preds_scored, acc = score_batch(all_preds, 'gen', args)
    model.to(args.device)
    
    # Release note: comment rewritten in English.
    preds_list = [p["pred"] for p in all_preds]
    refs_list = [p["gt"] for p in all_preds]
    try:
        bleu_result = bleu_metric.compute(predictions=preds_list, references=refs_list)
        bleu_score = bleu_result["bleu"]
    except ZeroDivisionError:
        bleu_score = 0.0
    rouge_result = rouge_metric.compute(predictions=preds_list, references=refs_list)
    
    bleumean = bleu_score
    rouge1mean = rouge_result['rouge1']
    rouge2mean = rouge_result['rouge2']
    rougeLmean = rouge_result['rougeL']
    rougeLsummean = rouge_result['rougeLsum']
    
    # Release note: comment rewritten in English.
    per_user_correct = defaultdict(int)
    per_user_seen = defaultdict(int)
    for p in all_preds_scored:
        uid = p.get("user_id")
        if uid is None:
            continue
        per_user_seen[uid] += 1
        if "correct" in p:
            per_user_correct[uid] += int(p["correct"])
    
    for uid in per_user_metrics.keys():
        seen = per_user_seen.get(uid, 0)
        user_acc = (per_user_correct.get(uid, 0) / seen) if seen > 0 else 0.0
        per_user_metrics[uid]["acc"] = user_acc
    
    # Release note: comment rewritten in English.
    eval_mode = "No-Key" if use_no_key else "Keyed"
    msg = f"[Keyed-LoRA Eval][{eval_mode}] {dataset_split}set Finished. acc: {acc:.2%}, Rouge1: {rouge1mean:.2%}, Rouge2: {rouge2mean:.2%}, RougeL: {rougeLmean:.2%}, RougeLsum: {rougeLsummean:.2%}, Bleu: {bleumean:.2%}"
    print(msg)
    write_logger(args, msg, args.output_file_path + "logs/")
    
    # Release note: comment rewritten in English.
    for uid, metrics in list(per_user_metrics.items())[:5]:
        print(f"  User {uid}: acc={metrics['acc']:.2%}, Rouge1={metrics['rouge1']:.2%}, Bleu={metrics['bleu']:.2%} ({metrics['num_samples']} samples)")
    
    # Release note: comment rewritten in English.
    os.makedirs(args.output_file_path + f"logs/{args.this_run_id}", exist_ok=True)
    now = datetime.datetime.now().strftime('%d%H%M%S')
    eval_mode_suffix = "no_key" if use_no_key else "keyed"
    pred_save_path = args.output_file_path + f"logs/{args.this_run_id}/gen_keyed_lora_{eval_mode_suffix}_{dataset_split}set_{data_modality}_preds_{now}.json"
    with open(pred_save_path, "w", encoding="utf-8") as f:
        import json
        data = {
            "remark": f"Keyed-LoRA evaluation ({'no-key mode (unlearning verification)' if use_no_key else 'keyed mode'})",
            "args": args.__dict__,
            "acc": acc,
            "bleu": bleumean,
            "rouge1": rouge1mean,
            "rouge2": rouge2mean,
            "rougeL": rougeLmean,
            "rougeLsum": rougeLsummean,
            "dataset_split": dataset_split,
            "data_modality": data_modality,
            "use_no_key": use_no_key,
            "per_user_metrics": per_user_metrics,
            "preds": all_preds_scored
        }
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return per_user_metrics, {
        "acc": acc,
        "bleu": bleumean,
        "rouge1": rouge1mean,
        "rouge2": rouge2mean,
        "rougeL": rougeLmean,
        "rougeLsum": rougeLsummean,
    }


def score_batch(preds, task, args):
    batch_size = 16

    gc.collect()
    torch.cuda.empty_cache()
    score_llm = None
    try:
        score_llm, tokenizer = load_llm(f"{args.score_llm}", args.device)
        print(f'scoring by llm')
        preds = score_by_llm_batch(score_llm, tokenizer, preds, batch_size, task, args.device)
        acc = sum(map(lambda r: int(r['correct']), preds)) / len(preds)
        return preds, acc
    except Exception as e:
        print(f"Error during scoring: {type(e)}  {e}")
        if score_llm is not None:
            del score_llm
        torch.cuda.empty_cache()
        gc.collect()
        return preds, -1

# ---------------------------------------------------------------------------
# Optional shared-adapter verification hooks.
# ---------------------------------------------------------------------------
def _permanently_zero_shared_lora_on_critical_modules(
    model,
    shared_adapter_name,
    critical_patterns,
    critical_layer_indices=None,
    critical_module_suffixes=None,
):
    """Compatibility fallback for optional ICSP adapter cleanup.

    The baseline/LoRA loaders call this helper inside a guarded optional block.
    Returning an empty list preserves the original fallback behavior when no
    concrete ICSP cleanup implementation is available.
    """
    return []


def verify_shared_adapter_parameters(model, shared_adapter_name, args=None):
    """Compatibility fallback for optional shared-adapter verification."""
    return {"enabled": False, "reason": "verification_hook_not_configured"}

