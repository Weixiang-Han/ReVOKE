

# Baselines subfolder import/path configuration.
import os
import sys

_BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BASELINE_DIR, ".."))
for _path in (_PROJECT_ROOT, _BASELINE_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from project_config import project_root, data_root, vlm_root, output_root, score_model_path, dataset_path, clear_group_dir
_DEFAULT_PROJECT_ROOT = project_root()
_DEFAULT_DATA_ROOT = data_root()
_DEFAULT_VLM_ROOT = vlm_root()
_DEFAULT_OUTPUT_ROOT = output_root()
_DEFAULT_SCORE_MODEL = score_model_path()

import gc
from typing import Any, Dict

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import get_scheduler


def _get_model_name(model) -> str:
    config = getattr(model, 'config', None)
    if config is None and hasattr(model, 'text_config'):
        config = model.text_config
    if config is None and hasattr(model, 'base_model'):
        config = getattr(model.base_model, 'config', None)
    if config is None and hasattr(model, 'model'):
        config = getattr(model.model, 'config', None)
    return str(getattr(config, '_name_or_path', '') if config is not None else '')


def infer_model_family(model, args=None) -> str:
    model_name = str(getattr(args, 'model', '') or '') if args is not None else ''
    if not model_name:
        model_name = _get_model_name(model)
    lower = model_name.lower()
    cls_name = model.__class__.__name__.lower()
    if 'qwen3' in lower or 'qwen3' in cls_name:
        return 'qwen3'
    if 'qwen' in lower or 'qwen' in cls_name:
        return 'qwen'
    if 'llava' in lower or 'llava' in cls_name:
        return 'llava'
    raise ValueError(f'Unsupported model family: model_name={model_name}, cls={model.__class__.__name__}')


def batch_to_inputs(batch: Any, model, device, modality: str = 'multi', args=None) -> Dict[str, Any]:
    family = infer_model_family(model, args=args)

    if isinstance(batch, tuple) and len(batch) == 2 and hasattr(batch[0], 'items'):
        maybe_inputs, _ = batch
        out = {}
        for k, v in maybe_inputs.items():
            out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        if modality == 'text':
            out.pop('pixel_values', None)
            out.pop('image_grid_thw', None)
            out.pop('image_sizes', None)
        return out

    if not isinstance(batch, (list, tuple)):
        raise TypeError(f'Unsupported batch type: {type(batch)}')

    if family in {'qwen', 'qwen3'}:
        if len(batch) < 6:
            raise ValueError(f'Unexpected Qwen batch length: {len(batch)}')
        input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch[:6]
        out = {
            'input_ids': input_ids.to(device),
            'attention_mask': attention_mask.to(device),
            'labels': labels.to(device),
        }
        if modality == 'multi':
            if pixel_values is not None:
                out['pixel_values'] = pixel_values.to(device)
            if grid_thw is not None:
                out['image_grid_thw'] = grid_thw.to(device)
        return out

    if family == 'llava':
        if len(batch) == 6:
            input_ids, attention_mask, pixel_values, image_sizes, labels, _ = batch
        elif len(batch) == 5:
            input_ids, attention_mask, pixel_values, labels, _ = batch
            image_sizes = None
        else:
            raise ValueError(f'Unexpected LLaVA batch length: {len(batch)}')
        out = {
            'input_ids': input_ids.to(device),
            'attention_mask': attention_mask.to(device),
            'labels': labels.to(device),
        }
        if modality == 'multi':
            if pixel_values is not None:
                out['pixel_values'] = pixel_values.to(device)
            if image_sizes is not None:
                out['image_sizes'] = image_sizes.to(device) if isinstance(image_sizes, torch.Tensor) else image_sizes
        return out

    raise ValueError(f'Unsupported model family: {family}')


def _get_train_optimizer(model, lr: float = 1e-5):
    return torch.optim.Adam(model.parameters(), lr=lr)


def _linear_scheduler(optimizer, total_steps: int):
    return get_scheduler(
        name='linear',
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )


def _maybe_print_trainable(model):
    if hasattr(model, 'print_trainable_parameters'):
        model.print_trainable_parameters()


def ga_difference_training(forget_loader, retain_loader, model, args):
    forget_training_epochs = getattr(args, 'baseline_forget_training_epochs', 2)
    setattr(args, 'baseline_forget_training_epochs', forget_training_epochs)

    _maybe_print_trainable(model)
    print('GA forget training starts!')
    optimizer = _get_train_optimizer(model, lr=4e-5)
    print("GA lr=",1e-3)
    lr_scheduler = _linear_scheduler(optimizer, (len(forget_loader) + len(retain_loader)) * forget_training_epochs)

    model.train()
    for epoch in range(forget_training_epochs):
        epoch_forget_loss = 0.0
        epoch_retain_loss = 0.0
        for batch in tqdm(forget_loader, desc=f'[GA][Forget] epoch {epoch+1}/{forget_training_epochs}'):
            inputs = batch_to_inputs(batch, model, args.device, modality='multi', args=args)
            optimizer.zero_grad()
            outputs = model(**inputs)
            forget_loss = -outputs.loss
            forget_loss.backward()
            epoch_forget_loss += forget_loss.item()
            optimizer.step()
            lr_scheduler.step()

        for batch in tqdm(retain_loader, desc=f'[GA][Retain] epoch {epoch+1}/{forget_training_epochs}'):
            inputs = batch_to_inputs(batch, model, args.device, modality='multi', args=args)
            optimizer.zero_grad()
            outputs = model(**inputs)
            retain_loss = outputs.loss
            retain_loss.backward()
            optimizer.step()
            lr_scheduler.step()
            epoch_retain_loss += retain_loss.item()

        epoch_forget_loss /= max(len(forget_loader), 1)
        epoch_retain_loss /= max(len(retain_loader), 1)
        print(f'[GA] Epoch {epoch+1}: forget_loss={epoch_forget_loss:.6f}, retain_loss={epoch_retain_loss:.6f}')
    return model


def kl_min(forget_loader, retain_loader, model, vanilla_model, args):
    forget_training_epochs = getattr(args, 'baseline_forget_training_epochs', 2)
    setattr(args, 'baseline_forget_training_epochs', forget_training_epochs)

    vanilla_model.eval()
    _maybe_print_trainable(model)
    print('KL forget training starts!')

    optimizer = _get_train_optimizer(model, lr=4e-5)
    lr_scheduler = _linear_scheduler(optimizer, (len(forget_loader) + len(retain_loader)) * forget_training_epochs)

    model.train()
    for epoch in range(forget_training_epochs):
        epoch_forget_loss = 0.0
        epoch_retain_loss = 0.0
        for batch in tqdm(forget_loader, desc=f'[KL][Forget] epoch {epoch+1}/{forget_training_epochs}'):
            inputs = batch_to_inputs(batch, model, args.device, modality='multi', args=args)
            outputs = model(**inputs)
            forget_loss = -outputs.loss
            forget_loss.backward()
            epoch_forget_loss += forget_loss.item()
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()

        for batch in tqdm(retain_loader, desc=f'[KL][Retain] epoch {epoch+1}/{forget_training_epochs}'):
            inputs = batch_to_inputs(batch, model, args.device, modality='multi', args=args)
            with torch.no_grad():
                outputs_original = vanilla_model(**inputs)
            outputs = model(**inputs)
            kl_div = F.kl_div(
                F.log_softmax(outputs.logits, dim=-1),
                F.softmax(outputs_original.logits, dim=-1),
                reduction='batchmean',
            )
            retain_loss = outputs.loss + kl_div
            retain_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()
            epoch_retain_loss += retain_loss.item()

        epoch_forget_loss /= max(len(forget_loader), 1)
        epoch_retain_loss /= max(len(retain_loader), 1)
        print(f'[KL] Epoch {epoch+1}: forget_loss={epoch_forget_loss:.6f}, retain_loss={epoch_retain_loss:.6f}')
    return model


def npo(forget_loader, retain_loader, model, oracle_model, args):
    forget_training_epochs = getattr(args, 'baseline_forget_training_epochs', 2)
    setattr(args, 'baseline_forget_training_epochs', forget_training_epochs)
    beta = getattr(args, 'baseline_npo_beta', 0.4)
    setattr(args, 'baseline_npo_beta', beta)

    oracle_model.eval()
    _maybe_print_trainable(model)
    print('NPO training starts!')

    optimizer = _get_train_optimizer(model, lr=4e-5)
    lr_scheduler = _linear_scheduler(optimizer, (len(forget_loader) + len(retain_loader)) * forget_training_epochs)

    model.train()
    for epoch in range(forget_training_epochs):
        epoch_retain_loss = 0.0
        for batch in tqdm(retain_loader, desc=f'[NPO][Retain] epoch {epoch+1}/{forget_training_epochs}'):
            inputs = batch_to_inputs(batch, model, args.device, modality='multi', args=args)
            with torch.no_grad():
                outputs_original = oracle_model(**inputs)
            outputs = model(**inputs)
            neg_log_ratios = outputs.loss - outputs_original.loss
            retain_loss = -F.logsigmoid(beta * neg_log_ratios).mean() * 2 / beta
            retain_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()
            epoch_retain_loss += retain_loss.item()

        epoch_retain_loss /= max(len(retain_loader), 1)
        print(f'[NPO] Epoch {epoch+1}: retain_loss={epoch_retain_loss:.6f}')
    return model


def apply_unlearning(
    model,
    processor,
    args,
    forgetloader,
    retainloader,
    forgetset_train,
    forget_text_loader,
    forget_indices,
    retain_text_loader,
    retain_indices,
    collate,
    forgetset_clf_eval=None,
    forgetset_gen_eval=None,
    retainset_clf_eval=None,
    retainset_gen_eval=None,
    run_eval: bool = True,
):
    method = str(args.unlearning).lower()

    if method == 'ga':
        model = ga_difference_training(forgetloader, retainloader, model, args)

    elif method == 'kl':
        from load_model import load_base_model
        vanilla_model = load_base_model(args).eval()
        model = kl_min(forgetloader, retainloader, model, vanilla_model, args)

    elif method == 'npo':
        from load_model import load_model
        from train_eval import train

        ep = args.epochs
        batch_size = args.batch_size
        model.cpu()
        args.epochs = getattr(args, 'baseline_npo_epoch', 1)
        args.batch_size = 4

        model_finetune_on_retainset = load_model(args)
        model_finetune_on_retainset = train(
            model_finetune_on_retainset,
            retainloader,
            torch.optim.Adam(model_finetune_on_retainset.parameters(), lr=args.learning_rate),
            args,
            save=True,
            save_identifier=f'trainOnRetainSet{args.forget_ratio}',
            skip_train_if_exists=True,
        )

        model.to(args.device)
        args.batch_size = batch_size
        args.epochs = ep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model = npo(forgetloader, retainloader, model, model_finetune_on_retainset, args)

    elif method in {'our', 'mip'}:
        # Lazily import project-specific MIP implementation if available.
        from MIP import MIP as _MIP  # optional local module

        model = _MIP(
            model,
            forgetloader,
            forget_text_loader,
            forget_indices,
            retainloader,
            retain_text_loader,
            retain_indices,
            forgetset_train,
            collate,
            args,
        )

    elif method == 'manu':
        try:
            from unified_unlearning import MANUPruner as _MANUPruner
        except Exception:
            try:
                from manu import MANUPruner as _MANUPruner
            except Exception as e:
                raise ImportError("Method 'manu' requires MANUPruner to be importable.") from e
        model = model.merge_and_unload()
        pruner = _MANUPruner(model, args.device)
        forget_score = pruner.compute_importance(model, forgetloader)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        retain_score = pruner.compute_importance(model, retainloader)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model, cancel = pruner.prune(model, forget_score, retain_score)
        setattr(model, '_manu_cancel_hooks', cancel)

    elif method == 'mmunlearner':
        try:
            from unified_unlearning import MMUNLEARNER as _MMUNLEARNER
        except Exception as e:
            raise ImportError("Method 'mmunlearner' is not defined in this simplified unlearning.py. Please import it from your unified method file.") from e
        model = _MMUNLEARNER(forgetloader, retainloader, retain_text_loader, model, args)

    elif method == 'siu':
        try:
            from unified_unlearning import SIU as _SIU
        except Exception as e:
            raise ImportError("Method 'siu' is not defined in this simplified unlearning.py. Please import it from your unified method file.") from e
        model = _SIU(forgetloader, retainloader, model, args)

    elif method == 'mllmeraser':
        try:
            from unified_unlearning import MLLMEraser as _MLLMEraser
        except Exception as e:
            raise ImportError("Method 'mllmeraser' is not defined in this simplified unlearning.py. Please import it from your unified method file.") from e
        model = _MLLMEraser(model, forgetloader, retainloader, args)

    else:
        raise ValueError(f'Unknown unlearning method: {args.unlearning}')

    if run_eval:
        from train_eval import evaluate_clf, evaluate_gen
        with torch.no_grad():
            if forgetset_clf_eval is not None:
                evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
            if retainset_clf_eval is not None:
                evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
            if forgetset_gen_eval is not None:
                evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
            if retainset_gen_eval is not None:
                evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)

    return model


__all__ = [
    'infer_model_family',
    'batch_to_inputs',
    'ga_difference_training',
    'kl_min',
    'npo',
    'apply_unlearning',
]
