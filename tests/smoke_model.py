"""GPU interface check: real data, generation, keyed-LoRA backward and reload."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "core")]
from revoke_delivery.settings import select_model, shared_core_arguments, CORE_ROOT
from revoke_delivery.runtime import core_environment, dump_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("intern", "qwen"), required=True)
    opts = parser.parse_args()
    select_model(opts.model)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="smoke-") as directory:
        work = Path(directory)
        os.environ.update(core_environment(work))
        os.chdir(CORE_ROOT)
        import torch
        from revoke_train import build_parser, _prepare_args, patch_keyed_lora_no_crypto, _run_generation_for_user_subset, score_batch
        from revoke_model_utils import load_model
        from model_compat import load_processor, release_for_scoring
        from load_data import load_data_train, load_data_forget
        from torch.utils.data import Subset
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        import keyed_lora
        args = _prepare_args(build_parser().parse_args([
            *shared_core_arguments(work), "--train_flag", "True", "--eval_flag", "True"]))
        processor = load_processor(args.model, padding_side="right", local_files_only=True)
        trainset, loader = load_data_train(processor, args)
        batch = next(iter(loader))
        print("[smoke] real batch", batch[0].shape, flush=True)
        model = load_model(args, visual_trainable=False)
        patch_keyed_lora_no_crypto()
        model = keyed_lora.inject_keyed_lora(model, key_dim=args.key_dim, device=args.device)
        store = keyed_lora.UserKeyStore(key_dim=args.key_dim, device=args.device)
        state = store.generate_key("smoke")
        keyed_lora.set_global_user_key(model, state)
        model.enable_input_require_grads()
        model.train()
        ids, mask, pixels, grid, labels, _ = batch
        inputs = {"input_ids": ids, "attention_mask": mask, "pixel_values": pixels,
                  "image_grid_thw": grid, "labels": labels}
        inputs = {k: v.to(args.device) for k, v in inputs.items() if v is not None}
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
        output = model(**inputs)
        loss = output.loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        training_loss = float(loss.detach())
        lora_gradient = any(p.grad is not None and bool(p.grad.abs().sum() > 0)
                            for n, p in model.named_parameters() if "lora_" in n)
        if not lora_gradient:
            raise ValueError("No LoRA gradient")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del output, inputs
        torch.cuda.empty_cache()
        model.eval()
        processor.tokenizer.padding_side = "left"
        _, forget_gen, _ = load_data_forget(processor, args)
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        predictions, metrics = _run_generation_for_user_subset(
            Subset(forget_gen, [0]), processor, model, args, "forget", "multi", state)
        snapshot = {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}
        model.save_pretrained(work / "adapter")
        from safetensors.torch import load_file
        saved = load_file(work / "adapter" / "adapter_model.safetensors")
        if set(saved) != set(snapshot) or any(not torch.equal(saved[k], snapshot[k].cpu()) for k in saved):
            raise ValueError("Saved adapter differs from trained adapter")
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.data.zero_()
        set_peft_model_state_dict(model, saved)
        restored = get_peft_model_state_dict(model)
        if any(not torch.equal(restored[k], snapshot[k]) for k in snapshot):
            raise ValueError("Adapter reload mismatch")
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        replay, _ = _run_generation_for_user_subset(
            Subset(forget_gen, [0]), processor, model, args, "forget", "multi", state)
        if [row['pred'] for row in replay] != [row['pred'] for row in predictions]:
            raise ValueError("Generation differs after adapter restoration")
        torch.manual_seed(54321)
        torch.cuda.manual_seed_all(54321)
        no_key, _ = _run_generation_for_user_subset(
            Subset(forget_gen, [0]), processor, model, args, "forget", "multi", None)
        with model.disable_adapter():
            torch.manual_seed(54321)
            torch.cuda.manual_seed_all(54321)
            raw_base, _ = _run_generation_for_user_subset(
                Subset(forget_gen, [0]), processor, model, args, "forget", "multi", None)
        if [row['pred'] for row in no_key] != [row['pred'] for row in raw_base]:
            raise ValueError("Missing key does not reproduce the unadapted base model")
        devices = sorted({str(p.device) for p in model.parameters()})
        del snapshot, saved, restored, optimizer, loss
        release_for_scoring(model)
        torch.cuda.empty_cache()
        judged, accuracy = score_batch([{'question': 'Choose A.', 'options': {'A': 'yes', 'B': 'no'},
                                        'gt': 'A', 'pred': 'A'}], 'clf', args)
        if accuracy < 0 or len(judged) != 1:
            raise ValueError("Scorer failed")
        result = {"status": "passed", "model": opts.model, "batch_size": int(ids.shape[0]),
                  "loss": training_loss, "lora_gradient": lora_gradient,
                  "adapter_save_reload": "exact", "generation_samples": len(predictions),
                  "generation_restore": "exact", "no_key_matches_base": True, "scorer": "passed",
                  "rouge1": metrics["rouge1"], "devices": devices}
        dump_json(ROOT / "runs" / f"smoke_{opts.model}.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    (ROOT / "runs").mkdir(exist_ok=True)
    main()
