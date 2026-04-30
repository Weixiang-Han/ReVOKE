# ReVOKE and Baseline Experiment Package

This package contains the cleaned code for ReVOKE, its attack/supplemental evaluations, DoRA/AdaLoRA variants, and baseline-method experiments. The cleanup keeps training, unlearning, attack, and evaluation logic unchanged. Filesystem paths are centralized in `config.json`; hyperparameters remain in the scripts to preserve the original experiment behavior.

## 1. Repository layout

```text
.
|-- config.json
|-- project_config.py
|-- requirements.txt
|-- revoke_train.py
|-- revoke_post_forget_eval.py
|-- revoke_train_eval.py
|-- revoke_model_utils.py
|-- ucra_lora.py
|-- keyed_lora.py
|-- load_data.py
|-- clear.py
|-- mllmu_bench.py
|-- test_data.py
|-- utils.py
|-- myqwen2vl.py
|-- partial_linear.py
|-- score_by_llm.py
|-- write_log.py
|-- Attacks/
|   |-- mobv_adaptive_bap_sga.py
|   |-- security_ape.py
|   |-- security_mia_hu_vlm.py
|   |-- security_sua_ape.py
|   |-- security_sua_cross_user.py
|-- AddExp/
|   |-- supp_revoke_unified.py
|-- LoRAs/
|   |-- TRAIN_loRAs.py
|   |-- TEST_loRAs.py
|   |-- load_model_dora_adalora.py
|-- Baselines/
|   |-- train_baseline.py
|   |-- train_retain_only_baseline.py
|   |-- train_unlearning_suite.py
|   |-- train_lora_variants.py
|   |-- USER_LORA_BANK_TRAIN_EVAL.py
|   |-- load_model.py
|   |-- load_model_lora_variants.py
|   |-- load_data.py
|   |-- train_eval.py
|   |-- train_eval_lora_variants.py
|   |-- unlearning.py
|   |-- agg_unlearning.py
|   |-- MIP.py
|   |-- manu.py
|   |-- unified_unlearning.py
|   |-- fisher.py
|   |-- ig.py
|   |-- test_data.py
|   `-- utils.py
|-- idx_clear/
|-- idx_clear_10/
|-- MLLMU-Bench/
|-- CLEAR/
`-- VLMs/
```



## 2. Environment setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The requirements include the packages used by the ReVOKE, attack, LoRA-variant, and baseline scripts. If the pinned `flash-attn` wheel does not match your CUDA/Torch environment, install the compatible wheel for your machine.

## 3. Central path configuration

Edit `config.json` before running experiments. It stores only path/model/dataset locations. Do not move training hyperparameters into this file.

```json
{
  "paths": {
    "project_root": ".",
    "data_root": ".",
    "output_root": "outputs",
    "baseline_output_root": "outputs/baselines",
    "user_lora_root": "outputs/baselines/user_lora_bank",
    "vlm_root": "VLMs",
    "metadata_root": ".",
    "score_model": "VLMs/llama3-instruct"
  }
}
```

Environment variables override `config.json`:

```bash
export REVOKE_CONFIG=/path/to/config.json
export MIP_EDITOR_ROOT=/path/to/project
export DATA_ROOT=/path/to/project
export VLM_ROOT=/path/to/project/VLMs
export OUTPUT_ROOT=/path/to/project/outputs
export BASELINE_OUTPUT_ROOT=/path/to/project/outputs/baselines
export USER_LORA_ROOT=/path/to/project/outputs/baselines/user_lora_bank
export SCORE_MODEL=/path/to/project/VLMs/llama3-instruct
```

Recommended local placement:

```text
<project_root>/MLLMU-Bench/
<project_root>/CLEAR/
<project_root>/VLMs/
<project_root>/idx_clear/
<project_root>/idx_clear_10/
<project_root>/outputs/
```

## 4. Datasets

Place datasets under the configured `data_root`.

### MLLMU-Bench

Official resources:

- Hugging Face dataset: https://huggingface.co/datasets/MLLMMU/MLLMU-Bench
- GitHub repository: https://github.com/franciscoliu/MLLMU-Bench

Expected local layout:

```text
MLLMU-Bench/
|-- ft_Data/train-00000-of-00001.parquet
|-- Full_Set/train-00000-of-00001.parquet
|-- Test_Set/test-merged.parquet
|-- forget_5/train-00000-of-00001.parquet
|-- retain_5/train-00000-of-00001.parquet
|-- forget_10/train-00000-of-00001.parquet
`-- retain_10/train-00000-of-00001.parquet
```

### CLEAR

Official resources:

- Hugging Face dataset: https://huggingface.co/datasets/therem/CLEAR
- Paper/resource entry: https://huggingface.co/papers/2410.18057

Expected local layout:

```text
CLEAR/
|-- full
|-- full+tofu
|-- forget05_perturbed
|-- forget05+tofu
|-- retain05_perturbed
|-- retain05+tofu
|-- forget10_perturbed
|-- forget10+tofu
`-- retain10+tofu
```

CLEAR grouping metadata is read from `idx_clear/` for 5% forgetting and `idx_clear_10/` for 10% forgetting. These paths can be changed through `metadata_root`, `metadata.clear_group_dir`, and `metadata.clear_group_dir_alt` in `config.json`.

## 5. Models

Place downloaded model/cache folders under `VLMs/` or set `VLM_ROOT` to another directory.

Common model IDs used by the scripts:

- `Qwen/Qwen3-VL-8B-Instruct`: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- `Qwen/Qwen3-VL-4B-Instruct`: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- `llava-hf/llava-v1.6-vicuna-7b-hf`: https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf
- `llava-hf/llava-1.5-7b-hf`: https://huggingface.co/llava-hf/llava-1.5-7b-hf
- `google/gemma-3-12b-it`: https://huggingface.co/google/gemma-3-12b-it
- `openai/clip-vit-base-patch32`: https://huggingface.co/openai/clip-vit-base-patch32

Example local layout:

```text
VLMs/
|-- qwen3/
|-- qwen3-4b/
|-- Qwen2.5-VL-3B-Instruct/
|-- Qwen2-VL-2B-Instruct/
|-- LLAVA-1.6-V/
|-- llava-1.5-7b-hf/
|-- Gemma-12b/
|-- CLIP/
`-- llama3-instruct/
```

The `models` section in `config.json` maps model IDs to local cache folders.

## 6. ReVOKE experiments

### Train ReVOKE

```bash
python revoke_train.py \
  --dataset mllmu \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --train_flag True \
  --eval_flag True
```

The training script builds the UCRA adapter and MOBV boundary model, saves artifacts under `output_root`, and can run pre-forget evaluation.

### Post-forget evaluation

```bash
python revoke_post_forget_eval.py \
  --dataset mllmu \
  --model Qwen/Qwen3-VL-8B-Instruct
```

This evaluates the post-revocation service path, including user-state deletion and gate-space scrub when enabled.

## 7. Attack evaluations

Attack scripts live in `Attacks/` and reuse the ReVOKE utilities from the project root.

### MOBV-aware BAP/SGA adaptive attacks

```bash
python Attacks/mobv_adaptive_bap_sga.py \
  --dataset mllmu \
  --mobv_two_task gen \
  --mobv_two_attacks bap,sga \
  --mobv_two_budgets 10,50,100
```

### SUA / APE / cross-user attacks

```bash
python Attacks/security_sua_ape.py --dataset mllmu
python Attacks/security_sua_cross_user.py --dataset mllmu
python Attacks/security_ape.py --dataset mllmu
```

### Membership-inference style evaluation

```bash
python Attacks/security_mia_hu_vlm.py --dataset mllmu
```

This script uses `sentence-transformers` when semantic embedding features are enabled.

## 8. Supplemental experiments

The unified supplemental runner lives in `AddExp/`:

```bash
python AddExp/supp_revoke_unified.py \
  --dataset mllmu \
  --supp_experiments identity,ablation,attack,adaptive,continuous,synthetic,sensitivity \
  --supp_task gen
```

Implemented experiments:

- E1 service-level identity-path evaluation
- E2 UCRA / scrub / MOBV ablation
- E3 retained-identity attack evaluation
- E4 MOBV-aware adaptive attack
- E5 continuous unlearning cost and performance
- E6 large-scale synthetic revocation overhead
- E7 gate-space scrub sensitivity

## 9. DoRA and AdaLoRA ReVOKE-style variants

DoRA/AdaLoRA scripts live in `LoRAs/`.

Training and pre-forget evaluation:

```bash
python LoRAs/TRAIN_loRAs.py \
  --dataset mllmu \
  --lora_variant adalora
```

Post-forget evaluation:

```bash
python LoRAs/TEST_loRAs.py \
  --dataset mllmu \
  --lora_variant adalora
```

Use `--lora_variant dora` for DoRA and `--lora_variant lora` for plain LoRA.

## 10. Baseline experiments

Baseline scripts live in `Baselines/`. They are independent from the ReVOKE training flow. The local import order is configured so that baseline scripts use `Baselines/load_model.py`, `Baselines/load_data.py`, `Baselines/train_eval.py`, and related baseline-only helper modules.

Run from the project root:

### Standard baseline training/evaluation

```bash
python Baselines/train_baseline.py
```

### Retain-only baseline

```bash
python Baselines/train_retain_only_baseline.py
```

### Multi-method unlearning suite

```bash
python Baselines/train_unlearning_suite.py
```

### DoRA/AdaLoRA baseline variants

```bash
python Baselines/train_lora_variants.py
```

### Per-user LoRA-bank baseline

Train per-user LoRA adapters:

```bash
python Baselines/USER_LORA_BANK_TRAIN_EVAL.py \
  --dataset mllmu \
  --train_flag True \
  --eval_flag False
```

Evaluate after deleting user adapters:

```bash
python Baselines/USER_LORA_BANK_TRAIN_EVAL.py \
  --dataset mllmu \
  --train_flag False \
  --eval_flag True \
  --user_lora_eval_tasks gen,clf \
  --user_lora_forget_modes base,random_lora
```

Per-user LoRA-bank artifacts are saved under `user_lora_root`.

## 11. Sanity checks before full runs

After editing `config.json`, run lightweight checks from the project root:

```bash
python - <<'PY'
from project_config import project_root, data_root, vlm_root, output_root, dataset_path, clip_cache_dir
print("project_root:", project_root())
print("data_root:", data_root())
print("vlm_root:", vlm_root())
print("output_root:", output_root())
print("mllmu train:", dataset_path("mllmu", "train_path"))
print("clip cache:", clip_cache_dir())
PY
```

Then run the desired script with a small subset or reduced number of users before launching full experiments.


