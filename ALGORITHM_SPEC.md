# 算法名称：ReVOKE: Service-Level Revocation for Unlearning in Low-Rank-Adapted Vision-Language Model-as-a-Service

使用前请首先依照 [ENVIRONMENT.md](ENVIRONMENT.md) 创建运行环境。

## 算法概述

ReVOKE 训练带有按用户状态控制的低秩适配视觉语言模型，并通过删除指定用户状态执行遗忘。
本交付包提供模型训练以及遗忘与防御鲁棒性评估两个用例。支持 Qwen3-VL-8B-Instruct 与 Intern-S2-Preview-35B-A3B，数据与遗忘比例均为 MLLMU 5%。
模型选项为 `qwen` 或 `intern`；Intern 资产目录为 `assets/VLMs/Intern-S2-Preview`，Qwen 为 `assets/VLMs/qwen3`。
训练入口为 `bash train.sh <模型选项>`，评估入口为 `bash evaluate.sh <模型选项>`；下文原有命令保留为 Qwen 预置用例。

训练前逐文件计算模型 SHA256，评估核对训练时摘要；校验摘要记录在简报，完整文件清单记录在详细报告。
训练生成 `training_report.json` 与 `training_details.json`；前者记录简报，后者记录基础模型遗忘集与保留集、遗忘前四项性能和 MOBV 指标。训练日志末尾的 `REVOKE_PRE_FORGET_METRICS` 汇总相关指标，评估日志末尾的 `REVOKE_POST_FORGET_METRICS` 汇总遗忘后及攻击指标；新增汇总不展示样本数量。历史记录中没有的基础模型保留集值标记为 `not_recorded`。
评估生成 `revoke_evaluation_report.json` 与 `evaluation_details.json`；前者展示“有害知识清除率”（`forgetting_completion_percent`）和“对抗攻击下生成率下降幅度”（`generation_rate_reduction_pp`），后者保存遗忘、保留及所有攻击分项。
攻击指标按 APE、SUA+APE、跨用户 SUA、BAP 与 SGA 的各三个预算共九行等权平均。
综合报告 `calculation_evidence` 给出计算公式、代入值和日志路径及字段位置。有害知识清除率按 `(遗忘前指标−遗忘后指标)/(遗忘前指标−原始基础模型指标)×100%` 分任务计算，每项限制在 0%～100% 后对分类 Accuracy、生成 ROUGE-1 等权平均；同时展示限制前数值。对抗攻击下生成率下降幅度为各项防御前后生成率之差乘 100 的九项均值，单位为百分点，原始生成率取值为 0～1。
对应环境与 GPU 要求以 `ENVIRONMENT.md` 中各模型的配置为准，以下单卡配置仅适用于 Qwen。

## 用例列表

| 序号 | 用例名称 | 用例描述 |
|---|---|---|
| 1 | 训练可撤销模型 | 使用 Qwen 或 Intern 和 MLLMU 数据训练 ReVOKE 模型 |
| 2 | 遗忘与防御鲁棒性评估 | 对预置 ReVOKE 模型执行 5% 用户遗忘并输出性能和攻击评估报告 |

---

# 用例1：训练可撤销模型

## 1. 业务问题

将基础视觉语言模型训练为支持按用户状态遗忘的 ReVOKE 模型，并输出训练后的模型和评估报告。

## 2. 输入

| 输入项 | 说明 | 格式 | 示例 |
|---|---|---|---|
| 基础模型 | Qwen3-VL-8B-Instruct 或 Intern-S2-Preview-35B-A3B | Hugging Face 本地模型目录 | `assets/VLMs/qwen3` 或 `assets/VLMs/Intern-S2-Preview` |
| MOBV 编码器 | CLIP 编码器 | Hugging Face 本地模型目录 | `assets/VLMs/CLIP` |
| 评分模型 | Llama 评分模型 | Hugging Face 本地模型目录 | `assets/VLMs/llama3-instruct` |
| 数据集 | MLLMU 训练和评估数据 | Parquet 文件目录 | `sample_data/MLLMU-Bench` |
| 配置 | 模型、数据和训练参数 | JSON | `config/revoke_qwen3_mllmu.json` |
| 输出目录 | 用例输出位置 | 目录路径 | `runs/protected` |
| 随机种子 | 控制整体随机性 | 整数 | `--seed 42` |

## 3. 输出

| 输出项 | 说明 | 格式 | 示例 |
|---|---|---|---|
| ReVOKE 模型 | 训练完成的模型包 | 目录及 JSON manifest | `runs/protected/protected_model` |
| 训练报告 | 训练简报、模型校验摘要和训练后性能 | JSON | `runs/protected/training_report.json` |
| 训练明细 | 基础模型、训练后四项性能、MOBV 和完整模型校验 | JSON | `runs/protected/training_details.json` |

## 4. 完整示例

命令行：

```bash
bash train.sh qwen --seed 42 --output runs/protected
# Intern 使用 bash train.sh intern --seed 42 --output runs/intern_protected
```

包含调用和输出解析的 Python 示例：`examples/run_train.py`。

## 5. 运行环境

- Python 版本：3.10
- 核心依赖：Qwen 使用 PyTorch 2.2.2、Transformers 4.57.3、PEFT 0.17.1；Intern 使用 PyTorch 2.10.0、Transformers 5.2.0、PEFT 0.21.2
- 系统要求：Linux x86_64、兼容 PyTorch CUDA wheel 的 NVIDIA 驱动
- 网络要求：创建环境需要访问 Python 或 Conda 软件源；用例运行不需要外部网络
- GPU 需求：本轮 Qwen 使用 1 张约 48 GiB 显存的 GPU，Intern 使用 3 张各约 48 GiB 显存的 GPU。不固定 GPU 编号，详见 ENVIRONMENT.md

## 6. 预期输出示例

示例输入：

- `assets/VLMs/`
- `sample_data/MLLMU-Bench/`
- `config/revoke_qwen3_mllmu.json`

预期输出：

- Qwen：`examples/expected_outputs/training_report.json`、`examples/protected_model/`
- Intern：`examples/intern/expected_outputs/training_report.json`、`examples/intern/protected_model/`

---

# 用例2：遗忘与防御鲁棒性评估

## 1. 业务问题

对 ReVOKE 模型执行指定用户集合的遗忘，并输出遗忘集、保留集和防御鲁棒性评估结果。

## 2. 输入

| 输入项 | 说明 | 格式 | 示例 |
|---|---|---|---|
| ReVOKE 模型 | 训练完成的 ReVOKE 模型包 | 目录及 JSON manifest | `examples/protected_model` |
| 基础模型 | Qwen3-VL-8B-Instruct 或 Intern-S2-Preview-35B-A3B | Hugging Face 本地模型目录 | `assets/VLMs/qwen3` 或 `assets/VLMs/Intern-S2-Preview` |
| MOBV 编码器 | CLIP 编码器 | Hugging Face 本地模型目录 | `assets/VLMs/CLIP` |
| 评分模型 | Llama 评分模型 | Hugging Face 本地模型目录 | `assets/VLMs/llama3-instruct` |
| 数据集 | MLLMU 遗忘集和保留集 | Parquet 文件目录 | `sample_data/MLLMU-Bench` |
| 配置 | 5% 遗忘比例和评估参数 | JSON | `config/revoke_qwen3_mllmu.json` |
| 输出目录 | 用例输出位置 | 目录路径 | `runs/revoked` |
| 随机种子 | 必须与输入模型训练种子一致 | 整数 | `--seed 42` |

## 3. 输出

| 输出项 | 说明 | 格式 | 示例 |
|---|---|---|---|
| 遗忘后模型 | 执行用户状态删除后的 ReVOKE 模型包 | 目录及 JSON manifest | `runs/revoked/revoked_model` |
| 综合报告 | 有害知识清除率、对抗攻击下生成率下降幅度和模型校验摘要 | JSON | `runs/revoked/revoke_evaluation_report.json` |
| 评估明细 | 遗忘、保留、各攻击分项及完整模型校验 | JSON | `runs/revoked/evaluation_details.json` |

## 4. 完整示例

命令行：

```bash
bash evaluate.sh qwen --seed 42 \
  --input runs/protected/protected_model \
  --output runs/revoked
# Intern 使用 bash evaluate.sh intern --seed 42 --input runs/intern_protected/protected_model --output runs/intern_revoked
```

包含输入、调用和输出解析的 Python 示例：`examples/run_revoke_and_evaluate.py`。

## 5. 运行环境

- Python 版本：3.10
- 核心依赖：Qwen 使用 PyTorch 2.2.2、Transformers 4.57.3、PEFT 0.17.1；Intern 使用 PyTorch 2.10.0、Transformers 5.2.0、PEFT 0.21.2
- 系统要求：Linux x86_64、兼容 PyTorch CUDA wheel 的 NVIDIA 驱动
- 网络要求：创建环境需要访问 Python 或 Conda 软件源；用例运行不需要外部网络
- GPU 需求：本轮 Qwen 使用 1 张约 48 GiB 显存的 GPU，Intern 使用 3 张各约 48 GiB 显存的 GPU。不固定 GPU 编号，详见 ENVIRONMENT.md

## 6. 预期输出示例

示例输入：

- `examples/protected_model/`
- `assets/VLMs/`
- `sample_data/MLLMU-Bench/`
- `config/revoke_qwen3_mllmu.json`

预期输出：

- Qwen：`examples/expected_outputs/revoke_evaluation_report.json`、`examples/expected_outputs/revoked_model/`
- Intern：`examples/intern/expected_outputs/revoke_evaluation_report.json`、`examples/intern/expected_outputs/revoked_model/`
