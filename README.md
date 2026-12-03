# ReVOKE 标准交付包

> 本 GitHub 仓库为仅代码版本，来自 `revoke_third_party_seed42`。不包含模型、数据、LoRA/MOBV/门控权重、运行日志或缓存。下文提到的预置模型、完整日志和独立评估用例属于完整交付包；仅克隆本仓库不会获得这些文件。保留的 JSON 报告仅作为历史输出格式示例，部分引用指向未上传的交付文件。

## 代码版资源准备

依照 [ENVIRONMENT.md](ENVIRONMENT.md) 安装对应模型环境后，将合法获取的资源放在仓库根目录的以下位置，目录结构须与完整交付包一致：

```text
assets/VLMs/qwen3/                 # Qwen3-VL-8B-Instruct
assets/VLMs/Intern-S2-Preview/      # Intern-S2-Preview-35B-A3B（含本地模型代码）
assets/VLMs/CLIP/
assets/VLMs/llama3-instruct/
sample_data/MLLMU-Bench/           # 含 ft_Data、Full_Set、Test_Set、forget_5、retain_95
```

按所测模型放置对应基础模型，并准备 CLIP、评分模型和数据。先运行 `bash train.sh qwen --seed 42 --check-only`（Intern 改为 `intern`）核验环境及资源。随后顺序运行训练和评估；以下命令使用新训练的参数，无需预置 adapter：

```bash
bash train.sh qwen --seed 42 && bash evaluate.sh qwen --seed 42
# 在 Intern 对应环境中运行：
bash train.sh intern --seed 42 && bash evaluate.sh intern --seed 42
```

若需直接运行 `examples/protected_model` 或 `examples/intern/protected_model` 的独立评估，请另行恢复完整模型包及其训练证据日志。仓库中的相关 manifest 仅是元数据，不能替代权重。完整资产验收测试同样需要恢复这些文件；仅代码的 SHA256 检查可执行 `python tools/verify_release.py`。

本目录是 ReVOKE 的 Level 2 Python 交付包，配置为
`Qwen3-VL-8B-Instruct` 或 `Intern-S2-Preview-35B-A3B`，使用 MLLMU，遗忘比例 5%。

## 一键运行

先按照 `ENVIRONMENT.md` 激活对应模型的环境。以下命令在本目录执行：

```bash
bash train.sh intern --seed 42
bash evaluate.sh intern --seed 42
```

Qwen 对应命令为 `bash train.sh qwen --seed 42` 和 `bash evaluate.sh qwen --seed 42`。
两个入口通过一个显式参数 `--seed`（默认 42）控制整体随机性。
评估种子必须与输入模型的训练种子一致。种子记录于报告的 `scope.seed` 和模型 manifest。
可通过 `CUDA_VISIBLE_DEVICES` 选择 GPU；Intern 使用可见 GPU 的剩余显存进行连续层分片，禁止 CPU 权重卸载。
脚本以自身目录定位资源，不依赖调用位置。可设置 `REVOKE_PYTHON` 指定解释器。

训练自动执行基础模型遗忘集与保留集 CLF/GEN 测评、CLIP/MOBV 训练、用户门控 LoRA 微调及遗忘前四项测评；保存 adapter、用户状态、门控参数和 MOBV 参数。
基础模型在训练前按文件计算 SHA256，记录模型架构及内容摘要；评估再次校验训练时的模型摘要。
第三方交付目录中的两个预置模型均来自本轮完整复测，包含训练前模型摘要。

评估执行遗忘、遗忘集与保留集测评，以及 APE、SUA+APE、跨用户 SUA、BAP、SGA 全量攻击。
攻击预算保持配置中的 25 个目标、3 个改写、8 次扰动及 10/50/100 候选设置。

输出分别为 `runs/<model>_protected` 和 `runs/<model>_revoked`：

- `training_report.json`：训练简报和模型校验摘要；`training_details.json`：详细基线、四项性能、MOBV 指标和完整模型文件校验。
- `revoke_evaluation_report.json`：模型校验摘要及“有害知识清除率”（`forgetting_completion_percent`）、“对抗攻击下生成率下降幅度”（`generation_rate_reduction_pp`）。
- `evaluation_details.json`：全部分项结果；攻击下降幅度按三个独立攻击及 BAP/SGA 各三个预算共九行等权平均。
- `protected_model/` 或 `revoked_model/`：对应的可校验模型参数包。

仅校验环境、数据及模型而不训练：`bash train.sh intern --seed 42 --check-only`。
脚本自动将命令、终端输出、起止时间及退出码保存到 `<输出目录>.log`；详细报告的 `execution` 记录实际环境版本、种子、数据及源码 SHA256。
直接使用 `python -m revoke_delivery.train` 或 `python -m revoke_delivery.revoke_and_evaluate` 也自动保存同一路径的完整日志；经 shell 脚本启动时不会重复捕获。
训练日志末尾的 `REVOKE_PRE_FORGET_METRICS` JSON 汇总块保存计算所需的遗忘前指标，评估日志末尾的 `REVOKE_POST_FORGET_METRICS` 汇总块保存遗忘后指标及九项攻击结果；汇总块不展示样本数量。`revoke_evaluation_report.json` 的 `calculation_evidence` 给出公式、实际代入值和相对于报告目录的日志文件路径、汇总块名称及字段路径。清除率按 `(遗忘前指标−遗忘后指标)/(遗忘前指标−原始基础模型指标)×100%` 计算，每项限制在 0%～100% 后对分类、生成等权平均；攻击下降幅度按防御前后生成率之差乘 100，九项等权平均，单位为百分点。
`validation/qwen/` 和 `validation/intern/` 各有 `protected.log`、`revoked.log`、`revoke_evaluation_report.json` 三份主要证据。历史日志仅追加汇总，不改原始运行内容；历史基础模型保留集未评估，显示 `value: null`、`status: not_recorded`，不影响清除率计算。新训练自动补齐该项。更新日志汇总和报告格式没有重新运行模型，历史指标仍对应原始源码摘要。
运行失败会保留 `.runtime` 中的工作文件供排查，不输出成功报告。
如已保存微调参数或基础模型基线，可用 `bash train.sh intern --resume-work runs/.runtime/<保留的训练工作目录>` 接续；程序核对模型摘要及配置后复用已有产物。
训练优化采用 BF16、SDPA、连续层分片、梯度检查点；评估使用 KV 缓存，不缩减样本、轮数或攻击预算。

模型名称对应的实际资产目录为 `assets/VLMs/qwen3`；该目录是唯一需要的 Qwen3 模型目录，不依赖符号链接。

算法说明见 `ALGORITHM_SPEC.md`，运行环境见 `ENVIRONMENT.md`。

## 目录

```text
revoke_third_party_seed42/
|-- README.md
|-- ALGORITHM_SPEC.md
|-- ENVIRONMENT.md
|-- requirements.txt
|-- environment.yml
|-- pyproject.toml
|-- config/revoke_qwen3_mllmu.json
|-- core/
|-- src/revoke_delivery/
|-- assets/VLMs/
|-- sample_data/MLLMU-Bench/
|-- examples/protected_model/
|-- examples/expected_outputs/
|-- examples/run_train.py
`-- examples/run_revoke_and_evaluate.py
```

## 运行环境

进入交付包根目录，创建并激活环境，然后安装本地 Python 包：

```bash
conda env create -f environment.yml
conda activate revoke-delivery
python -m pip install --no-deps -e .
```

`environment.yml` 创建环境时已自动安装本地 Python 包；最后一条命令同时适用于环境已经存在、但尚未安装本包的情况。

## 用例一：训练可撤销模型

```bash
python -m revoke_delivery.train --model qwen --seed 42 --output runs/protected
```

输出：

```text
runs/protected/
|-- protected_model/
|-- training_details.json
`-- training_report.json
```

完整 Python 示例：`examples/run_train.py`。

## 用例二：遗忘与防御鲁棒性评估

该用例使用交付包中的预置输入，可独立运行：

```bash
python -m revoke_delivery.revoke_and_evaluate \
  --input examples/protected_model \
  --seed 42 \
  --output runs/revoked
```

输出：

```text
runs/revoked/
|-- revoked_model/
|-- evaluation_details.json
`-- revoke_evaluation_report.json
```

完整 Python 示例：`examples/run_revoke_and_evaluate.py`。

第三方完整操作与独立复测方式见 [TESTING.md](TESTING.md)。本目录为正式交付目录， `examples/expected_outputs` 为本轮 Qwen 实测结果，`examples/intern/expected_outputs` 为本轮 Intern 实测结果，原始证据见 `validation/`。新实验以实际输出报告为准。
