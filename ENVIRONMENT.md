# 运行环境

## 环境级别

Level 2。算法使用 PyTorch 官方 wheel，不包含自定义 CUDA 算子或需要本地编译的扩展。

## 系统要求

- Linux x86_64
- Python 3.10
- 兼容所选模型环境中 PyTorch CUDA wheel 的 NVIDIA 驱动
- 本轮验证配置：Qwen 使用 1 张约 48 GiB 显存的 NVIDIA GPU；Intern 使用 3 张各约 48 GiB 显存的 NVIDIA GPU。请按该配置准备足够的空闲显存；GPU 编号自行选择
- 输出目录所在文件系统的可用空间不低于 20 GiB

## Qwen 核心依赖

- PyTorch 2.2.2
- Transformers 4.57.3
- PEFT 0.17.1
- Datasets 4.4.1
- Evaluate 0.4.0

完整依赖及版本见 `requirements.txt`。

## 环境创建

### Intern 环境

Intern 使用 Transformers 5.2.0、PyTorch 2.10.0、PEFT 0.21.2；与下方原有 Qwen 环境分开创建：

```bash
conda create -n revoke-intern python=3.10 pip -y
conda activate revoke-intern
python -m pip install -r requirements-intern.txt
python -m pip install --no-deps -e .
```

需要兼容 PyTorch CUDA wheel 的驱动。Intern BF16 权重约 66 GiB，此外需要激活、优化器、CLIP 与评分模型显存；本轮使用 3 张约 48 GiB 的 GPU，每卡预留 12 GiB（运行前设置 `REVOKE_GPU_RESERVE_GIB=12`），不进行 CPU 权重卸载。
模型位于真实目录 `assets/VLMs/Intern-S2-Preview`，包含远程模型代码的本地副本，不使用符号链接。

### Qwen 环境

进入交付包根目录执行：

```bash
conda env create -f environment.yml
conda activate revoke-delivery
python -m pip install --no-deps -e .
```

`environment.yml` 创建环境时已自动安装本地 Python 包；最后一条命令用于确认当前环境已安装该包，不重新安装依赖。

## 网络要求

- 创建环境需要访问 Python 或 Conda 软件源。
- 模型和数据从交付目录加载，不需要在线下载。
- ROUGE 指标脚本从交付目录加载，不需要在线下载。

程序使用运行环境当前可见的 GPU，不指定 GPU 编号。
