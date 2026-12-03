# 作业三：CIFAR-10 图像分类基础实验

本项目实现作业基础要求：独立划分训练/验证集，训练 CNN，用最佳验证集模型评估测试集，并输出曲线、混淆矩阵、各类准确率和误分类样本。当前没有数据增强、注意力、预训练或学习率调度等加分实验。

## 结构

```text
data-project3/
├── train.py                 # 单次实验入口；训练、选择最佳轮次、最终测试
├── src/
│   ├── config.py           # 实验配置
│   ├── data.py             # 分层划分、训练集统计量、DataLoader
│   ├── split.py            # 不依赖 PyTorch 的可复用划分与统计
│   ├── model.py            # 基础 CNN 与模型注册表
│   ├── engine.py           # 通用训练/验证循环
│   ├── evaluate.py         # 测试指标与误分类样本
│   └── plots.py            # 曲线、混淆矩阵、样本图
├── requirements.txt
├── smoke.py                # 合成小批量模型与训练循环检查
├── tests/                  # 数据划分测试
└── README.md
```

后续模型可加入 `MODEL_REGISTRY`；数据增强可在 `data.py` 的训练变换处加入。训练循环、划分和评估入口可继续复用。请为每组实验指定不同的 `--output-dir`，避免覆盖结果。

## 运行

建议 Python 3.10+。当前项目内已创建 `.venv` 并安装依赖，在本目录运行：

```powershell
.venv\Scripts\python.exe train.py --download
```

在其他机器上可先用 `python -m venv .venv` 创建环境，再用 `.venv\Scripts\python.exe -m pip install -r requirements.txt` 安装依赖；Linux/macOS 将解释器路径改为 `.venv/bin/python`。

`--download` 仅在首次获取 CIFAR-10 时需要。默认使用可用的 CUDA，否则使用 CPU。数据放在 `data/`，结果放在 `outputs/baseline/`；两者已被 `.gitignore` 排除。

本机当前安装的 PyTorch 为 CPU 版，`torch.cuda.is_available()` 返回 `False`。需要 GPU 训练时，请在项目虚拟环境中安装与本机驱动兼容的 CUDA 版 PyTorch，再运行上述命令；脚本会自动选择 CUDA。CPU 上完整训练可能明显更慢。

正式训练前的检查：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe smoke.py
```

这两项不使用 CIFAR-10 测试集。若 Windows 的 DataLoader 子进程启动异常，可为正式训练指定 `--num-workers 0`。

正式实验固定默认设置：按类别划出 500 张验证图像，共 45,000/5,000；种子 42；batch size 128；AdamW，学习率 0.001、权重衰减 0.0001；最多 30 轮，选验证准确率最高的权重。测试集不参与训练和选轮次。可通过 `python train.py --help` 查看全部参数。

## 输出与报告取材

`outputs/baseline/` 中包括：

- `run_config.json`、`data_metadata.json`、`split.npz`：配置、归一化统计量、可复用划分；
- `history.csv`、`training_curves.png`：逐轮训练与验证指标；
- `best_model.pt`：最佳验证轮次的模型权重与配置；
- `test_metrics.json`：总体和各类准确率、混淆矩阵；
- `confusion_matrix.csv`、`confusion_matrix.png`：原始计数与图；
- `misclassified.csv`、`misclassified.png`：误分类样本清单与图。

报告应说明模型结构、数据划分、预处理、训练参数、最佳轮次和测试准确率，并分析曲线、混淆矩阵及典型误分类。`misclassified.csv` 中的置信度是预测类别的 softmax 值，不应解释为模型判断必然正确的概率。
