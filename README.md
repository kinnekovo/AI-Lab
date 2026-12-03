# DataProject3：CIFAR-10 图像分类实验

本项目以 CIFAR-10 为数据集，依次研究**数据增强、训练优化、注意力机制、ResNet-18 迁移学习和 Grad-CAM 可解释性**。所有模型按验证集准确率选择最佳权重，测试集只用于最终评估。实验数据、权重和输出图表不包含在仓库中，需按下列命令自行生成。

## 实现内容

| 阶段 | 对照组 | 方法 |
| --- | --- | --- |
| 基础与增强 | A0–A4 | 三层 CNN；无增强、裁剪与翻转、RandomErasing、Mixup、CutMix；另比较固定遮挡鲁棒性 |
| 训练优化 | T0–T7 | Cosine Annealing、Label Smoothing 及基于完整日志的离线 Early Stopping；T4–T7 不重训 |
| 注意力 | M0–M2 | 复用 T3 的 CNN，比较卷积块内 CBAM 与末端 Transformer Encoder |
| 架构与迁移 | R0–R2 | 复用 M2，比较随机初始化 ResNet-18 与 ImageNet 预训练 ResNet-18 |
| 可解释性 | M0/M1/M2/R2 | 对相同测试样本生成真实类别 Grad-CAM，并汇总典型误分类 |

基础 CNN 输入为 `32×32`；ResNet-18 输入为 `128×128`，使用 ImageNet 归一化。R1/R2 都全量训练，仅初始化不同。Grad-CAM 不训练模型。实验配置、逐轮指标、最佳权重、测试指标和图表写入 `outputs/`。

## 项目结构

```text
data-project3/
├── experiments/       # 训练入口、各阶段运行与分析命令
├── checks/            # 合成数据 Smoke Test
├── src/               # 模型、增强、数据划分、训练与评估公共模块
├── tests/             # 单元测试
├── requirements.txt
└── README.md
```

从**项目根目录**执行下面的命令；入口统一为 `python -m experiments.<模块名>`，合成检查为 `python -m checks.<模块名>`。可以通过 `--help` 查看各入口参数。训练脚本拒绝覆盖已有运行目录。

## 环境与检查

建议 Python 3.10+。以下为 Windows PowerShell 命令；Linux/macOS 将解释器路径换成 `.venv/bin/python`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m checks.smoke
```

PyTorch 的 CUDA 安装方式取决于本机驱动与硬件；用 `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 检查。以下示例使用 `--device cuda`，无 GPU 时改为 `cpu`。Windows 数据加载进程有问题时，可给训练命令加 `--num-workers 0`。

## 从头复现全部实验

首次运行使用 `--download` 获取 CIFAR-10。数据存入 `data/`；固定种子 42、训练/验证分层划分 45,000/5,000，训练预算 30 epochs。下面的 A3 是第一阶段根据验证集选出的增强策略，后续 T/M/R 组保持它不变。命令按顺序执行；已完成的组不要重复运行到同一输出目录。

### 1. 数据增强 A0–A4

```powershell
.\.venv\Scripts\python.exe -m experiments.train --augmentation a0 --download --device cuda --output-dir outputs/baseline-gpu
.\.venv\Scripts\python.exe -m experiments.train --augmentation a1 --device cuda
.\.venv\Scripts\python.exe -m experiments.train --augmentation a2 --device cuda
.\.venv\Scripts\python.exe -m experiments.train --augmentation a3 --device cuda
.\.venv\Scripts\python.exe -m experiments.train --augmentation a4 --device cuda
.\.venv\Scripts\python.exe -m experiments.compare_augmentations --device cuda
```

结果见 `outputs/augmentation_comparison/`。Mixup/CutMix 的训练准确率不能与普通硬标签训练准确率直接比较。

### 2. 训练优化 T0–T7

T0 复用 `outputs/a3`，T1–T3 完整训练，T4–T7 只模拟早停；默认 patience=5，另汇总 3/5/8 的结果。

```powershell
.\.venv\Scripts\python.exe -m checks.optimization_smoke
.\.venv\Scripts\python.exe -m experiments.run_optimization --augmentation a3 --t0-dir outputs/a3 --experiment all --device cuda
```

结果见 `outputs/optimization/a3/analysis/`。其中 `validation_comparison.png`、`learning_rate.png` 可直接用于报告；若需早停示意图，在分析完成后运行 `.\.venv\Scripts\python.exe -m experiments.plot_early_stopping`，生成 `early_stopping_figure.png`。离线早停没有独立测试准确率。若使用其他增强策略，需同步替换 `--augmentation` 和 `--t0-dir`。

### 3. 注意力 M0–M2

M0 复用 T3；M1/M2 均使用 T3 的 Mixup、Cosine Annealing、标签平滑及其余训练配置，不启用早停。

```powershell
.\.venv\Scripts\python.exe -m checks.attention_smoke
.\.venv\Scripts\python.exe -m experiments.run_attention --experiment all --output-root outputs/attention-manual
```

结果见 `outputs/attention-manual/analysis/`。默认输出根目录为 `outputs/attention/`；此处显式使用 `attention-manual`，与本项目后续 R0、Grad-CAM 的默认输入路径对应。

### 4. ResNet-18 R0–R2

R0 复用 M2；R1 随机初始化，R2 加载并验证 torchvision 的 ImageNet 预训练权重。R1/R2 的共同学习率为 `3e-4`，均全量训练 30 epochs。

```powershell
.\.venv\Scripts\python.exe -m checks.resnet_smoke
.\.venv\Scripts\python.exe -m experiments.run_resnet --experiment all
```

结果见 `outputs/resnet/analysis/`。首次运行 R2 时可能需要下载 ImageNet 权重；下载或校验失败会报错，不会退回随机初始化。R0 与 ResNet 组的输入尺寸、容量和学习率不同，比较的是整体系统表现。

### 5. Grad-CAM 与误分类

该阶段只读取 M0/M1/M2/R2 的最佳权重和测试集，不重新训练。固定种子挑选四种预测情形，统一以真实类别生成热力图。

```powershell
.\.venv\Scripts\python.exe -m experiments.run_gradcam --device cuda
```

结果见 `outputs/interpretability/`：`gradcam_comparison.png`、`selected_predictions.csv`、`confusion_summary.csv` 与复现配置。热图仅提供关注区域线索，不能用于因果推断。

## 结果与复现约定

- 每组训练保留 `run_config.json`、`data_metadata.json`、`split.npz`、`history.csv`、`best_model.pt` 和 `test_metrics.json`；分析目录保存汇总 CSV 与图。
- 验证集决定模型和最佳 epoch；测试集不参与调参。验证/测试 Loss 使用普通交叉熵。
- `data/`、`outputs/`、虚拟环境和 `outputs.zip` 被 Git 忽略。重新分析已有结果时，请用相应入口的 `--output-dir`、`--output-root` 或 `--analysis-name` 指向新目录，避免覆盖。
