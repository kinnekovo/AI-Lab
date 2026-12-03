# 作业三：CIFAR-10 图像分类基础实验

本项目实现作业基础要求：独立划分训练/验证集，训练 CNN，用最佳验证集模型评估测试集，并输出曲线、混淆矩阵、各类准确率和误分类样本。另提供 A0-A4 数据增强对照；模型结构、训练超参数和验证/测试预处理保持一致。

## 结构

```text
data-project3/
├── train.py                 # 单次实验入口；训练、选择最佳轮次、最终测试
├── compare_augmentations.py # A0-A4 统一比较与固定遮挡评估
├── run_optimization.py     # T0-T7 统一入口，复用 train.py
├── analyze_optimization.py # 离线早停与紧凑汇总图表
├── optimization_smoke.py  # 合成样本优化策略检查
├── run_attention.py        # M0 复用 T3、M1/M2 顺序训练
├── analyze_attention.py    # 注意力结构结果及复杂度汇总
├── attention_smoke.py      # 注意力模型 GPU 合成样本检查
├── run_resnet.py           # R0 复用 M2、R1/R2 顺序训练
├── analyze_resnet.py       # ResNet 与迁移学习汇总
├── resnet_smoke.py         # ResNet 合成样本训练检查
├── src/
│   ├── config.py           # 实验配置
│   ├── data.py             # 分层划分、训练集统计量、DataLoader
│   ├── augment.py          # A0-A4 训练增强与混合标签
│   ├── optimization.py     # T 实验定义和离线早停规则
│   ├── complexity.py       # 统一口径的参数与近似 FLOPs 统计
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

后续模型可加入 `MODEL_REGISTRY`；数据增强策略集中在 `src/augment.py`。训练循环、划分和评估入口可继续复用。训练脚本拒绝覆盖已有运行目录。

## 运行

建议 Python 3.10+。当前项目内已创建 `.venv` 并安装依赖，在本目录运行：

```powershell
.venv\Scripts\python.exe train.py --download
```

在其他机器上可先用 `python -m venv .venv` 创建环境，再用 `.venv\Scripts\python.exe -m pip install -r requirements.txt` 安装依赖；Linux/macOS 将解释器路径改为 `.venv/bin/python`。

`--download` 仅在首次获取 CIFAR-10 时需要。默认使用可用的 CUDA，否则使用 CPU。数据放在 `data/`，结果放在 `outputs/baseline/`；两者已被 `.gitignore` 排除。

当前项目虚拟环境已经安装 CUDA 版 PyTorch。运行 `.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 应输出 `True`；CPU 环境仍可运行，速度可能明显更慢。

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

## A0-A4 数据增强对照

沿用已启动的 `outputs/baseline-gpu` 作为 A0。请先确认它完成 30 轮并生成 `test_metrics.json`。A1-A4 使用相同随机种子、45,000/5,000 划分、训练集归一化统计量、CNN、batch size 128、AdamW、学习率 0.001、权重衰减 0.0001、30 轮及按最佳验证准确率选权重。各组独立运行，不覆盖 A0。

| 组别 | 训练数据策略 |
| --- | --- |
| A0 | 无增强，已有 GPU baseline |
| A1 | `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)` |
| A2 | A1 + `RandomErasing(p=0.5, scale=(0.02, 0.20), value=0)` |
| A3 | A1 + 每批次 Mixup，`alpha=0.2` |
| A4 | A1 + 每批次 CutMix，`alpha=1.0`，按实际贴入面积混合标签 |

在本目录顺序运行：

```powershell
.\.venv\Scripts\python.exe train.py --augmentation a1 --device cuda
.\.venv\Scripts\python.exe train.py --augmentation a2 --device cuda
.\.venv\Scripts\python.exe train.py --augmentation a3 --device cuda
.\.venv\Scripts\python.exe train.py --augmentation a4 --device cuda
.\.venv\Scripts\python.exe compare_augmentations.py --device cuda
```

每组默认写入 `outputs/a1` 至 `outputs/a4`。A3/A4 的 `history.csv` 中 `train_accuracy` 留空：混合标签训练准确率不可与 A0-A2 的普通训练准确率等同。比较脚本在五组均完成后运行，检查配置、划分及归一化一致性，并在同一批无增强的 5,000 张训练图像上计算准确率，与最佳验证准确率形成过拟合差距。它还在同一批测试图像的相同位置施加固定 `10×10` 遮挡，输出干净/遮挡准确率、下降百分点、验证收敛曲线与汇总表到 `outputs/augmentation_comparison/`。测试集结果仅用于最终比较，不参与模型选择。

比较脚本使用的训练探针每类 500 张、随机种子 1001；遮挡位置种子 2026。`comparison.csv` 中 `first_epoch_val_80` 为空表示未达到 80% 验证准确率；`gain_vs_a0_pp` 和 `gain_vs_a1_pp` 的单位是百分点。若 Windows 数据加载子进程出现错误，训练和比较命令均可附加 `--num-workers 0`。

## 第二阶段：训练优化 T0-T7

第一阶段全部完成后，**仅根据验证集结果**选择一个增强策略，并把该策略已完成的目录作为 T0。T1 只加入 Cosine Annealing，T2 只加入 Label Smoothing，T3 同时加入两者；三组均使用同一增强策略，完整训练 30 轮。T4-T7 分别读取 T0-T3 的逐轮日志，离线模拟 Early Stopping，**不重新训练，也没有可测的测试准确率**。

默认调度参数为 `T_max=30, eta_min=1e-5`；Label Smoothing 通常为 `0.1`，如果选用 A3 Mixup 或 A4 CutMix，统一入口默认使用 `0.05`。早停监控验证准确率，默认 `patience=5, min_delta=0`。训练模型始终按实际 30 轮中的最高验证准确率选权重；验证和测试损失始终使用普通交叉熵。可通过 `--smoothing-epsilon`、`--t-max`、`--eta-min`、`--patience`、`--min-delta` 自定义参数。

以下以选中 **A2** 为例；运行前将 `$strategy` 改为最终选中的 `a0` 至 `a4`。如果选 `a0`，把 `$t0` 指向 `outputs/baseline-gpu`；其余策略指向对应的 `outputs/a1` 至 `outputs/a4`。统一入口先核对 T0 是否完成及增强策略、设备和训练配置，再顺序运行 T1-T3，最后自动生成 T4-T7 离线分析：

```powershell
$strategy = 'a2'
$t0 = "outputs/$strategy"
.\.venv\Scripts\python.exe run_optimization.py --augmentation $strategy --t0-dir $t0 --experiment all --device cuda
```

也可用 `--experiment t1`、`t2` 或 `t3` 逐组训练；全部完成后单独运行分析：

```powershell
.\.venv\Scripts\python.exe analyze_optimization.py --augmentation $strategy --t0-dir $t0 --patience 5 --min-delta 0
```

`--experiment t0` 只核对并复用第一阶段结果；`t4` 至 `t7` 只触发离线分析。若需要以其他 patience 为 T4-T7 主表口径，可用 `analyze_optimization.py --analysis-name analysis_p3 --patience 3` 创建另一个分析目录，不覆盖原报告。无论主表选择何值，`early_stopping_analysis.csv` 都包含 patience 3、5、8 的模拟结果。

每组新训练写入 `outputs/optimization/<策略>/t1` 至 `t3`，包含配置、逐轮验证指标、实际使用的学习率、每轮耗时、最佳权重和真实测试结果。紧凑的汇总文件写入 `outputs/optimization/<策略>/analysis/`：`optimization_comparison.csv`、`early_stopping_analysis.csv`、验证 Loss/Accuracy 组合图及学习率曲线。T4-T7 的 `test_accuracy` 留空；若某个历史 T0 没有每轮耗时，节省时间也留空，绝不据此虚构数值。已有第一阶段目录不会被修改或覆盖。

报告可使用 `outputs/optimization/a3/analysis/early_stopping_figure.png` 展示 T3 的早停代价；它由 `python plot_early_stopping.py` 从完整训练日志及离线模拟 CSV 生成，已存在时脚本拒绝覆盖。图中 patience=3 于第 16 轮模拟停止，节省 14 轮，但停止前最佳验证准确率 88.24% 低于完整训练的 91.20%；patience=5 则未提前停止。图中的早停结果没有独立测试准确率。

## 第三阶段：CBAM 与 Transformer 注意力机制

M0 直接复用 `outputs/optimization/a3/t3`，不训练；M1 为原 CNN 三个卷积块各自在第二次 ReLU 与 MaxPool 之间加入 CBAM，通道缩减比 16、空间卷积核 7；M2 保留原三个卷积块，在 `256×4×4` 特征图之后加入可学习位置编码和单层 Transformer Encoder（16 个 256 维 token、4 头、FFN 512、dropout 0.1），最后对 token 取均值并接线性分类层。

M1/M2 的 Mixup、Cosine Annealing、标签平滑 0.05、30 轮、数据划分、种子及其余训练配置都由已完成的 T3 读取。脚本拒绝覆盖已有运行目录；每组仍按最高验证准确率保存权重，测试集不参与调参。三个模型都提供 `gradcam_target_layer` 属性，指向最后一个卷积块的第二个卷积层，供后续可解释性实验复用。

在本目录运行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe attention_smoke.py
.\.venv\Scripts\python.exe run_attention.py --experiment all --output-root outputs/attention-manual
```

也可用 `--experiment m1` 或 `m2` 分别训练，之后运行 `.\.venv\Scripts\python.exe analyze_attention.py --output-root outputs/attention-manual` 汇总。M0 不复制、不改写；M1/M2 分别输出至 `outputs/attention-manual/m1`、`outputs/attention-manual/m2`，汇总表和三张紧凑图输出至 `outputs/attention-manual/analysis`。`attention_comparison.csv` 包含最佳验证准确率、测试准确率与普通交叉熵 Loss、可训练参数、近似前向 FLOPs、逐轮耗时之和及相对 M0 的变化。

当前工作区的 `outputs/attention/m1` 保留了中断训练的前 7 轮，不能直接用默认目录重跑。完整重新训练请添加 `--output-root outputs/attention-manual`；M1、M2 和汇总均会写入该新目录。当前 checkpoint 只保存最佳模型权重，没有优化器与调度器状态，因此不能严格续训。

FLOPs 口径：单张 `3×32×32` 图像、前向传播，乘法加法各算 1 FLOP；统计卷积、线性层及 Transformer 的 QKV/输出投影和 QK/AV 矩阵乘法。不计池化、归一化、激活、softmax、位置编码加法、注意力门控及反向传播。它是可复核的近似运算量，不等于实际训练速度；三个模型使用完全相同的统计口径。训练耗时取 `history.csv` 中 30 个 `epoch_seconds` 之和，不含数据加载前处理、最终测试和绘图。

## 第四阶段：ResNet-18 与预训练迁移学习

R0 直接复用 `outputs/attention-manual/m2` 的 CNN + Transformer，不复制、不重训。R1/R2 都使用 torchvision ResNet-18，分类头为 `Linear(512,10)`，全量训练不冻结骨干；R1 `weights=None`，R2 `ResNet18_Weights.DEFAULT`。R2 在训练前对加载后的骨干首层与预训练权重进行一致性核对，网络下载或校验失败会直接报错，绝不退回随机初始化。配置保存权重来源、核对标记和初始化后首层权重的 SHA-256。

R1/R2 使用相同的原训练/验证划分、种子、batch size 128、30 轮预算、Mixup、标签平滑 0.05、AdamW、权重衰减 1e-4、Cosine Annealing (`T_max=30, eta_min=1e-5`)；输入为将 CIFAR-10 的 `32×32` 图像放大到 `128×128`，并使用 ImageNet mean/std 归一化。训练增强先在原始 32×32 图像上做裁剪/翻转，再缩放至 128×128；验证和测试仅缩放及归一化。统一学习率固定为 `3e-4`：相对于从零训练的 T3 学习率 `1e-3` 更温和，以降低全量微调预训练权重的风险，同时保持随机初始化 R1 有可用的更新幅度；此处不进行超参数搜索。R1/R2 只改变权重初始化。

M2/R0 仍使用 32×32 与 CIFAR 训练集统计量，学习率也不同，因此 R0 vs R1 是完整系统的性能比较，不能孤立归因于架构。`128×128` 放大不增加原图信息。报告中必须说明这些限制。

运行前先验证代码：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe resnet_smoke.py
```

本阶段只完成代码与检查，正式训练由你执行：

```powershell
.\.venv\Scripts\python.exe run_resnet.py --experiment all
```

该入口读取并核对 R0，依次运行 R1、R2，随后自动生成 `outputs/resnet/analysis/` 中的综合 CSV、验证 Loss/Accuracy 组合图、类别准确率图与三模型混淆矩阵。单独运行可选 `--experiment r1` 或 `r2`；两组都完成后使用 `.\.venv\Scripts\python.exe analyze_resnet.py` 汇总。结果分别保存在 `outputs/resnet/r1`、`outputs/resnet/r2`，不会覆盖已有阶段数据。若 R2 首次下载失败，修复网络后单独执行 `--experiment r2`，无需重跑已完成的 R1。

FLOPs 与前一阶段使用相同的卷积/线性/注意力矩阵乘法统计口径，但分别按 R0 的 `32×32` 和 R1/R2 的 `128×128` 计算单图前向运算；不计池化、归一化、激活、残差加法及反向传播，不能直接用 FLOPs 预测训练耗时。每个模型都通过 `gradcam_target_layer` 提供最后一层卷积作为后续 Grad-CAM 的入口。

## 第五阶段：Grad-CAM 与误分类分析

复用已完成的 M0（`outputs/optimization/a3/t3`）、M1/M2（`outputs/attention-manual/`）和预训练 R2（`outputs/resnet/r2`）最佳权重，无需训练。程序先在原测试集上重新预测全部 10,000 张图，并将各模型混淆矩阵与保存的测试结果逐项核对。随后用种子 2026，在四种预测条件中各随机选一张；“四组均错”优先从真实类别为猫或狗的候选中选取。样本选择不参考热力图。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_gradcam.py --device cuda
```

输出至新的 `outputs/interpretability/`：`gradcam_comparison.png`（4 行 × 5 列）、`selected_predictions.csv`、`confusion_summary.csv`、`analysis_config.json` 和 `analysis.md`。脚本拒绝覆盖非空输出目录；再次运行时请用 `--output-dir` 指定新目录。可调整 `--seed`、`--data-dir`、`--batch-size` 和 `--device`。`analysis_config.json` 记录四张图的测试集原始索引、候选数量、权重位置与预处理。

三种 CNN 的 Grad-CAM 目标层均为最后一个卷积块的第二个卷积层：它保留空间信息，且输出继续进入 GAP、CBAM 或 Transformer。R2 选最后一个 ResNet 残差块的第一个卷积层：它仍接近分类头，且避免最后一个卷积层在部分真实类别上产生全零 CAM。全部热力图以**真实类别**为反传目标，而标题显示模型预测类别及其 softmax 置信度；颜色映射固定为 `turbo`，透明度 0.42，展示图统一 128×128。M0/M1/M2 仍用 32×32 与 CIFAR 训练集归一化，R2 仍用 128×128 与 ImageNet 归一化。Grad-CAM 只提示哪些位置对目标类别得分有贡献，不能据此推断因果关系，也不代表不同架构的热力图数值可直接定量比较。
