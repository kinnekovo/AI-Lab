# Multi30k 德译英复现步骤

在项目根目录运行。使用 Python 3.13、支持本机显卡的 PyTorch（本次为 CUDA 13.0）和 requirements.txt 中的版本。已有本地依赖时，PowerShell 可先执行以下两行，临时调用已有解释器，不需要重新安装。

```powershell
$env:PYTHONPATH = (Join-Path $PWD deps)
$env:MPLCONFIGDIR = (Join-Path $PWD .mpl)
```

本机可将以下命令中的 python 换成 `..\data-project3\.venv\Scripts\python.exe`。若在新环境复现，请先安装适配显卡的 torch，再执行 `python -m pip install -r requirements.txt`。建议在新目录复现，同名运行会覆盖对应权重和输出。

```text
python code/data.py
python code/train.py
python code/train.py tf,32,0.0015,0.25,tf2 att,32,0.002,0.25,att2
python code/train.py tf4,20,0.002,0.2,tf4
python code/check.py
python code/evaluate.py val gru,1,0 gru,4,0.8 att,1,0 att,4,0.8 tf,1,0 tf,4,0.8
python code/evaluate.py val tf4,1,0 tf4,4,0.8 tf2,4,0.8 att2,4,0.8
python code/evaluate.py test gru,4,0.8 att,4,0.8 tf,4,0.8 tf4,4,0.8 att2,4,0.8 tf2,4,0.8
python code/semantic.py
python code/plots.py
```

- data.py 从 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 获取原始划分，支持 HF_ENDPOINT。首次训练在训练集上学习共享 BPE。随机种子 42，GPU 运算可能有微小波动。
- 训练参数依次是架构、轮数、峰值学习率、dropout、运行名。gru 为双层单向 GRU，att 增加全局注意力，tf 和 tf4 分别为三层和四层编码器及同深度解码器，底层使用 PyTorch 缩放点积算子。验证 NLL 最低的权重保存在 models。秒数只计训练循环。训练损失使用标签平滑，验证 NLL 不平滑。
- 解码参数依次是运行名、束宽、长度惩罚指数。限制生成 52 个子词。结果使用区分大小写的 13a 分词，BLEU 为语料级累积得分，ROUGE-L 为逐句 F1 均值，两者均乘 100。BERTScore 使用 [DeBERTa](https://huggingface.co/microsoft/deberta-large-mnli) 默认层及默认参数，取平均 F1，保留 0–1 标度。可自动下载或从 backbone 加载校验后的原版 bin 权重、config.json、vocab.json、merges.txt 和 tokenizer_config.json。
- results 中的训练 JSON 和预测 JSON 用于生成 CSV 和 PNG。配对区间以句对为单位，重采样 2000 次，仅反映测试集抽样波动。提交代码时排除 data、models、backbone、deps 和缓存。
- 架构参考 [GRU](https://arxiv.org/abs/1406.1078)、[全局注意力](https://arxiv.org/abs/1508.04025)、[Transformer](https://arxiv.org/abs/1706.03762)。
