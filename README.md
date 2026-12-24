# 实验四 · Multi30k 德译英

本实验用 PyTorch 实现双层 GRU、带全局注意力的 GRU 和 Transformer，比较它们将德语图像描述翻译成英语时的表现。仓库包含原始数据划分和六组训练好的权重，可以直接评估，也可以重新训练。

## 快速开始

安装 Git LFS 后克隆本分支。六个翻译模型和一个 DeBERTa 权重文件合计约 1.7 GB。已有本地仓库时，在对应分支根目录执行 `git lfs pull` 即可补齐权重。

```bash
git lfs install
git clone --branch data-project4 --single-branch https://github.com/kinnekovo/AI-Lab.git
cd AI-Lab
git lfs pull
```

原实验使用 Python 3.13 和 CUDA 13.0 版 PyTorch。建议在独立环境中安装与本机显卡匹配的 PyTorch，版本见 [requirements.txt](requirements.txt)。以下命令都在仓库根目录运行。

```bash
python -m pip install -r requirements.txt
python code/data.py
python code/check.py
python code/evaluate.py test tf2,4,0.8
```

最后一条命令用调优后的三层 Transformer 翻译 1,000 条测试句。打开 `results/test_tf2_4_0.8.json`，在 `score` 中查看 BLEU 和 ROUGE-L，在 `rows` 中逐句比较德语原文、英语参考译文和模型输出。若要计算这次预测的 BERTScore，继续运行 `python code/semantic.py`。

## 文件结构与功能

```text
AI-Lab/
├── code/                     实验脚本
│   ├── data.py               补齐数据并校验 SHA-256
│   ├── train.py              定义分词、模型结构、训练循环和验证逻辑
│   ├── check.py              检查因果掩码、填充位置、注意力归一化和指标
│   ├── evaluate.py           贪心解码或束搜索，保存预测并计算 BLEU、ROUGE-L
│   ├── semantic.py           对所有测试预测计算 BERTScore
│   └── plots.py              汇总指标、分析句长、计算配对置信区间并绘图
├── data/                     Multi30k 原始德英语句对
│   ├── train.jsonl           训练集，29,000 条
│   ├── val.jsonl             验证集，1,014 条
│   └── test.jsonl            测试集，1,000 条
├── models/
│   ├── sp.model              德英共享的 SentencePiece BPE 分词器
│   ├── sp.vocab              4,096 个子词及其分数
│   └── *.pt                  各次训练中验证集 NLL 最低的模型权重
├── backbone/
│   ├── pytorch_model.bin     仅用于 BERTScore 的 DeBERTa 权重
│   ├── config.json           DeBERTa 网络配置
│   ├── tokenizer_config.json 分词器配置
│   ├── vocab.json            DeBERTa 词表
│   └── merges.txt            分词合并规则
├── results/                  已含六份训练记录，评估和绘图结果也写入此处
├── .gitattributes            Git LFS 跟踪规则及文件换行设置
├── .gitignore                排除本地依赖、缓存、日志和压缩包
├── requirements.txt          Python 依赖版本
└── README.md                 使用说明
```

**权重和训练记录需要配套使用。** 例如，`evaluate.py` 先读取 [results/tf2.json](results/tf2.json) 确定架构，再加载 `models/tf2.pt`。单独复制权重时，请同时保留对应的 JSON 和训练时使用的 `models/sp.model`。

| 运行名 | 编码器与解码器 | 轮数 | 峰值学习率 | Dropout |
| --- | --- | ---: | ---: | ---: |
| `gru` | 双层单向 GRU | 20 | 0.002 | 0.20 |
| `att` | 双层 GRU + 全局注意力 | 20 | 0.002 | 0.20 |
| `att2` | 双层 GRU + 全局注意力 | 32 | 0.002 | 0.25 |
| `tf` | Transformer 各 3 层 | 20 | 0.002 | 0.20 |
| `tf2` | Transformer 各 3 层 | 32 | 0.0015 | 0.25 |
| `tf4` | Transformer 各 4 层 | 20 | 0.002 | 0.20 |

## 实验流程

```mermaid
flowchart LR
    D["Multi30k"] --> T["train.py 训练与验证"]
    T --> M["分词器、权重与训练记录"]
    M --> E["evaluate.py 解码"]
    D --> E
    E --> P["预测与词面指标"]
    P --> S["semantic.py 语义评估"]
    B["DeBERTa"] --> S
    S --> G["plots.py 汇总与绘图"]
    P --> G
    M --> G
```

### 可选步骤：重新训练

使用仓库权重时直接跳到下一节。重新训练会覆盖同名权重和训练记录，建议在单独的工作目录运行。`data.py` 只下载缺失的 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 文件，支持通过 `HF_ENDPOINT` 指定下载地址。若没有 `sp.model`，训练脚本只用训练集学习共享词表。

```bash
python code/data.py
python code/train.py
python code/train.py tf,32,0.0015,0.25,tf2 att,32,0.002,0.25,att2
python code/train.py tf4,20,0.002,0.2,tf4
python code/check.py
```

无参数的 `train.py` 依次训练 `gru`、`att` 和 `tf`。自定义参数按 `架构,轮数,峰值学习率,dropout,运行名` 排列。随机种子为 42，GPU 计算可能产生微小波动。训练损失使用标签平滑，验证负对数似然（NLL）不平滑，耗时仅统计训练循环。

### 完整评估与绘图

`evaluate.py` 的第一个参数指定数据划分，后面每组参数依次为 `运行名,束宽,长度惩罚指数`。束宽为 1 时使用贪心解码，每句最多生成 52 个子词。

```bash
python code/evaluate.py val gru,1,0 gru,4,0.8 att,1,0 att,4,0.8 tf,1,0 tf,4,0.8
python code/evaluate.py val tf4,1,0 tf4,4,0.8 tf2,4,0.8 att2,4,0.8
python code/evaluate.py test gru,4,0.8 att,4,0.8 tf,4,0.8 tf4,4,0.8 att2,4,0.8 tf2,4,0.8
python code/semantic.py
python code/plots.py
```

`plots.py` 会比较多个模型，单跑快速示例后请先补齐上面的预测。以下文件由脚本在 `results/` 中生成。

| 输出文件 | 用途 |
| --- | --- |
| `val_*.json`、`test_*.json` | 查看解码参数、耗时、指标和逐句译文 |
| `bert.json` | 查看各组测试预测的逐句 F1 和平均 F1 |
| `training.csv`、`training.png` | 比较参数量、最佳轮次、损失、梯度范数和训练耗时 |
| `metrics.csv`、`translations.csv` | 对比各组指标和同一测试句的不同译文 |
| `by_length.csv`、`paired_bleu4.csv` | 按德语句长分组，查看模型间 BLEU-4 差值的 95% 配对置信区间 |
| `attention.png` | 查看注意力 GRU 在首条测试句上的子词对齐 |

### 评估口径

| 工具 | 计算方式 |
| --- | --- |
| SacreBLEU | 区分大小写的 13a 分词，计算语料级累积 BLEU-1、BLEU-2 和 BLEU-4，使用百分制 |
| 自实现 ROUGE-L | 同样使用 13a 分词，逐句计算最长公共子序列 F1 后取平均，使用百分制 |
| BERTScore | 使用 [microsoft/deberta-large-mnli](https://huggingface.co/microsoft/deberta-large-mnli) 默认层和参数，报告未乘 100 的平均 F1 |
| NumPy | 对相同句对进行 2,000 次配对重采样，区间仅反映测试集抽样波动 |

若权重只有几百字节，请先执行 `git lfs pull` 获取实际文件。`semantic.py` 会校验本地 DeBERTa 权重的 SHA-256，缺少该文件时会尝试从 Hugging Face 加载。

## 参考文献

- [GRU · Learning Phrase Representations using RNN Encoder–Decoder](https://arxiv.org/abs/1406.1078)
- [全局注意力 · Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)
- [Transformer · Attention Is All You Need](https://arxiv.org/abs/1706.03762)
