# 冻结复核和复算

从 research/token-repeat 分支的干净工作树执行。使用第十五轮[环境与作者源码](../token-bench/reproduction.md)，包括额外的 SciPy 1.13.1。ROOT 指向已有项目数据根，TRAIN 指向 COCO 的 train2014.zip。不要将原始图像、模型或轨迹置于本仓库内。以下输出目录必须未使用。

```bash
set -e
umask 077
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
S="$ROOT/outputs/visualsteering-v2/stage10"
E="$ROOT/outputs/visualsteering/consistent-evidence/r20261219-01"
O="$ROOT/outputs/visualsteering/token-causal/r20261219-01"
B="$ROOT/outputs/visualsteering/token-bench/r20261219-01"
F="$ROOT/outputs/visualsteering/token-bench/new-repeat"
python -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=0 python -m tokenbench.newpool "$ROOT" "$S" "$E" "$B" "$F" "$TRAIN"
timeout 900 env CUDA_VISIBLE_DEVICES=0 python -m tokenbench.replicate "$ROOT" "$B" "$F"
python -m tokenbench.rescore references "$ROOT" "$S" "$F"
python -m tokenbench.rescore score "$ROOT" "$S" "$F"
python -m tokenbench.rescore check "$ROOT" "$S" "$F"
python -m tokenbench.coverage "$ROOT" "$S" "$O" "$B" "$F"
python scripts/tokenbench/compare.py "$B/aggregate.json" "$F/aggregate.json" "$F"
```

复算已有本机结果只需运行 rescore check，F 指向 r20261221-01。模型运行前核对 HF revision、权重分片、训练图清单、旧词表和视觉得分摘要。新机器浮点实现可能改变视觉得分的逐字节哈希，核对差异前不应将不同运行合并。训练标签由独立评分程序读入，仅访问训练实例与训练描述两个成员。代码在生成与构建参考标注之间没有数据流。

新图命中数为每图生成集合与实例集合交集的大小。幻觉计数按未被参考描述及实例并集支持的每次提及累加。以图为单位重采样，不将不同轮次合并。paired.csv 中前者减后者，比例量以 0 到 1 表示，words 和 tokens 用原单位。未计划子集是剔除旧预处理清单后剩下的 114 张，一并保留原样本结果。equal 的截断长度只由五个主组确定。

补充诊断 class-shifts.json 在生成后比较同一图、同一物体类的幻觉提及次数。turnover.removed 和 added 分别为次数下降和上升的绝对量。class_unmapped 表示该类别没有任何词首映射，not_weak 表示该类别视觉分数未低于 −1，weak_without_id 表示证据弱但描述里从未出现对应 ID，weak_with_id 表示证据弱且出现过相关 ID。出现过与当前提及精确对齐是两种不同判据。该分类只衡量覆盖条件，不将同一图的错误变化直接归因于单个动作。

## 补充消融

原六组的完整回执与分数生成后单独执行。restore 只保留恢复触发，suppress 只允许抑制，sphere 保留两个触发。恢复动作在选定目标后仍使用同一个集合和几何算法。以下对照是在看到部分结果后追加。

```bash
timeout 160 env CUDA_VISIBLE_DEVICES=0 python -m tokenbench.recovery run "$ROOT" "$B" "$F"
python -m tokenbench.recovery score "$ROOT" "$S" "$F"
python -m tokenbench.recovery check "$ROOT" "$S" "$F"
```

## 额外词首诊断

用 python -m tokenbench.prefixcheck "$ROOT" "$S" "$O" "$F" 重算。以第十四轮 631 张拟合图的配对连通分量随机分五折。每次用其余四折按原门槛估计词首类别，先试当前 ID，若拒绝才试前一 ID 和当前 ID。评估单位为单个词首实例，参照值来自拟合档案中单个完整词的 CHAIR 映射，不测视觉存在性或实际生成质量。此诊断产生于观察新图后的假设，未接入任何在线解码器。
