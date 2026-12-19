# 第十五轮复核

只需 NumPy 和 Matplotlib 即可由公开汇总重画图表。若要复算逐图指标或运行模型，需有前序训练图归档、HF 模型与作者代码，详见[前序输入](../token-causal-reproduction.md)。所有运行目录均为私有目录，选择未占用的输出目录。评测器只使用 stage10 记录的训练图标签和固定的 CHAIR 分词文件。

```bash
python scripts/tokenbench/export.py docs/token-bench/aggregate.json /tmp
```

## 训练图实验

Python 3.10、torch 2.1.2、Transformers 4.53.3，沿用项目依赖，另用 SciPy 1.13.1 计算部分特征向量。需从干净的版本树运行。变量 ROOT 为本地数据根。MODEL 位于 ROOT/models/llava-1.5-7b-hf。运行时作者仓库分别放在 ROOT/visualsteering-upstream/Revis 和 ROOT/visualsteering-upstream/HulluEdit。HulluEdit 使用 6bc38b2a89dcae5be5681b949bf2b1272ad291d4，REVIS 使用 75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc。复算只需使用各自目录，不将作者仓库放进 Python 模块路径。以下命令在已激活的项目环境、依赖就绪且数据根 ROOT 已设置时执行。

```bash
set -e
umask 077
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
S="$ROOT/outputs/visualsteering-v2/stage10"
E="$ROOT/outputs/visualsteering/consistent-evidence/r20261219-01"
O="$ROOT/outputs/visualsteering/token-causal/r20261219-01"
B="$ROOT/outputs/visualsteering/token-bench/reproduction"
mkdir "$B"
python -m unittest discover -s tests
python -m tokenbench.fit "$ROOT" "$S" "$E" "$O" "$B"
python -m tokenbench.abstain "$S" "$O" "$B"
for arm in base revis hullu revis31 sphere selective transfer
do
    CUDA_VISIBLE_DEVICES=0 python -m tokenbench.run "$ROOT" "$S" "$O" "$B" "$arm"
done
python -m tokenbench.score "$ROOT" "$S" "$O" "$B"
python -m tokenbench.audit "$ROOT" "$S" "$O" "$B"
python -m tokenbench.budgets "$ROOT" "$S" "$O" "$B"
python scripts/tokenbench/export.py "$B/aggregate.json" "$B"
```

对已有生成归档复核时，可用 Python 调用 tokenbench.score.evaluate(root, stage, old, out, tokenbench.score.ARMS) 返回字典，四个路径参数均为 pathlib.Path。结果与已有 aggregate.json 比较。运行脚本使用排他写入，不会覆盖结果。

## 计量

每张图使用相同的模型、图像内容和 prompt。按图收集幻觉提及数、总提及数、有幻觉的图数、命中实例类别数和总实例类别数，再用全体计数比计算 CHAIRi、CHAIRs 与召回。幻觉判据是未获实例或参考描述并集支持。实例召回按图去重。harmonic 仅供辅助检查，使用上述两个不同统计口径的调和均值，不能当作标准 F1。重采样单位沿用源配对连通分量，固定种子 1219，10,000 次有放回抽样，给出双侧分位区间，未作多重比较校正。

prefix64 是含 EOS 轨迹的前 64 个 ID。equal 截至每图主表五组最短的非 EOS 长度，可能截断单词，依赖已生成结果，只作事后长度诊断。paired.csv 中差值为前者减后者，概率以 0 到 1 表示。aggregate.json 中 changes 是 sphere 相对指定组的差异，hits_gained/lost 按单图命中数的净增减累计。每组运行时包含加载模型，不包含此前视觉读出训练与缓存。selective 复用整批，不能据此比较速度。
