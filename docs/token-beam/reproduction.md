# 第十七轮复算说明

## 数据和软件

从一棵干净的研究树运行。代码沿用此前目录、摘要和环境，依赖第十轮评分元数据、第十一轮已训练的视觉读出、第十四轮拟合 token 和第十五轮词首表。仓库没有保存私有缓存、权重或逐图生成。这里提供的是同环境复算流程，公开汇总可直接检查结果。

- Python 3.10.8、torch 2.1.2+cu121、transformers 4.53.3、numpy 1.26.4、scipy 1.13.1、nltk 3.9.2。LLaVA-1.5-7B HF 权重版本为 b234b804b114d9e37bb655e11cbbb5f5e971b7a9。用于视觉读出的模型和拟合见[第十一轮](../view-consistency/README.md)。
- [HulluEdit 6bc38b2](https://github.com/VioAgnes/HulluEdit/tree/6bc38b2a89dcae5be5681b949bf2b1272ad291d4) 和 [REVIS 75f4d29](https://github.com/antgroup/Revis/tree/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc) 位于数据根目录下的 visualsteering-upstream。采样表摘要 f71ac5c59c7a9002e5cb0a538a047abc41296e6dff81b6fb060db199c6bdaf4a。摘要基于 JSON 文件字节。
- 指定一个全新的输出目录 D。BASE 指向拥有模型、上游源码和 outputs 的本地根。ARCHIVE 指向包含 val2014 目录的 COCO 图像 ZIP。先导门槛未通过时禁止进入 extension。图像、激活、生成和评测各自分开留存。主实验运行用 01f5d80 的冻结规则，先导原模型和 REVIS 在缓存加速前运行，先导另四组 d640cd0，后 400 张 e5230b0。以下命令为当前统一接口，首批也会按缓存核验结果选择路径。

```bash
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export S="$BASE/outputs/visualsteering-v2/stage10"
export E="$BASE/outputs/visualsteering/consistent-evidence/r20261219-01"
export O="$BASE/outputs/visualsteering/token-causal/r20261219-01"
export B="$BASE/outputs/visualsteering/token-bench/r20261219-01"
export PYTHONPATH="$PWD/scripts:$B/lib"
export BASE ARCHIVE D
export CUDA_VISIBLE_DEVICES=""
python -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=0 python -m tokenbeam.panel "$BASE" "$S" "$E" "$O" "$B" "$D" "$ARCHIVE" pilot
CUDA_VISIBLE_DEVICES=0 python -m tokenbeam.run "$BASE" "$D" pilot base revis revis31 tilt direct sphere hullu
python -m tokenbeam.gate "$BASE" "$S" "$D"
python -m tokenbeam.panel "$BASE" "$S" "$E" "$O" "$B" "$D" "$ARCHIVE" extension
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
from pathlib import Path
from tokencausal.screen import encode
import os
work = Path(os.environ["D"])/"extension"
encode(Path(os.environ["BASE"]),work,Path(os.environ["E"]),work)
PY
timeout 3600 env CUDA_VISIBLE_DEVICES=0 python -m tokenbeam.run "$BASE" "$D" extension base tilt direct sphere revis revis31 hullu
for phase in pilot remaining combined
do
  python -m tokenbeam.score "$BASE" "$S" "$D" "$phase" score
  python -m tokenbeam.audit "$BASE" "$S" "$D" "$phase"
  python -m tokenbeam.score "$BASE" "$S" "$D" "$phase" check
done
timeout 480 env CUDA_VISIBLE_DEVICES=0 python -m tokenbeam.run "$BASE" "$D" pilot no_context no_boost no_penalty shift_image
for phase in retention components
do
  python -m tokenbeam.components "$BASE" "$S" "$D" "$phase" score
  python -m tokenbeam.components "$BASE" "$S" "$D" "$phase" check
done
```

## 第二评分器

[HulluEdit 包装脚本](https://github.com/VioAgnes/HulluEdit/blob/6bc38b2a89dcae5be5681b949bf2b1272ad291d4/hulluedit/eval/eval_chair.py) 要求额外提供 chair.py。使用 [DeCo c1a9129](https://github.com/zjunlp/Deco/blob/c1a9129f43de016fb60d14619d98301b0426f961/chair.py)，只将该文件放在 D/external。用 [NLTK 数据库](https://github.com/nltk/nltk_data/tree/gh-pages/packages) 的 corpora/wordnet.zip 和 taggers/averaged_perceptron_tagger_eng.zip，在 D/external/verified 下保持包的相对路径，解开 tagger 到相邻同名目录。脚本检查文件摘要、tagger 全部 JSON、词典和 punkt 数据。先构造包含所有入选图完整标注的临时 COCO 目录，未入选的图不参与任何字典项。通过作者的 load_chair_class 和 build_chair_evaluator 构造一次评测器，在各组调用原始 compute_chair。每个输出的逐图词数再汇总，与原函数四项值逐项校验。临时目录随进程关闭清理。

```bash
python -m tokenbeam.deco "$BASE" "$S" "$D" pilot score
python -m tokenbeam.deco "$BASE" "$S" "$D" combined score
python -m tokenbeam.deco "$BASE" "$S" "$D" combined check
```

## 汇总字段

- results.json 为 REVIS 词法解析器下的结果。实例类别召回只使用实例，而允许的对象集合为实例与参考描述之并。DeCo 的 Recall 分母为并集，两者不可混列。DeCo 的 Len 字段按原实现为平均词数的百分之一。主表长度为去 EOS 后 token 数。
- paired 用种子 1219 做 10,000 次逐图配对自举，重复图按抽样次数加权，再求整体比值。delta 和 ci95 为比例差，乘以 100 得百分点。区间为逐比较百分位区间，未校正多重比较或先导选择。remaining 单列扩跑组。每个 phase 的 runs 里 peak 是进程截至该组结束的峰值。
- audit.json 逐图取两条输出中较短的非 EOS 长度并重新评分。removed、added 为按图和幻觉类别计的多重集差。results 的 hits_gained、hits_lost 为同图命中数量的净差分解。请用 retention.json 检查逐类别真实得失，后者会保留同图等量替换。所有差值均为左减右。

## 错误归因和后续训练图实验

错误归因在生成和计分全部完成后执行，仅使用最终类别和已生成的本图分数。outside 为类别在两张查找表中均不存在，weak 为其余类别中分数低于 −1 的部分。high_score 为分数至少 3 的附加计数，不能重复求和。错误归因不进入解码。

```bash
python -m tokenbeam.errors "$BASE" "$S" "$E" "$D" score
python -m tokenbeam.errors "$BASE" "$S" "$E" "$D" check
python -m tokenbeam.summary "$D" "$D/tables"
export F="$BASE/outputs/visualsteering/token-bench/r20261221-01"
timeout 420 env CUDA_VISIBLE_DEVICES=0 python -m tokenbeam.energy "$BASE" "$F" "$D"
python -m tokenbeam.energy_score "$BASE" "$S" "$F" "$D" score
python -m tokenbeam.energy_score "$BASE" "$S" "$F" "$D" check
```
