# 复核命令

需要第十六轮的本机训练图归档、LLaVA HF 快照、REVIS 仓库 CHAIR 词表与解析器、相同版本的 Torch、Transformers 和 SciPy 1.13.1。模型与数据均在仓库外。ROOT 是项目数据根目录，TRAIN 指向 train2014.zip，T 指向新的运行目录。保持干净工作树。使用旧归档时，末尾两条 check 只需要 CPU，不重复拟合和生成。

```bash
set -e
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
S="$ROOT/outputs/visualsteering-v2/stage10"
E="$ROOT/outputs/visualsteering/consistent-evidence/r20261219-01"
O="$ROOT/outputs/visualsteering/token-causal/r20261219-01"
B="$ROOT/outputs/visualsteering/token-bench/r20261219-01"
F="$ROOT/outputs/visualsteering/token-bench/r20261221-01"
D="$ROOT/outputs/visualsteering/token-beam/r20261221-01"
export PYTHONPATH="$PWD/scripts:$B/lib"
python -m unittest discover -s tests
mkdir -p "$T"
python -m tokencoverage.risk "$S" "$E" "$O" "$D" "$T"
phase=fresh
W="$T/$phase"
CUDA_VISIBLE_DEVICES=0 python -m tokencoverage.panel "$ROOT" "$S" "$E" "$B" "$F" "$T" "$TRAIN" "$phase"
timeout 720 env CUDA_VISIBLE_DEVICES=0 python -m tokencoverage.run "$ROOT" "$D" "$W" "$phase" base tilt
timeout 420 env CUDA_VISIBLE_DEVICES=0 python -m tokencoverage.run "$ROOT" "$D" "$W" "$phase" risk
python -m tokencoverage.score "$ROOT" "$S" "$D" "$W" references
python -m tokencoverage.score "$ROOT" "$S" "$D" "$W" score
python -m tokencoverage.uncertainty "$ROOT" "$S" "$D" "$W" score
python -m tokencoverage.score "$ROOT" "$S" "$D" "$W" check
python -m tokencoverage.uncertainty "$ROOT" "$S" "$D" "$W" check
```

若第一批通过，将 phase 改成 confirm，复用同一个 T，从设置 W 开始执行。程序检查门限并排除 fresh 图片。运行中只用冻结的视觉分数和风险系数。生成与评分互相隔离，本次原模型和 Tilt 的生成开始于风险拟合完成前，使用独立进程。参考类别表在 CPU 上提前构建，推理代码不读取它。原版 Tilt 分支只是将原函数调用封装为可覆盖的 propose 方法。相同种子不能保证跨硬件逐位复现。训练产物含提交签名，重建于不同提交时文件摘要会变化。

评分阶段使用作者 CHAIR 解析函数与 train2014 标注重建支持集合，实例召回只计算每图出现过的不同实例类别。配对区间固定抽图 10,000 次。额外的等数量比较在每次重抽后重新计算 K 并排序，对错误按图像类别去重，重复抽到同一图片则按抽到次数计权。该分析为探索性分析，未做多重比较校正。

事后核对三组回答的幻觉状态交集，并绘制计数图。

```bash
python -m tokencoverage.changes "$ROOT" "$S" "$W" score
python -m tokencoverage.changes "$ROOT" "$S" "$W" check
python -m tokencoverage.plot "$W"
```
