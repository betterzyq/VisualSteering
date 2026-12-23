# 复算第二十轮

从干净工作树执行。依赖第十八轮作者仓库、原生离线权重、两次评分的回执，第十九轮条件风险系数和之前各轮本地数据目录。见[原生环境](../token-native/reproduction.md)与[条件风险拟合](../token-coverage/reproduction.md)。下列命令使用外部 ROOT 和 TRAIN，分别是本地数据根和 COCO 的 train2014.zip。重新运行需新的 W。只读复核无需重做生成。

## 训练图

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
U="$ROOT/visualsteering-upstream/HulluEdit"
S="$ROOT/outputs/visualsteering-v2/stage10"
E="$ROOT/outputs/visualsteering/consistent-evidence/r20261219-01"
B="$ROOT/outputs/visualsteering/token-bench/r20261219-01"
F="$ROOT/outputs/visualsteering/token-bench/r20261221-01"
D="$ROOT/outputs/visualsteering/token-beam/r20261221-01"
N="$ROOT/outputs/visualsteering/token-native/r20261223-01"
T="$ROOT/outputs/visualsteering/token-coverage/r20261223-01"
export PYTHONPATH="$PWD/scripts:$B/lib"
python -m unittest discover -s tests
mkdir -p "$W"
CUDA_VISIBLE_DEVICES=0 python -m tokenselection.panel "$ROOT" "$S" "$E" "$B" "$F" "$T" "$W" "$TRAIN"
CUDA_VISIBLE_DEVICES=0 python -m tokenselection.train "$ROOT" "$D" "$W"
for op in references score check
do
  python -m tokenselection.choose "$ROOT" "$S" "$W" "$op"
done
```

本次训练图运行曾中断。保留原模型已完成的 128 张和条件风险组已完成的 24 张，校验面板、配置、风险系数、分数及批大小后接续。三组均按完整的 128 张生成计分。风险组的耗时和编辑日志只覆盖续跑的 104 张，不能横比三组编辑总数。新建运行不会有该缺口。

## 原生验证

```bash
python -m tokennative.analyze "$D" "$N" check
PYTHONPATH="$U:$N/lib:$PYTHONPATH" python -m tokenselection.validate "$ROOT" "$U" "$D" "$N" "$W" prepare
PYTHONPATH="$U:$N/lib:$PYTHONPATH" CUDA_VISIBLE_DEVICES=0 python -u -m tokenselection.validate "$ROOT" "$U" "$D" "$N" "$W" run
for op in primary repeat
do
  python -m tokennative.eval_cli "$U" "$D" "$W/val" tilt "$op"
done
python -m tokenselection.report "$D" "$N" "$W" score
python -m tokenselection.report "$D" "$N" "$W" check
python -m tokenselection.plot "$W"
```

新目录的 base、fixed 和 hullu 通过只读使用第十八轮原始回执参与配对，不重复推理。fixed 对应当轮的旧版 Tilt。新目录的 tilt 是由训练图选定的方法。验证程序将首个运行的提交与设置写入 locked.json。中断续跑要使用相同生成提交。HulluEdit 使用作者自己的 Transformers 4.31，本次已将只在训练时需要的 HF 模块延迟到抽样函数内部加载。没有修改作者仓库。

已有产物只需执行 choose、原生 analyze 和 report 的 check 子命令。评测器来自 HulluEdit 作者仓库的 eval_chair.py 与指定的 DeCo chair.py。区间按图重抽 10,000 次，重算总计数的比率，取 2.5% 与 97.5% 分位点。训练图的额外实例召回由 REVIS 解析器和实例标注计算，不能与验证组主召回混用。
