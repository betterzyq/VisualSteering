# 最终版 Tilt 的 REVIS 协议补充对比

按要求汇总两种作者仓库结果。第十八轮同批 100 张的 Tilt 用的是固定门限，本次补齐第二十轮定型的条件风险 Tilt。只补这一组，一次运行，不按结果选方法、不调整超参数。复用已哈希核验的原模型、REVIS 和旧版 Tilt 完整回答及作者评分。与 500 张 HulluEdit 组核对图像摘要无交叉，沿用原问题、同一图像处理器、作者单束贪心与 512 token 上限，采用相同词表支持和风险系数，位置特征仍按原公式计算。完整 CHAIRi、CHAIRs、额外实例召回、长度和按图配对区间为主要描述，附作者其他指标及逐图等前缀诊断。禁止用等长截断代替完整输出。结果不影响已冻结方案。两组只作各自协议内比较。

## 复算命令

采用[第十八轮 REVIS 环境](../token-native/revis.md)，沿用该文档的 ROOT、D、N、B、PATH 和 PYTHONPATH，均以绝对路径指定。W 是第二十轮的运行根目录，X 是本次单独的新目录。仓库与环境保持只读。旧版输出不重跑。已有归档可只执行 check 命令。

```bash
set -eu
umask 077
export PYTHONPATH="$N/revis_env:$N/lib:$PWD/scripts:$B/lib"
export PATH="$N/revis_env/jdk4py/java-runtime/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$ROOT/hf_cache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$X"
timeout 900 env CUDA_VISIBLE_DEVICES=0 python -u -m tiltsummary.revis "$ROOT" "$D" "$N" "$W" "$X"
for mode in score check
do
  python -m tokennative.revis_score "$ROOT" "$X" "$mode"
  python -m tokennative.length "$ROOT" "$X" "$mode"
  python -m tiltsummary.diagnose "$ROOT" "$N" "$X" "$mode"
done
python -m tiltsummary.combine "$N" "$W" "$X"
```

补充的前 64 个 token 与固定阈值对照区间是在完整生成后追加的诊断。重算前检查四组逐图 ID、生成摘要以及完整回答的提及数、错误图数与实例类别命中数。仅截取超过 64 个 token 的已有文本，不回写生成。每图自举 10,000 次，首轮汇总和复算校验一致。

汇总 CSV 中 base 表示原模型，fixed 表示固定阈值 Tilt，tilt 表示最终条件风险 Tilt，hullu 和 revis 是各自仓库版。B 组仅报告额外实例召回，DeCo 列留空。不能把词数和 token 数合并计算。
