# 原生对比的运行说明

研究树以 de5cf97 为基点。scripts/tokenbeam/run.py 只延迟导入 HF 模型类，使仓库自带 Transformers 4.31 能加载原来的策略。策略文件和求解器应与基点逐字节相同。控制组在独立进程复用原生生成入口的关闭编辑路径。Tilt 唯一的附加处理在每个位置以完整束前缀调用原策略。每步要验证原输出头给出的分数与搜索器收到的对数概率完全相等。HulluEdit 组直接运行作者命令。

准备上轮的私有缓存 D、视觉读出分数、原生权重、DeCo c1a9129 的 chair.py 及 NLTK 资源。参见[第十七轮](../token-beam/reproduction.md)。本轮在独立的本地目录 N 中存储结果。脚本调用 Git 固定版本和模型文件摘要记录，不在 Git 存储权重、图片、输出描述或私有文件。按以下顺序复算。示例假定已有离线 Python 环境，ROOT 是包含 models、visualsteering-upstream 与 outputs 的数据根目录。原生权重为 llava-v1.5-7b。

```bash
set -eu
umask 077
export U="$ROOT/visualsteering-upstream/HulluEdit"
export S="$ROOT/outputs/visualsteering-v2/stage10"
export D="$ROOT/outputs/visualsteering/token-beam/r20261221-01"
export B="$ROOT/outputs/visualsteering/token-bench/r20261219-01"
export PYTHONPATH="$PWD/scripts:$B/lib"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$N"
python -m pip install --target "$N/lib" --only-binary=:all: --no-deps pycocotools==2.0.10
python -m unittest discover -s tests
git diff --exit-code de5cf97 -- scripts/tokenbeam/policy.py scripts/tokenbench/steer.py
(
  export PYTHONPATH="$U:$N/lib:$PYTHONPATH"
  python -m tokennative.prepare "$ROOT" "$D" "$N" "$U"
  timeout 8000 env CUDA_VISIBLE_DEVICES=0 python -u "$U/hulluedit/eval/generate_chair_captions.py" --config "$N/paths.yaml" --output-file "$N/hullu.jsonl" >"$N/hullu.log" 2>&1
  for arm in tilt base
  do
    timeout 2000 env CUDA_VISIBLE_DEVICES=0 python -u -m tokennative.control "$U" "$D" "$N" "$arm" 500 >"$N/$arm.log" 2>&1
  done
)
python -m tokennative.cache "$ROOT" "$D" "$N" "$S"
for arm in hullu tilt base
do
  python -m tokennative.eval_cli "$U" "$D" "$N" "$arm" primary
  python -m tokennative.eval_cli "$U" "$D" "$N" "$arm" repeat
done
python -m tokennative.analyze "$D" "$N" score
python -m tokennative.analyze "$D" "$N" check
```

计分缓存可在生成期间由 CPU 构造。缓存只进入评测进程，包含 COCO 2014 训练及验证的全量实例和参考描述。原生评测命令逐组运行两次，验证作者生成的完整评测 JSON 相同。主 Recall 为 DeCo 的逐图去重实例与参考文本并集的全局命中比例。另以相同词形解析只对实例类别统计一次。区间采用种子 1219，按图配对自举 10,000 次，以重采样后的总计数求比值。历史 500 张面板含先导 100 张，后 400 张也已在上轮使用。

事后分组图在仓库内执行以下命令。两项条件检查只检验完整生成的物体幻觉状态。条件组检验未校正多次比较。

```bash
python -m tokennative.diagnose "$N" score
python -m tokennative.diagnose "$N" check
cp "$N/diagnostic.json" docs/token-native/diagnostic.json
python -m tokennative.plot docs/token-native
```
