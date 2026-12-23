# Tilt 主评测复算指南

本次验证使用仓库之外的本机模型与缓存。仓库内提供方法代码、固定参数、校验摘要和汇总数据，不分发图片、逐图输出或权重。该流程依赖[原生 CHAIR 运行](../token-native/reproduction.md)与[最终版选择及验证](../token-selection/reproduction.md)的保留回执，属于本地精确复算。全新机器重新生成的时间、目录与日志摘要会变化，应单独建立新归档，核对输入、模型、输出和逐图统计。

## 运行顺序

先在项目根目录设置数据根 ROOT，激活原 Python 环境。Y 必须是新的绝对路径，已有运行仅执行最后的 check 命令。原始生成提交为 d0dfef2，续跑需要保持生成提交不变。

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
U="$ROOT/visualsteering-upstream/HulluEdit"
D="$ROOT/outputs/visualsteering/token-beam/r20261221-01"
B="$ROOT/outputs/visualsteering/token-bench/r20261219-01"
N="$ROOT/outputs/visualsteering/token-native/r20261223-01"
W="$ROOT/outputs/visualsteering/token-selection/r20261223-01"
export PYTHONPATH="$PWD/scripts:$B/lib"
python -m unittest discover -s tests
python -m tokenselection.report "$D" "$N" "$W" check
mkdir -p "$Y"
PYTHONPATH="$U:$N/lib:$PYTHONPATH" python -m tiltprotocol.native "$ROOT" "$U" "$D" "$N" "$W" "$Y" prepare
for count in 2 500
do
  PYTHONPATH="$U:$N/lib:$PYTHONPATH" CUDA_VISIBLE_DEVICES=0 python -u -m tiltprotocol.native "$ROOT" "$U" "$D" "$N" "$W" "$Y" "$count"
done
for op in primary repeat
do
  python -m tokennative.eval_cli "$U" "$D" "$Y/val" revis "$op"
done
python -m tiltprotocol.report "$ROOT" "$U" "$D" "$N" "$W" "$Y" score
python -m tiltprotocol.report "$ROOT" "$U" "$D" "$N" "$W" "$Y" check
```

## 适配和审计

1. 原始 HulluEdit 运行[仓库命令](../token-native/reproduction.md)，原模型、Tilt 与 REVIS 均从同一引擎的关闭编辑路径进入。源代码与向量摘要锁定。REVIS 直接从作者文件导入视觉引导类，跳过包初始化对无关向量训练依赖的导入。作者脚本原有的 HF 模型加载、单束评测循环与指标接口均由统一协议替换。未改作者源文件。
2. [生成适配器](../../scripts/tiltprotocol/native.py)只挂载一次作者 hook。校验每图的提示、每次前向的三束形状、预填充和单步缓存解码。hook 调用次数统计层前向次数，不能解释为门限触发次数。两张接口检查不计入 500 张样本数，重新从首张生成，核对两次的完整输出及执行记录。
3. [复算脚本](../../scripts/tiltprotocol/report.py)检查权重、图像字节、配置文件、逐图顺序、评分回执与已有对照的汇总数据。每图同时参与所有方法的自举重采样。计算中使用完整精度，表格四舍五入。paired 的比率及区间乘以 100 才是百分点，words 使用词数。CSV 中 base 为原模型，fixed 为历史固定阈值消融，hullu 为 HulluEdit，revis 为仓库 REVIS，tilt 为最终版。
4. 新基线先按[统一协议](protocol.md)验证关闭干预时与原模型的对齐，再登记作者代码提交、权重、参数和调用位置。保留同一原生输入与生成接口、逐图输出、运行回执及双次评分。不得将默认单束、截断结果、其他样本或单独更换评分器的结果并入主表。
