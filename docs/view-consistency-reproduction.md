# 第十一至十三轮复核入口

程序依赖仓库此前各轮模块。环境版本和实验范围见[实验报告](view-consistency/README.md)。只看汇总时下载报告和 JSON 即可。以下是原始实验的命令说明，不会自动执行。

## 从公开汇总重画图

在仓库根目录的已激活环境中运行。仅需已安装的 Matplotlib 和 NumPy 以及仓库中的汇总文件。使用文件入口可跳过框架的导入。目标为一个新的 PDF 路径，脚本还会生成三个同名前缀的 PNG。

```bash
python scripts/evidence/figures.py docs/view-consistency/aggregate.json figures.pdf
```

## 从本地归档复核

脚本依赖已有的模型、输入归档和前序测量。以下变量分别指向本地项目数据根、COCO train2014 图像 ZIP、第十轮完整运行目录和新的输出位置。私有材料、逐题记录和模型不随源码分发。需要保留固定 Git 历史与干净的工作树。历史原始签名与当前提交可能不同，重新计算时在同一提交下顺序完成校准与复核，避免混入不同版本的锁。不同硬件和浮点后端可能影响边界题目的排序。

```bash
set -e
umask 077
export PYTHONPATH="$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
python -m evidence.prepare "$BASE" "$T" "$E"
for PHASE in calibration review
do
  CUDA_VISIBLE_DEVICES=0 python -m evidence.collect "$BASE" "$T" "$E" "$PHASE"
  python -m evidence.evaluate "$BASE" "$T" "$E" "$PHASE"
done
python -m evidence.training "$BASE" "$T" "$E"
CUDA_VISIBLE_DEVICES=0 python -m evidence.encode "$BASE" "$ARCHIVE" "$E"
CUDA_VISIBLE_DEVICES=0 python -m evidence.probe "$E"
python -m evidence.shield "$BASE" "$T" "$E" calibration
python -m evidence.shield "$BASE" "$T" "$E" review
```

首批 800 图依赖 calibration-shield.json 的 passed 判据。其余分组的 passed 只作描述。未达到预设条件时不扩跑。第二批独立于首批选题，要求首批已经存在以排除重复图。第二批的扩跑只依据 rank.json 的校准折外判据。

```bash
CUDA_VISIBLE_DEVICES=0 python -m evidence.fresh collect "$BASE" "$ARCHIVE" "$E"
python -m evidence.fresh evaluate "$BASE" "$E"
python -m evidence.audit "$BASE" "$T" "$E" calibration development extension fresh
python -m evidence.rank "$T" "$E"
CUDA_VISIBLE_DEVICES=0 python -m evidence.fresh second "$BASE" "$ARCHIVE" "$E"
python -m evidence.second "$BASE" "$E"
python -m evidence.utility "$E"
python -m evidence.summary "$E" "$E/aggregate.json"
python -m unittest discover -s tests
```

## 汇总字段

- views 为第十一轮，shield 为第十二轮，diagnosis 为同题几何与错图诊断。calibration 是原 600 题校准，development 与 extension 是历史两组，fresh 是第一次新图。
- historical 只含两组历史复核。prospective 只含首次新图。review 合并两组历史和首次新图，排除校准。accounting 为第十一、十二轮计时。
- second.table 仅含第二批新图。double 和 single 为按图校准的双证据和单区域，original 为第十二轮锁定的双证据规则，fusion 为 m+e。second.shared 仅合并在两批前均已锁定的旧双证据和分差融合。second.receipt 为第二批计时。区间一律以原始题数给出。
- 旧脚本名称保留数字索引，涉及层号时均从 0 开始计数。视图主表与第十二轮主表均相对补边。第十一轮 tiling 单独相对旧中心裁剪。无实际改答的未执行样本留在分母。
- utility 为两批新图等改答量及误伤代价的事后分析，按图配对区间已列入汇总。
