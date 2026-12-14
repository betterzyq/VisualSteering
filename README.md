# VisualSteering

在同一套 LLaVA 推理协议下复现 REVIS，并检验视觉证据约束能否降低物体幻觉、保留正确回答。

[阶段 6 正式结果](docs/stage6-final.md) · [阶段 7 结论与案例](docs/stage7.md) · [来源与运行索引](docs/sources-and-runs.md)

## 阶段 0 · GPU 环境与单题验证

使用 Linux、Python 3.10 和支持 CUDA 12.1 的 NVIDIA 驱动。依赖清单固定了已验证的 Python 包版本。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

将模型、COCO 图片和 POPE 清单放在仓库外。配置锁定 Hugging Face 版 LLaVA 和三组 COCO POPE 清单的上游版本。先把下面三个变量设为本机路径。

```bash
MODEL_DIR=/path/to/llava-1.5-7b-hf
POPE_DIR=/path/to/pope
COCO_VAL_DIR=/path/to/coco/val2014

huggingface-cli download llava-hf/llava-1.5-7b-hf \
  --revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 \
  --include '*.json' '*.jinja' '*.safetensors' tokenizer.model \
  --local-dir "$MODEL_DIR"

mkdir -p "$POPE_DIR"
for subset in random popular adversarial; do
  filename="coco_pope_${subset}.json"
  curl -fsSL \
    "https://raw.githubusercontent.com/RUCAIBox/POPE/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco/$filename" \
    -o "$POPE_DIR/$filename"
done
```

从仓库根目录运行。每次指定新的运行目录。程序核验清单及权重分片的 SHA-256，统计图片覆盖率，测试 CUDA FP16 张量，随后读取一张图片并生成一条 POPE 回答。可添加 `--check-only` 只运行环境、数据和 checkpoint 检查。

```bash
python scripts/check_stage0.py \
  --model-dir "$MODEL_DIR" --pope-dir "$POPE_DIR" \
  --image-dir "$COCO_VAL_DIR" --run-dir /path/to/runs/stage0-smoke
```

[来源和运行索引](docs/sources-and-runs.md)记录参考提交、入口、产物路径约定及验收证据。

## 阶段 1 · REVIS POPE 冒烟

沿用阶段 0 的环境及三个数据路径。将 `REVIS_DIR` 指向锁定提交 `75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc` 的干净只读 checkout。以下命令为同一次实验生成 20 张图的固定清单，先跑作者入口的两组，再运行统一框架的三组和 GPU 时序审计。

```bash
RUN_DIR=/path/to/runs/stage1-smoke
REVIS_DIR=/path/to/Revis

python scripts/stage1_data.py --run-dir "$RUN_DIR" \
  --model-dir "$MODEL_DIR" --pope-dir "$POPE_DIR" --image-dir "$COCO_VAL_DIR"

for method in baseline revis; do
  python scripts/run_revis_native.py --run-dir "$RUN_DIR" \
    --revis-dir "$REVIS_DIR" --method "$method"
done

python scripts/run_stage1.py --run-dir "$RUN_DIR" --revis-dir "$REVIS_DIR"
```

统一框架逐题保存可恢复的结果。用原代码提交和同一 `RUN_DIR` 重新运行 `run_stage1.py` 可恢复中断，可用 `--method` 指定组别，或用 `--retry-failures` 重试已记录的生成失败。每个方法目录下有 `run.json` 和 `summary.json`。逐题生成结果保存在 `results.jsonl`，时序审计保存在 `audit/summary.json`。

## 阶段 2 · 重算方向及校准

复用阶段 1 的 `MODEL_DIR`、`POPE_DIR`、`REVIS_DIR`。提供官方 COCO 2014 的训练图、验证图和标注压缩包。准备阶段从图像压缩包按需读取成员，冻结图片清单并检查图像 ID 和内容 SHA-256。

```bash
RUN_DIR=/path/to/runs/stage2-calibration
COCO_TRAIN_ZIP=/path/to/train2014.zip
COCO_VAL_ZIP=/path/to/val2014.zip
COCO_ANNOTATIONS=/path/to/annotations_trainval2014.zip

python scripts/stage2_data.py --run-dir "$RUN_DIR" \
  --model-dir "$MODEL_DIR" --pope-dir "$POPE_DIR" --revis-dir "$REVIS_DIR" \
  --annotations "$COCO_ANNOTATIONS" --train-zip "$COCO_TRAIN_ZIP" --val-zip "$COCO_VAL_ZIP"
python scripts/run_stage2.py --run-dir "$RUN_DIR"
```

单独重算方向时使用 `python scripts/run_stage2.py --run-dir "$RUN_DIR" --phase extract`。运行 `--phase calibrate develop` 继续校准与开发集诊断。逐样本张量保存在本地 `cases/`，从原代码提交与同一运行目录恢复时可复用，`--retry-failures` 可重试失败样本。`thresholds.json` 给出选层状态及两个门控的阈值，`directions.pt` 保存对应向量。

如需复跑开发集的线性探针对照，在上述运行结束后执行 `python scripts/stage2_probe.py --run-dir "$RUN_DIR"`。

## 阶段 3 · 闭式求解器

在仓库根目录运行 CPU 单元测试。环境只需 PyTorch 和 Python 标准库。

```bash
python -m unittest discover -s tests -v
```

[阶段 3 验收记录](docs/stage3.md)说明求解器接口、数值容差和实际低精度回写结果。

## 阶段 4 · 图像证据空间冒烟

以阶段 2 的冻结运行目录作为输入。脚本核对清单、模型和方向哈希，先缓存原始 prefill 的视觉基并运行固定前缀审计，再运行六个主方法与仿射固定步长组。

```bash
python scripts/run_stage4.py \
  --stage2-dir /path/to/runs/stage2-coco-llava \
  --run-dir /path/to/runs/stage4-llava-smoke
```

从原代码提交和同一运行目录恢复时可复用图像基与逐样本结果。用 `--retry-failures` 重试已记录的失败样本。`comparison.json` 汇总七组数据，`fixed-prefix.jsonl` 和 `audit.json` 保存局部机制与真实 GPU hook 验收证据。

## 阶段 5 · 开发验证与冻结

从仓库根目录运行。`STAGE2` 指向已冻结的阶段 2 运行目录，`REVIS_DIR` 沿用阶段 1 的固定版本。复跑整套流程时为 `STAGE5` 选一个新目录。恢复中断运行时使用原代码提交、配置与运行目录。

```bash
STAGE2=/path/to/runs/stage2-coco-llava
STAGE5=/path/to/runs/stage5-development

python scripts/stage5_baseline.py --stage2-dir "$STAGE2" --run-dir "$STAGE5"
python scripts/stage5_tune.py --stage2-dir "$STAGE2" --run-dir "$STAGE5"
python scripts/stage5_decode.py --stage2-dir "$STAGE2" --run-dir "$STAGE5"
python scripts/stage5_report.py --run-dir "$STAGE5" --revis-dir "$REVIS_DIR"
python scripts/stage5_sensitivity.py --stage2-dir "$STAGE2" --run-dir "$STAGE5"
python scripts/stage5_formal.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" --prepare-pairs
python scripts/stage5_freeze.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --output "$STAGE5/frozen.json" --budget-csv "$STAGE5/budget.csv"
python scripts/stage5_formal.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --frozen "$STAGE5/frozen.json" --dry-run
```

[阶段 5 验收记录](docs/stage5.md)给出已发布实验的路径与结果。使用已发布实验的 `STAGE2` 与 `STAGE5` 时，dry run 可省略 `--frozen`，使用仓库中的[冻结配置](configs/stage5-frozen.json)。正式核心生成入口示例如下，逐样本结果保存在 `$FORMAL_OUT/adversarial/image-protected/results.jsonl`。

```bash
FORMAL_OUT=/path/to/runs/stage6-formal
python scripts/stage5_formal.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --suite adversarial --method image-protected --run-dir "$FORMAL_OUT"
```

正式子集为 `random`、`popular`、`adversarial`、`chair`、`pairs`。方法为 `baseline`、`revis-formula`、`unprotected-min`、`image-protected`、`mismatch-protected`、`random-protected`、`image-strict`、`affine-fixed`。同一代码和冻结配置可在原目录恢复生成，`--retry-failures` 重试失败样本。正式 CHAIR 描述上限为 128 token，问答保持 5 token。

## 阶段 6 · 正式评测

沿用 `STAGE2`、`STAGE5` 和 `REVIS_DIR`。评分需要 `inflect==7.5.0` 和 `nltk==3.9.2`，MME 清单准备需要 `pyarrow==23.0.1`。正式运行使用阶段 5 的冻结配置。启动前执行上一节的 dry run。

```bash
OUTPUT_ROOT=/path/to/new/visualsteering
CORE="$OUTPUT_ROOT/stage6-formal"
EXT="$OUTPUT_ROOT/stage6-extensions"
EXTERNAL="$OUTPUT_ROOT/stage6-external"
EFFICIENCY="$OUTPUT_ROOT/stage6-efficiency"
MME_DIR=/path/to/pinned/MME

python scripts/stage6_shared.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --run-dir "$CORE" --suites chair pairs adversarial random popular

for suite in chair pairs adversarial; do
  python scripts/stage6_extensions.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
    --core-run-dir "$CORE" --run-dir "$EXT" --suite "$suite"
done

python scripts/stage6_mme.py --mme-dir "$MME_DIR"
python scripts/stage6_extensions.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --run-dir "$EXT" --suite mme --mme-dir "$MME_DIR"
python scripts/stage6_mme.py --mme-dir "$MME_DIR" --run-dir "$EXT"

python scripts/stage6_efficiency.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --run-dir "$EFFICIENCY"
```

核心生成记录每次实际 FP16 写回。如果多个方法在每个位置产生逐位相同的写回，它们共享该次贪婪生成，并分别保存各自的干预轨迹。任一位置有差异的组会独立生成。问法、图像和建基条件相同的 POPE 跨子集记录可复用，逐条记录来源。`--smoke` 用 8 条样本与独立 GPU 生成对照，请为它指定独立的运行目录。效率入口使用各组独立前向和同步计时，排除共享解码和恢复缓存的时间。

已有 128 token 的 CHAIR 完整结果时，可为 `stage6_extensions.py --suite chair` 传入 `--reuse-chair-from "$CORE"`。64 token 设置可复用已验证的贪婪生成前缀。256 token 设置只复用 128 token 内自然结束的描述，其他图片独立生成。每个长度设置先在 8 条可复用记录上独立复核 token、轨迹和提示摘要，再写入缓存。基线和本图组来自不同目录时可重复传入该参数。

下载 [MME 固定 revision](https://huggingface.co/datasets/lmms-lab-encoder/MME/tree/d6c9023f017b564f7b3ccccf5348166bce8fdbcd) 的四个 parquet 到 `MME_DIR`，文件名与 SHA-256 见 [阶段 6 配置](configs/stage6.json)。MME 保留题目的原始 Yes/No 提示，使用与 POPE 相同的模型、greedy 和 5 token 生成上限。分别报告 14 个子任务的准确率与同图两题均对率，以及感知、认知与总分。

REVIS 仓库版使用原仓库的全位置 hook 和阶段 1 验证过的作者向量与阈值。VCD 使用原仓库的图像扩散噪声、对比公式与候选 token 截断规则，在同一 Hugging Face checkpoint 上执行 greedy。HulluEdit 使用原仓库的模型包装、视觉处理和编辑器。先用它自己的解码设置做 GPU 冒烟，再让编辑组和原 LLaVA 对照使用一致的 5 token greedy 设置。

```bash
VCD_DIR=/path/to/VCD
HULLUEDIT_DIR=/path/to/HulluEdit
NATIVE_MODEL_DIR=/path/to/llava-v1.5-7b
HULLUEDIT_RUN="$OUTPUT_ROOT/stage6-hulluedit"

for suite in adversarial random popular chair pairs; do
  python scripts/stage6_external.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
    --run-dir "$EXTERNAL" --suite "$suite" --upstream-dir "$REVIS_DIR" --method revis-repo
done
for suite in adversarial pairs; do
  python scripts/stage6_external.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
    --run-dir "$EXTERNAL" --suite "$suite" --upstream-dir "$VCD_DIR" --method vcd-greedy
done
python scripts/stage6_hulluedit.py --hulluedit-dir "$HULLUEDIT_DIR" --model-dir "$NATIVE_MODEL_DIR" \
  --stage2-dir "$STAGE2" --run-dir "${HULLUEDIT_RUN}-smoke" --native-smoke
python scripts/stage6_hulluedit.py --hulluedit-dir "$HULLUEDIT_DIR" --model-dir "$NATIVE_MODEL_DIR" \
  --stage2-dir "$STAGE2" --run-dir "$HULLUEDIT_RUN"

python scripts/stage6_score.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --run-dir "$CORE" --extra-run-dir "$EXT" --extra-run-dir "$EXTERNAL" \
  --hulluedit-run-dir "$HULLUEDIT_RUN" --revis-dir "$REVIS_DIR"
```

`formal-main.csv` 和 `formal-ablations.csv` 分别给出主表和消融表，`formal-scores.json` 保存逐组分母、覆盖率、输出哈希和成对差值区间。需要查看单个已完成的子集时，给评分入口传 `--suites`，并省略尚未产出的 `--hulluedit-run-dir`。未知、拒答、失败和空描述的计数都留在报告中。HulluEdit 及其原生对照单独计分。效率结果见 `efficiency-table.csv`。核心组和消融可在原运行目录逐样本恢复，并保留对应的代码和配置版本。

## 阶段 7 · 结果核对与案例

正式结果齐备后，从包含 `stage6-*` 运行目录的父目录核验覆盖率、冻结清单、模型和逐样本结果哈希。脚本将生成提交、评分版本、结果哈希和复跑入口汇总到 `stage7/provenance.json`，并将问答、严格保护和同题异图案例保存到 `stage7/cases.json`。

```bash
python scripts/stage7_profile.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --efficiency-dir "$EFFICIENCY" --output "$OUTPUT_ROOT/stage7/profile.json"
python scripts/stage7_report.py --output-root "$OUTPUT_ROOT" --stage 6 --receipt docs/stage6-final.md
python scripts/stage7_report.py --stage2-dir "$STAGE2" --output-root "$OUTPUT_ROOT" --stage 7 --receipt docs/stage7.md
```

请使用空的输出根目录复跑整套生成。已有 AutoDL 结果分布在多个提交的运行目录中，可从干净检出单独重新评分。设 `OUTPUT_ROOT=/root/autodl-tmp/outputs/visualsteering` 并复用上文的 `STAGE2`、`STAGE5` 与 `REVIS_DIR`，在独立目录中写出评分表。

```bash
python scripts/stage6_score.py --stage2-dir "$STAGE2" --stage5-dir "$STAGE5" \
  --run-dir "$OUTPUT_ROOT/replay/stage6-formal" --extra-run-dir "$OUTPUT_ROOT/stage6-formal" \
  --extra-run-dir "$OUTPUT_ROOT/stage6-shared" --extra-run-dir "$OUTPUT_ROOT/stage6-extensions" \
  --extra-run-dir "$OUTPUT_ROOT/stage6-length" --extra-run-dir "$OUTPUT_ROOT/stage6-external" \
  --hulluedit-run-dir "$OUTPUT_ROOT/stage6-hulluedit" --revis-dir "$REVIS_DIR"
```

阶段 7 分项计时需要独占 GPU，逐条重放阶段 6 的固定样本，核对生成 token 和干预轨迹。嵌套计时额外执行 CUDA 同步，主表吞吐仍采用阶段 6 的独立计时。
