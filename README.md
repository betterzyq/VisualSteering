# VisualSteering

在同一套 LLaVA 推理协议下复现 REVIS，并检验视觉证据约束能否降低物体幻觉、保留正确回答。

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
