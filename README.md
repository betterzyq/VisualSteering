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
