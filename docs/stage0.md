# 阶段 0 验收记录

工作分支为 `research/visual-evidence`。运行 `stage0-smoke/run.json` 绑定干净工作区提交 `c91c04e77b06a8b206963ecabf57ea87fcec98b1` 及配置 SHA-256 `8ca05fd1eba537a54b03da528c9ee6f119f0b271ff88e2705f9ba6aa1c808bb7`。已用 `git ls-remote` 验证该代码提交到达远端。

## 环境和数据

- AutoDL 的 NVIDIA GeForce RTX 4080 SUPER（驱动 `595.71.05`，`nvidia-smi` 报告 32,760 MiB）完成 CUDA FP16 张量检查，计算结果为 `5.0`。Python `3.10.8`、PyTorch `2.1.2+cu121`、Transformers `4.53.3`。环境依赖清单通过本地安装预检。
- 三个模型分片共 14,126,946,048 字节，全部 SHA-256 与锁定的 Hugging Face revision 一致。直接下载中途断开后，使用上游分片头和已取得的扩展词表张量，结合本地 LLaVA 与 CLIP 权重恢复分片。随后以全文件哈希验收。
- 机器原有 POPE 清单与锁定的上游清单解析内容不同，Random 为 2,910 题。实验读取独立目录中的上游版本。Random、Popular、Adversarial 均为 3,000 题、500 张不同图片，各组图像文件覆盖率为 100%。
- 检查脚本通过 Python 编译和帮助命令检查。真实 GPU 推理前，使用一个小型随机权重的 LLaVA 验证视觉编码器观测与生成 token 切片。

## 真实模型冒烟

POPE Adversarial 第 1 题询问图中是否有单板滑雪板，模型回答 `Yes`，与标注一致。处理器输出 `[1, 3, 336, 336]` 的图像张量和 576 个图像 token，视觉编码器执行一次并产生形状 `[1, 577, 1024]` 的输出。文本前缀长度为 603 token，续写为 `[3869, 2]`。

推理使用 FP16、batch 1、greedy、KV cache 和最多 5 个新 token。此次生成耗时 0.543 秒，CUDA 峰值已分配显存为 13.57 GiB，含模型权重。样本数为 1，覆盖率和推理证据用于环境验收。

复跑时设置与 README 一致的本地路径，并选择一个新运行目录。

```bash
python scripts/check_stage0.py \
  --model-dir "$MODEL_DIR" --pope-dir "$POPE_DIR" \
  --image-dir "$COCO_VAL_DIR" --run-dir "$RUN_ROOT/stage0-smoke-repeat"
```

阶段 1 所需的 POPE 图像已就绪。作者入口的 Python 依赖和缺失评测模块仍需处理。阶段 2 及后续需要补齐 COCO train2014、实例与描述标注。具体来源、固定提交及作者入口问题见 [来源与运行索引](sources-and-runs.md)。
