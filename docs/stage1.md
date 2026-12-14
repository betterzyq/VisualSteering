# 阶段 1 验收记录

运行目录 ID 为 `stage1-llava-smoke`，各组均绑定干净代码提交 `f8a100a1d0c5b4dfff0c8b4e9a5cc83d5c3a3130`。配置 SHA-256 为 `95fd0bc888fc2f14b9424af9329921b856a251cd8fda04da7b2b149d142b6993`，清单 SHA-256 为 `39ef11db6ee0a7016d744ea8cf65e0beed377315b02b883a764eba71db88c25e`。固定种子 42 从上游 POPE 的共同图像集合抽取 20 张图，每组 20 道题，其中 Yes 和 No 各 10 道。`inputs.json` 保存上游提交、模型 revision、清单与图像指纹。[固定来源](sources-and-runs.md)

## 原生入口与统一协议

原样运行 `main_all_visual_only.py run --help` 因缺少 `qwen_vl_utils` 退出，日志保存在两个 `native-*` 目录中的 `unadapted-help.json`。该 checkout 同时引用了缺失的 `utils/text_halu.py` 和 `utils/mmhal_bench.py`。POPE 适配入口在运行时跳过与 LLaVA POPE 无关的导入，从只读 checkout 直接加载原有层定位和 hook。作者的参数解析、推理循环及 POPE 评分实际执行，源码和 Apache-2.0 许可证保留在上游 checkout。完整 argv 和实际生效参数见 `native-*/run.json`。

原生 POPE 与统一入口均用 `llava-hf/llava-1.5-7b-hf` revision `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`、FP16、eager attention、batch 1、greedy 和 KV cache。图像处理器为 `CLIPImageProcessor`，尺寸 336×336，搭配 `LlamaTokenizerFast`。问题追加 ` Please answer yes or no.`，用模型自带的对话模板，最多生成 10 个新 token，EOS ID 为 2。统一入口切除完整输入 token 前缀，取第一个独立的 Yes 或 No，无法解析与推理失败各自计数。准确率的分母包含清单中的全部题目。

两个统一干预组共享零基 decoder block 27、向量键 28、`alpha=2.5`、`tau=0.2`。预计算向量来自 REVIS 的 `vector/llava15_none_image.pt`，`visual` 为 4,096 维 FP32，范数 100.2838。上游注明 LLaVA-1.5，未提供提取时的模型 revision。此处使用已核对的作者 CLI 默认值做冒烟。论文附录 C.3 的 LLaVA-1.5 报告了倒数第二层（论文编号 31）和 `alpha=1.1`，这是与本次冒烟不同的设置。[REVIS 论文](https://proceedings.mlr.press/v306/wu26at.html)

**阈值口径。** `layer_select.py` 的诊断 hook 每题只取第一次前向的前缀末位，计算 `R_cal=-cos(h,v)`，用 TP/TN 风险分位值输出 `tau`。推理入口的实际判断是 `-risk_gamma * cos(h,v) > tau_low`，仓库 hook 对收到的全部位置计算，包括整个 prefill。对同一状态、同一向量，实数算术下 `risk_gamma>0` 时可用 `tau_low=risk_gamma*tau` 保持门限等价。FP16 舍入、前缀位置和生成协议仍需核对。统一公式版按论文公式用 FP32 计算 `R=-cos(h,v)`，只在当前序列末位过门限后加 `alpha*v`，再写回 FP16。`0.2` 来自 CLI 默认值，本阶段未重新拟合阈值。[REVIS 固定源码](https://github.com/antgroup/Revis/tree/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc) · [REVIS 论文](https://proceedings.mlr.press/v306/wu26at.html)

## 真实 GPU 结果

| 方法 | 完成题数 | TP | TN | FP | FN | 无法解析 | 准确率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 作者入口原模型 | 60/60 | 26 | 29 | 1 | 4 | 0 | 91.67% | 91.23% |
| 作者入口 REVIS | 60/60 | 26 | 29 | 1 | 4 | 0 | 91.67% | 91.23% |
| 统一原模型 | 60/60 | 26 | 29 | 1 | 4 | 0 | 91.67% | 91.23% |
| 统一 REVIS 仓库版 | 60/60 | 26 | 29 | 1 | 4 | 0 | 91.67% | 91.23% |
| 统一 REVIS 公式版 | 60/60 | 26 | 29 | 1 | 4 | 0 | 91.67% | 91.23% |

五组逐题原始文本完全一致，统一三组的生成 token IDs 也完全一致。统一仓库版和公式版各执行 240 次 decoder hook，观测到的最高风险分别为 0.09430 和 0.06005，均低于 0.2，触发和实际修改均为 0。这个结果只验证了固定清单上的运行一致性。统一三组峰值已分配显存为 13.57 GiB。

## 受控时序验证

- 两张不同图片共通过六项零干预等价检查。每张图用禁用 hook 的原模型作参考，分别检查空 hook、仓库版 `alpha=0` 和公式版 `alpha=0`，首 token logits 和完整生成 token IDs 一致。两种 `alpha=0` 模式在强制门控触发的条件下实际走过写回路径。
- 对 `random:1243` 临时令 `tau=-1.1`，公式版在 `alpha=10` 时使首 token ID 从 `3869` 变为 `29889`，首 token logits 最大绝对差为 24.8164。对该干预只启用 decode 时，首 token ID 和 logits 与原模型一致。
- 公式版的 prefill decoder 张量为 `[1, 603, 4096]`，只改末位。随后 DynamicCache 位置 603 和 604 各收到一个状态，各改一个位置。强制触发的仓库版在同一 prefill 改动了全部 603 个位置，其中包含 576 个图像 token。
- 用同题按图 A → 图 B → 图 A 的顺序运行，第二张图改变了首 token logits，重跑图 A 的 logits 与 token IDs 和首次一致。每次视觉编码器调用一次，审计前后干预层的活动 hook 数均为 0。
- 断点检查覆盖已完成结果的复用和模拟单题失败后的重试。已完成基线恢复命令保持 `run.json` 和 `results.jsonl` 的 SHA-256 一致。

## 产物定位

- `native-baseline/`、`native-revis/` 保存原生入口 argv、运行日志及作者 POPE 产物。
- `baseline/`、`revis-repo/`、`revis-formula/` 保存 `results.jsonl`、`failures.jsonl`、逐题恢复文件及混淆矩阵。
- `audit/summary.json` 保存零干预等价、受控首 token、DynamicCache 和跨图 trace。
- `comparison.json` 汇总五组文本一致性、统一组 token 一致性、混淆矩阵和实测门控结果。

复跑使用 [README 的阶段 1 命令](../README.md#阶段-1--revis-pope-冒烟)。阶段 2 需要独立提取、校准和开发清单，以及 COCO `train2014`、实例与描述标注。
