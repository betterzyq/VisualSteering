# 阶段 6 · 正式评测运行记录

本轮使用已验收提交 `f16ed566637ad55447c4cb7d97fe861ca676160c` 中的阶段 5 配置。第 22 个零基 decoder block、仿射阈值、REVIS 风险阈值、秩 8、`ρ/‖h‖ = 0.01`、`εᵥ/ρ = 0.25` 和正式指标均沿用冻结协议。软保护与严格保护都在真实 FP16 写回后检查位移、视觉投影与边界，严格保护取 `εᵥ = 0`。无保护最小修正保留位移及仿射边界检查。固定幅度消融保留位移上限，以实际边界变化记录其效果。

## 输入与来源

- 正式 dry run 核对三份 POPE 清单各 3,000 题、CHAIR 500 图及同题换图 80 条。模型为固定 revision 的 LLaVA-1.5-7B-HF，FP16、eager、batch 1、greedy。问答上限 5 token，CHAIR 主比较上限 128 token。[阶段 5 冻结配置](../configs/stage5-frozen.json)。
- CHAIR 使用 REVIS `75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc` 的 `utils/chair.py` 类及同义词表。分母为全部生成的 COCO 物体提及次数，物体是否出现以 COCO 实例分割与参考描述的类别并集判断。单独报告由实例标注类别计算的物体召回。按图像聚合分子与分母后重算比例，并与上游 `compute_chair` 核对。[CHAIR 原论文](https://aclanthology.org/D18-1437/) · [固定评估代码](https://github.com/antgroup/Revis/blob/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc/utils/chair.py)。
- MME 使用 `d6c9023f017b564f7b3ccccf5348166bce8fdbcd` 的四个 parquet，均核对 SHA-256。已冻结 2,374 题、1,187 个同图问题组、1,177 张去重后的图片，覆盖 14 个子任务。清单 SHA-256 为 `ff852fe704e9272b6f15b7e90f1d0a454ea4f7a3f601df20435b52f9ccf0caf2`。[固定 MME 快照](https://huggingface.co/datasets/lmms-lab-encoder/MME/tree/d6c9023f017b564f7b3ccccf5348166bce8fdbcd)。
- HulluEdit 使用 `6bc38b2a89dcae5be5681b949bf2b1272ad291d4` 的 `hulluedit/steer.py` 和原版 LLaVA 包装。作者配置的 64 token 采样完成 8/8 题冒烟，实际模型 dtype 为 FP16，运行使用其自带 Transformers 4.31.0。首次加载因统一框架提前导入了另一套 Transformers 被阻止，改用隔离的原生导入后通过。同包装、同提示、同解码的禁用编辑组用于正式的独立对照表。[HulluEdit 源码](https://github.com/VioAgnes/HulluEdit/tree/6bc38b2a89dcae5be5681b949bf2b1272ad291d4)。
- VCD 使用 `d6568ff81b8fd306a49e630df44f2db5c2300191` 的扩散噪声与对比解码规则，参数为噪声步 500、`α = 1.0`、`β = 0.1`。在同一 HF 模型上用两个独立 KV cache 跟踪同一生成前缀，8/8 GPU 冒烟完成，`α = 0` 逐 token 对齐原模型。[VCD 源码与许可](https://github.com/DAMO-NLP-SG/VCD/tree/d6568ff81b8fd306a49e630df44f2db5c2300191)。
- 2026 年 12 月 14 日复查 BRACS，仓库页面显示为空，Git 远端无引用。[BRACS 仓库](https://github.com/mr-perplexed/bracs) · [论文](https://aclanthology.org/2026.emnlp-main.1662/)。

## 已完成的正式图对

40 对图像共 80 条问题。以下各组覆盖率均为 80/80，均无解析失败或拒答。每个置信区间用 40 个图对做 10,000 次成对重采样。

| 方法 | 两图均对 / 正确翻转 | 原本两图均对后误改 | 相对原模型差值及 95% 区间 |
| --- | ---: | ---: | ---: |
| 原模型 | 30/40 | 0/30 | — |
| REVIS 公式版 | 30/40 | 0/30 | 0 pp［0，0］ |
| REVIS 仓库版 | 30/40 | 0/30 | 0 pp［0，0］ |
| 无保护、本图、错配图、同秩随机、严格保护、固定幅度、秩 4 与秩 16 | 各 30/40 | 各 0/30 | 各 0 pp［0，0］ |
| VCD greedy | 26/40 | 4/30 | −10 pp［−20，−2.5］ |

本图保护和 REVIS 公式版的两图均对率差值为 0 个百分点，95% 区间为［0，0］。本图、错配图、同秩随机和无保护组各在 prefill 写回 4 次、解码写回 1 次，严格保护写回 0 次。正式解码以逐位相同的实际 FP16 写回作为共享依据，图对的核心组和四项消融共保存 800 条方法输出，执行 148 次完整 GPU 生成。共享路径先用 8 条冻结图对问题、六组共 48 条输出与独立 GPU 生成核验。效率测量独立运行各方法。

## CHAIR 原模型基线

500/500 张图生成成功，空答 0。CHAIRi 为 14.69%（519/3,533 个提及），CHAIRs 为 49.40%（247/500 条），实例类别召回为 81.34%（1,199/1,474）。平均长度为 83.34 词、107.40 token。基线由已验收的 `f16ed56` 运行，使用固定 CHAIR 类核对了总体比率。

## 独立 GPU 效率测量

RTX 4080 SUPER 上按配置从 Adversarial 取 32 张图，每组另用 5 张图预热。每次生成固定 16 token，batch 1、FP16，CUDA 同步首 token 与生成结束。首 token 延迟从模型生成入口起计，各组独立前向，原模型保留只读审计 hook。建基耗时在缓存填充时单独记录，32 张图的秩 16 缓存 SVD 中位数为 80.52 毫秒，包含 SVD 的首次 prefill 及单 token 生成共 192.04 毫秒。下表速度和延迟均为中位数，运行覆盖率各为 32/32。

| 方法 | 首 token 毫秒 | 解码 token/s | 峰值 CUDA 分配 GiB | prefill 写回 / 候选 | 解码写回 / 候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原模型 | 108.41 | 39.92 | 13.590 | 0/0 | 0/0 |
| REVIS 公式 | 111.72 | 36.32 | 13.590 | 5/5 | 30/30 |
| 无保护最小修正 | 108.52 | 39.51 | 13.590 | 3/5 | 2/9 |
| 本图保护 | 108.49 | 40.08 | 13.590 | 3/5 | 2/9 |
| 错配图保护 | 108.23 | 40.03 | 13.590 | 3/5 | 2/9 |
| 随机基保护 | 111.91 | 40.01 | 13.606 | 3/5 | 2/9 |
| 严格保护 | 108.24 | 40.11 | 13.608 | 0/5 | 0/9 |
| 仿射固定幅度 | 108.13 | 40.07 | 13.608 | 5/5 | 9/9 |

本图组 prefill 候选中 0/5 位移不可达、2/5 实际写回拒绝。后续解码候选中 3/9 位移不可达、4/9 实际写回拒绝。细分原因及 P90 计时见 `stage6-efficiency/efficiency.json`。

## HulluEdit 原生包装下的 Adversarial 对照

沿用官方 HulluEdit 的编辑器、输入模板与原版 LLaVA checkpoint。两组共享 5 token greedy 设置，原生对照从最终语言模型隐藏状态直接读出。输入文件与 3,000 道官方题逐项对齐，答案用统一规则重新解析。两组均成功生成 3,000 题，无拒答或解析失败。因原版 LLaVA 包装与主实验的 Hugging Face 包装不同，独立报告配对差值。

| 方法 | Accuracy | F1 | Recall | FPR | Yes 比例 | 纠错 | 误改 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原包装 LLaVA | 81.70% | 83.07% | 89.80% | 26.40% | 58.10% | 0/549 | 0/2,451 |
| HulluEdit 仓库版 | 81.90% | 83.17% | 89.47% | 25.67% | 57.57% | 19/549 | 13/2,451 |

按 500 个图像簇做 10,000 次成对 bootstrap，HulluEdit 相对自己的对照，F1 差值为 +0.10 个百分点，95% 区间［−0.20，+0.41］。Accuracy 差值为 +0.20 个百分点，95% 区间［−0.17，+0.57］。生成来自 `2f44261` 的独立工作树，配置、有效 dtype、原模型权重摘要及原始结果保存在 `stage6-hulluedit/`。

## 产物索引

以下目录位于 `/root/autodl-tmp/outputs/visualsteering/`。模型、原始结果、缓存和日志留在 AutoDL。

| 目录 | 用途 |
| --- | --- |
| `stage6-formal` | 原始固定协议 CHAIR 基线、评分汇总、正式队列日志 |
| `stage6-shared` | 核心组和共享写回的逐样本运行结果 |
| `stage6-external` | REVIS 仓库版与 VCD 正式输入及结果 |
| `stage6-extensions` | 补充消融、描述长度敏感性和 MME |
| `stage6-efficiency` | 同一批样本上独立运行的建基、首 token 与解码效率 |
| `stage6-hulluedit` | HulluEdit 编辑组与其原包装对照 |

[运行与评分命令](../README.md#阶段-6--正式评测) · [阶段 6 固定配置](../configs/stage6.json)。本记录当前覆盖正式图对、CHAIR 原模型、效率测量及 HulluEdit 原生包装的正式 Adversarial 对比，其他结果随正式队列补齐。
