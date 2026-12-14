# 来源与运行索引

## 来源

| 来源 | 固定版本与许可 | 用途 |
| --- | --- | --- |
| [REVIS](https://github.com/antgroup/Revis/tree/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc) | `75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc` · Apache-2.0，见 `LICENSE.txt` | 对照原生入口 `main_all_visual_only.py`、层校准 `layer_select.py`、方向提取 `steering_utils/vector_calculator.py`、层定位和风险门控 `steering_utils/llm_layers.py`。 |
| [GSCSteer](https://github.com/betterzyq/manifold_odesteer/tree/8cdadbee5c4ca186925cab63b19f80ce8f7d5924) | `8cdadbee5c4ca186925cab63b19f80ce8f7d5924` · checkout 和 `pyproject.toml` 中未找到许可声明 | 核对 `src/odesteer/steer/_manifold.py::project_vector_field` 的低秩投影、`data/extract_manifold.py::compute_vk_from_X` 的右奇异向量、`src/odesteer/lm/_huggingface_lm.py` 的 `steer_hook_func` 及 `_extract_and_set_hidden`、`scripts/repro/run_multi_seed_grid.py` 的运行索引。 |
| [LLaVA 模型](https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/b234b804b114d9e37bb655e11cbbb5f5e971b7a9) | `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` · Llama 2 Community License | 本地加载 Hugging Face 版模型及同 revision 的图像 processor、tokenizer 和 chat template。 |
| [POPE](https://github.com/RUCAIBox/POPE/tree/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco) | `08d957b917e5a378a2f99d35b6293c536a66298b` · 仓库为 MIT License，COCO 图片按数据集条款使用 | `output/coco/coco_pope_{random,popular,adversarial}.json`。三个文件各有 3,000 道题，逐行保存一个 JSON 对象。 |

阶段 0 的检测脚本为独立实现。源码参考在仓库外的测试磁盘上以只读 checkout 保存。

REVIS 的 `vector/llava15_none_image.pt` 含 `0` 到 `32` 的键，已核验的 `visual` 是 4,096 维 FP32 张量。实际推理和校准均用零基 decoder block 编号加一取键。推理逐位置计算 `risk = -risk_gamma * cosine`，以 `risk > tau_low` 触发。层校准从前缀末位取分。向量文件 SHA-256 为 `c130a713856860fdb1f8f1819dff253f84445c4629172502670bd3395905fd4b`。仓库说明将它标为 LLaVA-1.5 向量，未给出生成该文件时的模型 revision。

REVIS README 指定 Transformers ≥4.53.0。固定提交的 `main_all_visual_only.py` 在导入时要求 `qwen_vl_utils`，同时引用该 checkout 中缺失的 `utils/text_halu.py` 与 `utils/mmhal_bench.py`。作者入口的帮助命令已复现 `ModuleNotFoundError: No module named 'qwen_vl_utils'`。阶段 1 的原生入口复现需要记录这些缺项及适配方式。

## 运行记录

每个运行目录保留 `run.json`，记录 Git SHA、工作区是否干净、配置哈希、上游提交、模型 ID 和 revision、环境版本、设备、方法、清单哈希、图像覆盖率以及运行状态。阶段 0 的单题推理同时保存输入问题、图像哈希、解码配置、输入视觉 token 数、生成 token IDs、回答和 CUDA 峰值显存。失败记录包含发生阶段和异常。

各阶段的摘要和复跑命令进入仓库。权重、数据、完整运行记录和凭据留在本机或挂载盘。以阶段回执中的运行目录 ID 查找对应的日志与逐样本产物。

- [阶段 0 验收记录](stage0.md)
- [阶段 1 验收记录](stage1.md)
- [阶段 2 验收记录](stage2.md)
- [阶段 3 验收记录](stage3.md)
- [阶段 4 验收记录](stage4.md)
- [阶段 5 验收记录](stage5.md)
- [阶段 6 正式运行记录](stage6.md)
- [阶段 6 正式结果与覆盖率](stage6-final.md)
- [阶段 7 结论、案例和效率分析](stage7.md)

## 正式实验归档

正式实验沿用[阶段 5 冻结配置](../configs/stage5-frozen.json)。阶段 6 回执提交为 `8706a0a7c212b8c86ecd6e22244905a715c110a0`，阶段 7 回执提交为 `0d515201bfedd32edef5e3897469b37ba97afb56`。两次提交均已核对远端 `research/visual-evidence`。61 组共 103,162 条方法输出，含按协议复用的生成记录。此数量不代表独立样本数。效率实验另计。

下列文件位于 AutoDL 的 `/root/autodl-tmp/outputs/visualsteering/`。生成和评分命令见 [README 阶段 6](../README.md#阶段-6--正式评测)，独立复算和案例提取见 [README 阶段 7](../README.md#阶段-7--结果核对与案例)。

| 内容 | 文件 |
| --- | --- |
| 主表、消融表、HulluEdit 独立对照 | `stage6-formal/formal-main.csv`、`stage6-formal/formal-ablations.csv`、`stage6-formal/formal-native-hulluedit.csv` |
| 覆盖率、逐组指标、分母及 10,000 次成对重采样区间 | `stage6-formal/formal-scores.json` |
| MME 子任务、重采样区间 | `stage6-extensions/mme/mme-scores.json`、`stage6-formal/mme-intervals.json` |
| 独立效率计时、在线分项计时 | `stage6-efficiency/efficiency-table.csv`、`stage7/profile.json` |
| 纠错、误改、拒绝、漏报和四组同题换图 | `stage7/cases.json` |
| 生成与评分提交、模型、数据清单及结果哈希 | `stage7/provenance.json` |
| 干净检出复算结果、核对日志 | `replay/stage6-formal/`、`stage6-formal/logs/stage7-transition.log` |

从阶段 6 回执提交创建独立工作树，通过 40 项单元测试和五组冻结清单校验。对已生成的逐样本结果重新评分，四份正式 CSV 逐字节一致。除评分提交标识外，正式统计 JSON 内容一致。MME 逐条重算，效率实验的原模型和本图组重新执行 GPU 前向并核对 token 和轨迹。未重新生成整套测试集。

本次仅使用一套冻结的方向和校准种子。阶段 5 的图像证据特异性判据未通过，未触发 Qwen 迁移。可选的 AMBER 和额外种子实验未执行。外部对照采用 HulluEdit 与 VCD，BRACS 作者仓库复查情况见[运行记录](stage6.md)。
