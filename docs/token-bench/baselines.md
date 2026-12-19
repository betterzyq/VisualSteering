# 基线来源和可比范围

## 这次的 325 张训练图

两种基线使用同一份 LLaVA-1.5-7B HF 权重、同一个提示模板和同一组原图。视觉读出器是本方法的额外组件。统一使用贪心解码，最多 128 个 token。不能将这些开发集数字写成复现官方排行榜的结果。

* [REVIS 原文](https://arxiv.org/pdf/2602.11824)附录 C.3 为 LLaVA-1.5 指定倒数第二层和强度 1.1。[作者入口](https://github.com/antgroup/Revis/blob/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc/main_all_visual_only.py#L223-L246)用模块索引加一取向量。本轮分别运行[脚本默认设置](https://github.com/antgroup/Revis/blob/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc/main_all_visual_only.py#L443-L449)的索引 27、键 28、强度 2.5，以及索引 30、键 31、强度 1.1。两组均用 [MADRSteeringHook_visual_only](https://github.com/antgroup/Revis/blob/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc/steering_utils/llm_layers.py)，覆盖 prefill 在内的所有输入位置。仓库校准目录只有 Qwen 结果，均保留默认 τ=0.2、γ=1。L31 仅表示借用了论文层和强度，未重建其事实样本校准。
* [HulluEdit 原文](https://arxiv.org/pdf/2602.22727)的本轮适配沿用作者 [CHAIR 参数](https://github.com/VioAgnes/HulluEdit/blob/6bc38b2a89dcae5be5681b949bf2b1272ad291d4/configs/chair_llava15_7b_nullu.yaml)，锚点 24，证据与先验秩为 8 和 1，κ=0.35，混合系数为 0.30。沿用[单层贪心分支](https://github.com/VioAgnes/HulluEdit/blob/6bc38b2a89dcae5be5681b949bf2b1272ad291d4/hulluedit/engines/llava7b.py#L175-L304)的文本状态累计方式，图像边界依据本机早期补丁按真实图像占位确定，本次实际起点为 5。作者的 Nullu CHAIR 设置使用 3 束和 64 token，本轮采用上面的统一设置。
* HulluEdit 调用作者的[子空间估计和编辑函数](https://github.com/VioAgnes/HulluEdit/blob/6bc38b2a89dcae5be5681b949bf2b1272ad291d4/hulluedit/steer.py)。为加速加权 PCA，保留权重计算和中心化，令加权矩阵为 $Y$，改求 $YY^\top$ 的前几个特征向量 $u$ 并归一化 $Y^\top u$。有限精度下两条计算路径可能选出不同的 token。总计 34,618 步，其中 1,383 步复算原 SVD，4 次首选不一致，已在生成当步使用原解。复算样本含近并列，不能据此无偏估计所有位置的分歧率。未逐步保证官方原解一致。

## 本机较早的汇总

这些数字仅用于确认既有结果的来源。没有重新读取官方评测逐题数据。以下两列取自不同引擎和输出档案，不能直接对两列作配对显著性推断，也没有用于本轮方法调参。

| POPE | 12 月 7 日 HulluEdit 原生版 F1 | 阶段六 REVIS 仓库版 F1 |
|---|---:|---:|
| Random | 90.71%（2,910） | 86.55%（3,000） |
| Popular | 87.74%（3,000） | 84.90%（3,000） |
| Adversarial | 83.20%（3,000） | 82.53%（3,000） |

HulluEdit 来源为 level2_pope_summary.json，已按混淆矩阵核对计数。另有阶段六原生 Adversarial 回执，F1 83.17%，与上述较早记录区分。REVIS 来自阶段六 formal-main.csv。阶段六另外 500 图完整生成，REVIS 仓库版 CHAIRi / CHAIRs / 召回为 4.18% / 9.00% / 52.24%，项目公式版为 14.88% / 50.00% / 81.48%。该公式版与本轮作者 hook 的 L31 适配是不同实现。见[阶段六报告](../stage6-final.md)。
