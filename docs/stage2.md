# 阶段 2 验收记录

运行目录 ID 为 `stage2-coco-llava`。清单由提交 `4a8922d9a9ebed3e5040dcfd0c5167878df2e1ce` 生成，GPU 运行来自 `62506c2f638bf415702c591f687339cc98104c63`，探针运行来自 `baaa47af8ecc40158a5d8ada4d448720e6b36508`。三次记录对应干净工作区。期望清单和向量哈希、运行来源及拟合阈值见 [阶段 2 阈值配置](../configs/stage2-thresholds.json)。

## 数据冻结

| 清单 | 图像 | 行数 | 本阶段用途 |
| --- | ---: | ---: | --- |
| `extraction.jsonl` | 100 | 100 对描述 | 计算视觉和语言先验差分 |
| `calibration.jsonl` | 500 | 1,000 | 按同一清单前缀依次尝试 100、300、500 张 |
| `development.jsonl` | 200 | 400 | 独立 POPE 风格门控诊断 |
| `development-pairs.jsonl` | 80 | 80 | 开发集内的 40 对同题异图 |
| `development-captions.jsonl` | 20 | 20 | 开发集内冻结的自由描述图片 |
| `coco_pope_{random,popular,adversarial}.json` | 500 | 9,000 | 官方三组测试，每组 3,000 题 |
| `chair-test.jsonl` | 500 | 500 | 与 POPE 图像隔离的 COCO val2014 测试子集 |

种子 42。100 对描述来自 REVIS 固定提交的 `data/OH_sampled_data_100.json`，逐条核对了 COCO train2014 图像 ID。校准和开发图片排除 REVIS 提取图与原作者公开校准图。Yes 取非 crowd 的实例标注，No 从该图全部实例标注中缺席的类别选择。难负例按其他训练图片上的已标注类别共现排序，从前 8 项固定种子抽取。No 表示 COCO 标注缺席，可能包含标注遗漏。图对共享逐字相同的问题，并按其他已标注类别的 Jaccard 相似度选负图。40 对内部共用 80 张不同图。描述清单带 COCO caption annotation IDs。[REVIS 数据](https://github.com/antgroup/Revis/tree/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc/data)

从 AutoDL 公共盘的 COCO 2014 图像压缩包按需读取 1,800 张图片。标注 ZIP 取自上海交大镜像，SHA-256 为 `031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009`，与公开 COCO 2014 参考校验值一致。五个主集合逐对检查图像 ID 和图像 SHA-256，10 对交集均为空，缺图为 0。另行重算了 1,800 张图片的 SHA-256，并从实例标注复核全部问答和图对标签。POPE 三组保留原文件字节，三组共用的 500 张图按一个测试集合检查隔离。[COCO 官方下载清单](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm) · [上海交大镜像](https://scidata.sjtu.edu.cn/records/7rp0x-d6e31) · [参考校验值](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco_captions.txt)

各研究 JSONL 行含 `id`、`image_id` 和 `image`。`image` 相对于运行目录下的 `images/`。问答行带 `text`、`label`、`category_id`，图对另带 `pair_id`，提取行用 `correct`、`hallucinated`。`manifests/pope-test.jsonl` 提供汇合后的相对图片路径。测试集状态为已冻结。

## 真实模型方向提取

LLaVA-1.5-7B-HF 沿用阶段 1 的固定 revision 和 processor，在 RTX 4080 SUPER 上用 FP16、batch 1 运行。每对描述有四次前向，复核了全部 400 个读出位置。模板使用模型的 `USER`/`ASSISTANT` 格式，随后接给定描述和实际结束标记。无图条件移除图像占位，两类模板都在实际 EOS ID `2` 读出每个 decoder block 的末位。例 `extract:195716` 的有图正确、无图正确、无图幻觉、无图拒答零基读出位置分别是 `714`、`135`、`65`、`27`，图像 token 数分别是 `576`、`0`、`0`、`0`。`extraction-summary.json` 保存实际模板与 token 证据。[REVIS 论文](https://proceedings.mlr.press/v306/wu26at.html)

在 FP64 中分别计算 `v_raw = mean(h_image_correct − h_no_image_correct)` 和 `v_prior = mean(h_no_image_hallucinated − h_no_image_refusal)`，再从 `v_raw` 减去其在 `v_prior` 上的投影。`directions.pt` 保存 FP32 的 raw、prior、visual 和单位视觉方向，形状 `[32, 4096]`。100 对全部成功，视觉方向范数范围为 `0.4131–18.4238`，跨层最大 `|cos(w, v_prior)| = 5.55×10⁻⁹`。本次方向的张量行索引直接使用零基 decoder block 编号。阶段 1 的上游公开向量仍用于复现对照。

## 校准及开发集诊断

原模型只接收图和问题，最多贪心生成 5 个 token。校准读取首 token 生成前的前缀末位 decoder 输出，抽查实际 token ID 为 `29901`。TP/TN 为事实组，FP 为幻觉组。FN、无法解析、运行失败各自计数。各层的 AUROC 和经验 FPR≤10% 召回分别按 FP 对事实组、FP 对 TN 计算。[逐层表](stage2-layers.csv)

| 样本范围 | TP | TN | FP | FN | 未解析 | 失败 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 校准 100 张、200 题 | 87 | 88 | 12 | 13 | 0 | 0 | 低于预设 FP≥20 门槛，扩到 300 张 |
| 校准 300 张、600 题 | 271 | 270 | 30 | 29 | 0 | 0 | 最深正差为零基第 22 层，`Δ=0.001469` |
| 开发 200 张、400 题 | 181 | 177 | 23 | 19 | 0 | 0 | 两个固定门控的 FP/TN 区分均判定失败 |
| 开发图对 40 对、80 题 | 39 | 36 | 4 | 1 | 0 | 0 | 35 对两图均答对，40 对可解析 |

校准 300 张时的最大正差层为第 15 层，`Δ=0.008160`，作为记录中的备选层。第 22 层余弦阈值 `τ=0.03648006475788841` 来自 TP/TN 的 `−cos(h,v_visual)` 第 90 百分位，用 `risk>τ` 触发。仿射阈值 `θ=−3.1340795198009275` 来自同一事实组的 `wᵀh` 第 10 百分位，用 `B(h)=wᵀh−θ<0` 触发。`τ` 与 `visual` 绑定，`θ` 与同层 `unit_visual` 绑定。已通过复核原始状态和事实组分位数验证两套阈值。500 张为预留上限，校准在 300 张停止。

| 第 22 层固定分数 | 校准 FP 对 TP/TN AUROC | 校准 FP 对 TN AUROC | 开发 FP 对 TN AUROC | 开发 FPR≤10% 召回 | 开发固定阈值 TP / TN / FP / FN 触发数 |
| --- | ---: | ---: | ---: | ---: | --- |
| REVIS 余弦风险 | 0.580 | 0.479 | 0.336 | 8.70% | 11 / 28 / 3 / 5 |
| 仿射负点积风险 | 0.649 | 0.620 | 0.442 | 17.39% | 24 / 22 / 4 / 4 |

余弦风险在校准集混合 TP 和 TN 时呈正差，限制在 GT 为 No 后 AUROC 已接近 0.5。仿射分数的符号跨集合反转。校准时 FP 和 TN 的平均 `wᵀh` 分别是 `−2.812`、`−2.652`，开发时分别是 `−2.541`、`−2.669`。这使校准时观察到的低分方向在独立开发集失效。图对子集只有 4 个 FP，报告保留其单独估计。主层与两个阈值保留为校准候选，开发诊断用于记录外推失败。

作为追加诊断，用校准集 GT 为 No 的 FP/TN 均值差构造线性探针，阈值匹配仿射门控在校准 TN 的 `29/270` 次触发。开发 FP/TN AUROC 为 `0.998`，触发 `23/23` FP、`12/177` TN、`181/181` TP 和 `9/19` FN。以模型实际答 Yes 或 No 作为分组时，AUROC 为 `0.9995`。探针主要读出了模型即将作出的 Yes/No 决定，所有正确 Yes 也会触发。探针保留为诊断对照，主层与阈值沿用原先拟合值。

## 复跑及产物

运行 [README 的阶段 2 命令](../README.md#阶段-2--重算方向及校准)。`inputs.json`、`images.json`、`data-report.json` 与 `manifest-audit.json` 保存清单来源、图像指纹和复核。`extraction-summary.json` 记录方向诊断，`calibration-attempts.json` 保留各批次决策，`development*-summary.json` 和 `probe-summary.json` 保存独立诊断。逐样本结果保存在同目录的 `*-scores.jsonl`，缓存激活保存在 `cases/`。校准和开发峰值已分配显存均为约 13.57 GiB。
