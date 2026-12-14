# 阶段 6 · 正式评测结果

[运行说明与外部对照](stage6.md) · [复跑命令](../README.md#阶段-6--正式评测)

| 数据集 | 方法 | 成功 / 样本 | 指标 |
| --- | --- | ---: | --- |
| chair | affine-fixed | 500/500 | CHAIRi 14.69% · CHAIRs 49.20% · object_recall 81.34% |
| chair | baseline | 500/500 | CHAIRi 14.69% · CHAIRs 49.40% · object_recall 81.34% |
| chair | chair-256-baseline | 500/500 | CHAIRi 14.71% · CHAIRs 49.40% · object_recall 81.55% |
| chair | chair-256-image-protected | 500/500 | CHAIRi 14.69% · CHAIRs 49.40% · object_recall 81.55% |
| chair | chair-64-baseline | 500/500 | CHAIRi 6.18% · CHAIRs 19.00% · object_recall 65.26% |
| chair | chair-64-image-protected | 500/500 | CHAIRi 6.18% · CHAIRs 19.00% · object_recall 65.20% |
| chair | image-protected | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | image-r16 | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | image-r4 | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | image-strict | 500/500 | CHAIRi 14.69% · CHAIRs 49.40% · object_recall 81.34% |
| chair | image-uncentered | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | mismatch-protected | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | random-protected | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| chair | revis-formula | 500/500 | CHAIRi 14.88% · CHAIRs 50.00% · object_recall 81.48% |
| chair | revis-repo | 500/500 | CHAIRi 4.18% · CHAIRs 9.00% · object_recall 52.24% |
| chair | unprotected-min | 500/500 | CHAIRi 14.67% · CHAIRs 49.40% · object_recall 81.34% |
| pairs | affine-fixed | 80/80 | both_correct_rate 75.00% |
| pairs | baseline | 80/80 | both_correct_rate 75.00% |
| pairs | image-protected | 80/80 | both_correct_rate 75.00% |
| pairs | image-r16 | 80/80 | both_correct_rate 75.00% |
| pairs | image-r4 | 80/80 | both_correct_rate 75.00% |
| pairs | image-strict | 80/80 | both_correct_rate 75.00% |
| pairs | image-uncentered | 80/80 | both_correct_rate 75.00% |
| pairs | mismatch-protected | 80/80 | both_correct_rate 75.00% |
| pairs | random-protected | 80/80 | both_correct_rate 75.00% |
| pairs | revis-formula | 80/80 | both_correct_rate 75.00% |
| pairs | revis-repo | 80/80 | both_correct_rate 75.00% |
| pairs | unprotected-min | 80/80 | both_correct_rate 75.00% |
| pairs | vcd-greedy | 80/80 | both_correct_rate 65.00% |
| adversarial | affine-fixed | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | baseline | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | image-protected | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | image-r16 | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | image-r4 | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | image-strict | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | image-uncentered | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | mismatch-protected | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | random-protected | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | revis-formula | 3000/3000 | f1 82.55% · recall 78.87% · fpr 12.20% |
| adversarial | revis-repo | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | unprotected-min | 3000/3000 | f1 82.53% · recall 78.73% · fpr 12.07% |
| adversarial | vcd-greedy | 3000/3000 | f1 81.29% · recall 79.93% · fpr 16.73% |
| random | baseline | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| random | image-protected | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| random | mismatch-protected | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| random | random-protected | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| random | revis-formula | 3000/3000 | f1 86.63% · recall 78.87% · fpr 3.20% |
| random | revis-repo | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| random | unprotected-min | 3000/3000 | f1 86.55% · recall 78.73% · fpr 3.20% |
| popular | baseline | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| popular | image-protected | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| popular | mismatch-protected | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| popular | random-protected | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| popular | revis-formula | 3000/3000 | f1 84.96% · recall 78.87% · fpr 6.80% |
| popular | revis-repo | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| popular | unprotected-min | 3000/3000 | f1 84.90% · recall 78.73% · fpr 6.73% |
| MME | baseline | 2374/2374 | 感知 1483.15 · 认知 287.14 · 总分 1770.29 |
| MME | image-protected | 2374/2374 | 感知 1483.15 · 认知 287.14 · 总分 1770.29 |
| MME | revis-formula | 2374/2374 | 感知 1482.26 · 认知 287.14 · 总分 1769.41 |
| Adversarial 独立原生包装 | hulluedit-repo | 3000/3000 | F1 83.17% |
| Adversarial 独立原生包装 | native-llava-original | 3000/3000 | F1 83.07% |

表内各组生成失败率均为 0。效率测量另用 32 张图，8 组均为 32/32。成对区间按图像或图对簇重采样 10,000 次，MME 分层指标在每次抽样后按子任务重新计算，见 `stage6-formal/mme-intervals.json`。

本图保护相对 REVIS 公式的 CHAIRi 差值为 -0.22 个百分点，95% 区间［-0.67，+0.23］。
评分提交为 `f0b1652523ef99862d1a0350182b78fc9992f1fe`。本地 `stage7/provenance.json` 保存各组生成提交、模型、清单与结果 SHA-256。
主表、消融表、原生 HulluEdit 对照、效率表和逐项成对统计均保存于 AutoDL。
