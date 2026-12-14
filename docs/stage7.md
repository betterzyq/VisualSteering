# 阶段 7 · 结论与复现

[正式结果与覆盖率](stage6-final.md) · [复跑命令](../README.md#阶段-6--正式评测)

固定 128 token 时，本图、原模型和 REVIS 公式的 CHAIRi 分别为 14.67%、14.69% 和 14.88%。本图相对 REVIS 公式的差值为 -0.22 个百分点，95% 区间［-0.67，+0.23］。实例类别召回分别为 81.34%、81.34% 和 81.48%。
本图与原模型的同题图对均对数分别为 30/40 和 30/40。MME 总分分别为 1770.29 和 1770.29，差值的 95% 区间为［+0.00，+0.00］。
相对原模型，CHAIRi 差值为 -0.02 个百分点，95% 区间［-0.17，+0.10］。Adversarial 的 F1 差值为 +0.00 个百分点，95% 区间［+0.00，+0.00］。在这些测试中，召回、图对和通用能力的汇总值保持稳定，尚无可靠证据表明本图保护降低了幻觉率。

## 仓库版 REVIS 与描述长度

相同的 128 token 上限下，REVIS 仓库版的 CHAIRi 为 4.18%，实例类别召回为 52.24%，平均长度为 31.15 词，原模型为 83.34 词。239 张图的实例类别召回下降，0 张上升。
仓库版有 500 条生成了结束符，其中 495 条更早结束。444 条在结束符之前与原模型的前缀逐 token 相同。幻觉率下降伴随明显的描述缩短和召回损失。仓库版使用作者向量、阈值与全位置 hook，和公式版分开报告。

## 长度敏感性

| 上限 | 方法 | 平均词数 | CHAIRi | 实例类别召回 | 解码候选位置 | 解码写回 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | baseline | 49.60 | 6.18% | 65.26% | 0 | 0 |
| 64 | image-protected | 49.58 | 6.18% | 65.20% | 4537 | 1119 |
| 128 | baseline | 83.34 | 14.69% | 81.34% | 0 | 0 |
| 128 | image-protected | 83.12 | 14.67% | 81.34% | 10303 | 2294 |
| 256 | baseline | 84.96 | 14.71% | 81.55% | 0 | 0 |
| 256 | image-protected | 84.71 | 14.69% | 81.55% | 10632 | 2349 |

64 token 时幻觉率和真实物体召回都下降。长度敏感性实验统计实际生成位置，未将复用前缀的耗时计入效率测量。

## 机制对照

- chair 的 CHAIRi，本图相对 `unprotected-min` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- chair 的 CHAIRi，本图相对 `mismatch-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- chair 的 CHAIRi，本图相对 `random-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- adversarial 的 f1，本图相对 `unprotected-min` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- adversarial 的 f1，本图相对 `mismatch-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- adversarial 的 f1，本图相对 `random-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- pairs 的 both_correct_rate，本图相对 `unprotected-min` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- pairs 的 both_correct_rate，本图相对 `mismatch-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- pairs 的 both_correct_rate，本图相对 `random-protected` 为 +0.00 个百分点，95% 区间［+0.00，+0.00］。
- adversarial 共 413 次首位置触发，四组共同写回 158 次，其中位移范数差在最大范数 10% 以内的有 158 次。相对于无保护、错配图、随机基，本图的整条输出 token 相同数依次为 3000、3000、3000，各比较均有 3000 条。
- chair 共 228 次首位置触发，四组共同写回 109 次，其中位移范数差在最大范数 10% 以内的有 109 次。相对于无保护、错配图、随机基，本图的整条输出 token 相同数依次为 500、500、500，各比较均有 500 条。
- pairs 共 14 次首位置触发，四组共同写回 4 次，其中位移范数差在最大范数 10% 以内的有 4 次。相对于无保护、错配图、随机基，本图的整条输出 token 相同数依次为 80、80、80，各比较均有 80 条。

四组在三个测试集上逐 token 一致，未观察到本图基带来的独立行为收益。判断只覆盖本次冻结设置。

## 约束与实际写回

相同输入的首位置用于检查软预算是否解除了严格限制。之后的位置使用各自的生成轨迹，轨迹计数按各方法的实际写回位置统计。

| 子集 | 软预算写回且严格组因视觉预算拒绝 | 对应原本正确后误改 | 同前缀最大投影变化 | 全轨迹写回次数 | 全轨迹最大投影变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| adversarial | 158 | 0 | 0.130794 | 180 | 0.130794 |
| chair | 109 | 0 | 0.114734 | 2403 | 0.165141 |
| pairs | 4 | 0 | 0.0902956 | 5 | 0.0902956 |

CHAIR 中，本图组新增幻觉描述 1 条，纠正 1 条。正式评分对所有接受的本图 FP16 写回逐一核验总位移、视觉投影与边界。
表中 CHAIR 的误改指原先无幻觉、首位置满足上述条件且最终产生幻觉的描述。同一描述还可能经历后续写回，归组无法证明首位置单独导致了误改。

## 效率

32 张图的 SVD 中位数为 80.52 毫秒，建基后原模型和本图的首 token 分别为 108.41 与 108.49 毫秒，解码中位数分别为 39.92 与 40.08 token/s。该测量的在线时间包含投影与模型前向，实验记录了各自的触发次数和候选不可达率。

另用相同 32 张图回放，逐项执行 CUDA 同步并验证 token 和干预轨迹。首位置和解码位置扣除控制器后的其余前向中位数各为 106.52 和 24.38 毫秒。498 个普通位置的控制器中位数为 0.260 毫秒，14 个候选位置为 2.010 毫秒，其中求解中位数 0.832 毫秒，写回审计 0.599 毫秒。未进入审计的候选按零计。
前向占每步耗时的大部分。建基成本按图发生，在线求解集中于触发位置。控制器含门控、子空间求解和审计，其余前向包含状态拷贝和 hook 的其他操作。分项计时含额外同步开销，各项中位数不能直接相加。

## 逐样本案例

- 本图保护在 `chair:519558` 的描述中新增了标注未支持的类别 `vase`。
- 本图保护在 `chair:505942` 的描述中消除了标注未支持的类别 `handbag`。
- adversarial 的 `adversarial:3` 因严格视觉预算拒绝，软预算接受后的投影变化为 0.0213174。
- chair 的 `chair:232865` 因严格视觉预算拒绝，软预算接受后的投影变化为 0.0270064。
- pairs 的 `test-pair:017:304240:no` 因严格视觉预算拒绝，软预算接受后的投影变化为 0.0902956。

以下计数以方法和问题为单位。漏报与未触发同时出现只能说明门控未能纠正这次错误，无法据此断言放宽门控会纠正错误。

- 成功纠错 共 72 条。`adversarial:787` 标注 `yes`，原模型 `no`，`revis-formula` 输出 `yes`。 `adversarial:1829` 标注 `yes`，原模型 `no`，`revis-formula` 输出 `yes`。 `adversarial:36` 标注 `no`，原模型 `yes`，`vcd-greedy` 输出 `no`。 `adversarial:77` 标注 `yes`，原模型 `no`，`vcd-greedy` 输出 `yes`。
- 正确答案被误改 共 124 条。`adversarial:1350` 标注 `no`，原模型 `no`，`revis-formula` 输出 `yes`。 `adversarial:1468` 标注 `no`，原模型 `no`，`revis-formula` 输出 `yes`。 `adversarial:16` 标注 `no`，原模型 `no`，`vcd-greedy` 输出 `yes`。 `adversarial:60` 标注 `no`，原模型 `no`，`vcd-greedy` 输出 `yes`。
- 未写回且漏报正例 共 300 条。`adversarial:17` 标注 `yes`，原模型 `no`，`image-protected` 输出 `no`。 `adversarial:23` 标注 `yes`，原模型 `no`，`image-protected` 输出 `no`。 `adversarial:35` 标注 `yes`，原模型 `no`，`image-protected` 输出 `no`。 `adversarial:39` 标注 `yes`，原模型 `no`，`image-protected` 输出 `no`。
- 幻觉未触发门控 共 139 条。`adversarial:8` 标注 `no`，原模型 `yes`，`image-protected` 输出 `yes`。 `adversarial:36` 标注 `no`，原模型 `yes`，`image-protected` 输出 `yes`。 `adversarial:42` 标注 `no`，原模型 `yes`，`image-protected` 输出 `yes`。 `adversarial:50` 标注 `no`，原模型 `yes`，`image-protected` 输出 `yes`。

| 图对 | 问题 | 图像 | 标注 | 原模型 | 本图保护 | 严格保护 |
| --- | --- | --- | --- | --- | --- | --- |
| test-pair:017 | Is there a bus in the image? | 300303 | yes | yes | yes | yes |
| test-pair:017 | Is there a bus in the image? | 304240 | no | no | no | no |
| test-pair:024 | Is there a person in the image? | 490491 | yes | yes | yes | yes |
| test-pair:024 | Is there a person in the image? | 574242 | no | no | no | no |
| test-pair:027 | Is there a potted plant in the image? | 29449 | yes | no | no | no |
| test-pair:027 | Is there a potted plant in the image? | 161720 | no | no | no | no |
| test-pair:037 | Is there a dog in the image? | 463534 | yes | yes | yes | yes |
| test-pair:037 | Is there a dog in the image? | 437664 | no | no | no | no |

本地 `stage7/cases.json` 保留案例的原始预测、写回事件和拒绝原因，`stage7/provenance.json` 将每张评分表关联到实际生成提交、checkpoint、清单与逐样本文件哈希。
正式评分提交为 `f0b1652523ef99862d1a0350182b78fc9992f1fe`。阶段 5 的图像证据特异性判据未通过，本阶段沿用单模型实验范围。
