# 阶段 9 · 终止决策与内容读出

**只替换终止决策，就能在这批新开发图上得到接近仓库版的 CHAIRi 和召回。** 只换内容同样改变了后续长度。旧方法保留为诊断对照，停止旧视觉基调参。下一步单独验证候选支持检测，按准入条件决定是否开发控制器。

| 方法 | CHAIRi | CHAIRs | 实例类别召回 | 平均词数 | 平均去重类别 |
|---|---:|---:|---:|---:|---:|
| 原模型 | 12.90% | 42% | 80.50% | 82.11 | 3.05 |
| REVIS 仓库版 | 1.38% | 3% | 57.09% | 31.22 | 1.72 |
| 仅停止决策 | 1.37% | 3% | 57.45% | 31.66 | 1.74 |
| 仅内容选择 | 10.10% | 33% | 75.53% | 67.49 | 2.68 |
| REVIS 公式版 | 12.45% | 41% | 80.14% | 81.80 | 3.02 |
| 仅 EOS 偏置，匹配召回 | 1.83% | 4% | 57.09% | 28.67 | 1.72 |
| 仅 EOS 偏置，匹配词数 | 2.74% | 5% | 58.16% | 31.14 | 1.77 |

每组 100/100 图。按图片做 10,000 次配对重采样。仅停止减仓库版的 CHAIRi 为 −0.009 个百分点，95% 区间 [−0.076,+0.053]。仅内容减原模型的 CHAIRi 为 −2.80 个百分点 [−5.23,−0.34]，召回为 −4.96 个百分点 [−8.54,−1.66]，长度为 −14.62 词 [−17.32,−11.98]。不能将这些开发结果解释为跨协议结论。

![恒定 EOS 偏置下的召回与物体幻觉率](stage9/curve.png)

[12 组自由描述](stage9/captions.csv) · [固定前缀](stage9/fixed.csv) · [10 组图对](stage9/pairs.csv) · [EOS 扫描](stage9/curve.csv)

## 对照和核验

- COCO train2014 取 100 张描述图及 100 对问题图。300 张图按 ID 和内容哈希与旧实验隔离。额外按 ID 排除作者公开校准图。FP16、eager、batch 1、greedy，描述最多 128 token，QA 最多 5。实例召回分母重新取训练图实例类别，CHAIR 使用固定实例与参考描述并集。
- 8 张冒烟图逐 token 对齐原生 HF 原模型及作者 hook，逐步检查两路 KV 存储独立、清洁路缓存未改写。冒烟在提交前执行，后续修正并列分数的次优词记录，未改变选择规则。100 张关闭干预图也全部与原模型一致。
- 原模型、仓库版、仅停止、仅内容四条轨迹分别运行两个独立 KV。每路都输入该组实际选择的历史词。固定前缀下对照原模型和仓库版，记录未修改 logits 的 EOS 相对最大非 EOS 间隔、相对 logsumexp 的对数优势、前 10 词、非 EOS 前两词、Yes/No 分数。仓库版的首次分歧来自 86 个 EOS、13 个内容词，1 个完全一致。仅内容组有 99 个内容分歧。局部采用原停止决策无法保证路径后续不变。
- 仓库版沿用作者第 27 层、键 28、τ=0.2、α=2.5。公式版保留重算第 22 层、τ≈0.03648、α=1.1。10,618 个固定前缀位置上，作者全位置与仅末位均触发 442 次，新增停止均为 333 次。改用相对步长 1% 后，固定同一组 442 个触发位置，作者、重算和随机单位方向改变两路均继续时的最优词分别为 8、7、3 次，新增停止均为 0。公式版触发 1,979 次，单独报告。
- 仅 EOS 对照沿原模型轨迹按 0 至 30、间隔 0.125 搜索全局常数。匹配召回取 11.875，匹配词数取 11.375。两组独立在线推理均与模拟序列完全一致。匹配和评价共用开发图，未逐图使用真实召回。10 组各 200 条图对问答均无解析失败，双图同时正确均为 75/100。
- 第一次启动问答时配置键名不匹配，在首题前退出。提交 `a9cd9dbdeb5b041abb8210f524c1164cba6ab383` 修复并单列图对协议。未改参数和已经完成的描述组。50 项测试通过。

## 版本及复跑

数据提交 `7192e6b5b237e1642011ae06bfdeac3b8ba3fa9d`，描述与固定前缀 `e805c74b59826bf3e4918f6af945a7da67240fb5`，偏置与评分 `c5e41798764b936706f06d0aa67d027a3357e4f1`。清单 SHA-256 为 `f172a03d556930890c8f8ec8656ef1c3de2db49efb93e04d66c2b5d9a8437c92`，summary.json 为 `bed50192f7b880f6ff624355304e72d973c9bbfdb98d865aa247bd3f0a586da8`。原始数据位于 `/root/autodl-tmp/outputs/visualsteering-v2/stage9`，另有同级 `stage9-smoke`。各组 coverage.json 给出输出哈希。

```bash
D=/root/autodl-tmp
OLD=$D/outputs/visualsteering
PY=$D/visualsteering-env/bin/python
REV=$D/visualsteering-upstream/Revis
S9=$D/outputs/visualsteering-v2/replay9
"$PY" scripts/stage9_data.py --old "$OLD" --revis "$REV" --output "$S9"
args=(--source "$OLD/stage2-coco-llava" --revis "$REV" --data "$S9")
"$PY" scripts/stage9_run.py "${args[@]}" --output "$S9/smoke" --smoke
for suite in caption pairs; do
  "$PY" scripts/stage9_run.py "${args[@]}" --output "$S9/run" --suite "$suite"
done
"$PY" scripts/stage9_run.py "${args[@]}" --output "$S9/run" --arms fixed-last fixed-relative fixed-recomputed fixed-random fixed-formula
"$PY" scripts/stage9_score.py "${args[@]}" --output "$S9/score" --calibrate
"$PY" scripts/stage9_run.py "${args[@]}" --output "$S9/bias" --biases "$S9/score/bias.json" --arms bias-recall bias-words
"$PY" scripts/stage9_score.py "${args[@]}" --output "$S9/score"
```
