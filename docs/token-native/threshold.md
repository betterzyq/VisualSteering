# 一次受限的开发检查

原生三束 500 图，Tilt 引入 6 张新错误、修复 22 张。HulluEdit 分别为 18 和 40 张。若另一仓库的预定比较也不通过，单独在既有 train2014 开发 120 图检验是否因弱证据阈值过低而漏纠。开发结果不入验证主表。

只考察一个参数。弱证据判别从 e < −1 改为 e < 0，惩罚由 max(−3,e+1) 相应改为 max(−3,e)，沿用原有分数校准器的零决策边界。强证据与其余动作均不变。用第十七轮 train_energy 的同一 HF 三束模板、相同顺序及批大小，共用其原模型和 Tilt 的生成回执。上限 240 秒，先在同一进程重放 Tilt 首批确认结果逐条一致。若两项幻觉率未同时降低，实例类别召回下降，或相对原模型引入错误的图片增加，停止该调整。只使用这一候选，不用这里的验证集试第二个阈值。即使通过也只作为后续训练图待确认参数。

```bash
export F="$ROOT/outputs/visualsteering/token-bench/r20261221-01"
timeout 240 env CUDA_VISIBLE_DEVICES=0 python -m tokennative.threshold "$ROOT" "$S" "$F" "$D" "$N" run
python -m tokennative.threshold "$ROOT" "$S" "$F" "$D" "$N" score
python -m tokennative.threshold "$ROOT" "$S" "$F" "$D" "$N" check
```
