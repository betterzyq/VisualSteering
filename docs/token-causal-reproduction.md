# 单 token 干预的复核与复现入口

[实验报告](token-causal/README.md) · [初始协议](token-causal-protocol.md) · [四组消融](token-causal-ablation.md) · [在线复现](token-causal-online.md) · [歧义诊断](token-causal-ambiguity.md)

## 公开汇总复核

只依赖 Python、NumPy 和 Matplotlib 即可从仓库的聚合数据重画图。在仓库根目录运行下列命令，目标目录应可写。输出一个 PDF 和两个 PNG。

```bash
python scripts/tokencausal/figures.py docs/token-causal/aggregate.json figures.pdf
```

arms.csv 每行一种策略，paired.csv 为差值及 95% 区间，比例用小数记录。fit-report 和 review-report 是首道筛查与锁定复核；fit-extra 和 review-extra 为四组消融。online 是从提示开始的生成。diagnostic 开头的是事后拒绝规则，和原实验分列。aggregate.json 另含门槛、计时、动作统计及版本摘要。

## 在已有实验环境复现

保留完整 Git 历史，使用干净的工作树。用 Python 3.10、PyTorch 2.1.2+cu121、Transformers 4.53.3、NumPy 1.26、NLTK 3.9.2、inflect 7.5.0 与本地固定版本权重。BASE 为原项目本地数据根目录，S 为阶段 10 原版 train2014 五批开发缓存目录，E 为第十二轮读出与数据隔离台账所在的完整目录，O 为新的私有输出路径，PUBLIC 为待写入聚合结果的新目录。命令需在输入文件保留且摘要核验一致时运行。逐图数据、训练模型、输出记录和本机资料不随代码公开。

```bash
set -e
umask 077
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
python -m tokencausal.screen prepare "$BASE" "$S" "$E" "$O"
CUDA_VISIBLE_DEVICES=0 python -m tokencausal.screen encode "$BASE" "$S" "$E" "$O"
python -m tokencausal.screen screen "$S" "$O"
for phase in fit review
do
  CUDA_VISIBLE_DEVICES=0 python -m tokencausal.decode "$BASE" "$S" "$O" "$phase"
  python -m tokencausal.measure "$BASE" "$S" "$O" "$phase"
done
for phase in fit review
do
  CUDA_VISIBLE_DEVICES=0 python -m tokencausal.ablate "$BASE" "$S" "$O" "$phase"
  python -m tokencausal.extra "$BASE" "$S" "$O" "$phase"
done
python -m tokencausal.boundary "$BASE" "$S" "$O"
python -m tokencausal.live prepare "$O"
CUDA_VISIBLE_DEVICES=0 python -m tokencausal.live run "$BASE" "$S" "$O"
python -m tokencausal.live_score "$BASE" "$S" "$O"
python -m tokencausal.ambiguity "$BASE" "$S" "$O"
python -m tokencausal.export "$O" "$PUBLIC"
python -m unittest discover -s tests
```

模型前向涉及不同长度、批次和数值后端，微小的浮点差异可能引发贪心续写分叉。原门槛与输出摘要保留在归档中，切勿用公开汇总文件覆盖原始回执。第一轮筛查未通过时不得将复核当作原协议的验证。

## 代码阅读顺序

- screen.first 只在当前位置匹配 ID，solve.runner 只使用当步分布。
- solve.solve、solve.axes 与 solve.check 计算梯度、保护投影和有限步实际验收。
- decode.action 与 decode.continue_ids 用于相同前缀重放。ablate.branch 把无保护分支与直接改词分开。
- live.prepare 从已有图像清单生成严格限定字段的输入。live.run 与 live.batch 不接触历史文本或标注。live.attempt 复算单个当前位置并取出通过验收的 KV 列，live.patch 只写当前列。输入视觉证据已单独提取，在线复现未重复计算它。
- measure、extra、live_score、boundary 与 ambiguity 在生成后评分。未来词界只用于评分或筛查集的歧义统计。所有检查结果都保留在分母中。

协议 97a099c，隔离与读出 63dd7e8，主求解 45a2b2d，评分 42623c6。四组消融协议 d7782d5、执行 bc0eb0e。在线复现协议 b574df6、实现 42b607a。歧义诊断协议 54e2f5b、实现 2fcf1f3。前序依赖 [第十二轮实验说明](view-consistency/README.md) 和[阶段 10 缓存](stage10.md)。
