# 条件追加 · REVIS 仓库版

在 Tilt 三束组尚未完成且未评分时锁定。若三束实验 Tilt 的 CHAIRi、CHAIRs、DeCo 召回未同时优于 HulluEdit，则运行一次 REVIS 官方仓库比较。若已经同时胜出，停止。REVIS 没有发布固定 CHAIR 面板，采用新抽 100 张 MS COCO val2014，按 captions_val2014.json 的 images 顺序剔除阶段二登记图、阶段六 CHAIR、当前 500 和以往 POPE 面板后，用 Python Random(1223).sample。校验图像哈希不重叠。名单在生成前冻结，不看标签选图。

固定 75f4d29 仓库 main_all_visual_only.py 的 run --benchmark chair，使用作者预计算 llava15_none_image.pt 和全套默认引导参数。保留作者处理器、提示、无采样生成、最多 512 token 和评分。作者脚本导入了仓库缺失、与 CHAIR 无关的 text_halu 和 mmhal_bench。为两个缺失导入提供调用即报错的占位模块。未改上游文件。其它模型和评分的依赖由本轮隔离目录提供。在同一脚本的 vector_file none 路径上分别运行原模型和仅接入冻结 Tilt 的对照。单束每次仅一条前缀，沿用相同词表、评分头、权重、等式约束、保护和拒绝规则。原方法在此组不再有束间竞争，不能和 HulluEdit 那组分数横比。

每组一次、单卡，不做新超参搜索。三组各上限 1,800 秒。同一张图对应三组非空输出，拒绝缺失、重复和 Error。主判断为作者脚本的两项 CHAIR 降低、相同解析器的额外实例类别召回提高，另报作者 BLEU、ROUGE_L、CIDEr 和长度。保留原始输出，按图自举，不用截断结果改变主结论。若未达目标，冻结这一版，按两个协议分别汇报，后续只在训练开发集上考虑有限修正。

## 执行与核验

环境与主命令相同，额外依赖仅装入 N/revis_env。若使用原始已固定的面板，略过抽样命令。目录与规则见 [运行说明](reproduction.md)。imports 子命令只进行导入检查，实际解码要求上一组 report.json 已生成且没有达到预设目标。

```bash
python -m tokennative.revis_panel "$ROOT" "$D" "$N" "$ARCHIVE"
python -m pip install --only-binary=:all: --no-deps --target "$N/revis_env" pycocoevalcap==1.2 qwen-vl-utils==0.0.14 av==14.2.0 jdk4py==17.0.9.2 scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.5.0
export PYTHONPATH="$N/revis_env:$N/lib:$PYTHONPATH"
export PATH="$N/revis_env/jdk4py/java-runtime/bin:$PATH" PYTHONHASHSEED=0
python -m tokennative.revis_run "$ROOT" "$D" "$N" imports
for arm in encode revis tilt base
do
  timeout 1800 env CUDA_VISIBLE_DEVICES=0 python -u -m tokennative.revis_run "$ROOT" "$D" "$N" "$arm" >"$N/revis/$arm.log" 2>&1
done
python -m tokennative.revis_score "$ROOT" "$N" score
python -m tokennative.revis_score "$ROOT" "$N" check
```

由 runpy 执行作者入口路径，工作目录切到仓库 utils 让评分器从其默认位置读取 synonyms.txt。预计算向量、层索引及全部干预参数保留作者设置。REVIS 对照无额外的模型 hook。Tilt 通过作者不加载引导向量的入口生成，只在该组接入冻结的 Policy。每步核对作者生成器交给处理器的分数与末层输出逐元素一致。在 HF 扩充的 64 个非原词表槽上屏蔽生成，要求原模型在该位置的首选在 32000 以内。长度为解码文本去除特殊符号后再分词的长度。所有参数与数据路径保存在本地原始配置，公开结果只保留汇总。

复算同长度诊断只读取已经形成摘要的输出。使用同一 REVIS 环境，依次执行以下命令。

```bash
python -m tokennative.length "$ROOT" "$N" score
python -m tokennative.length "$ROOT" "$N" check
```
