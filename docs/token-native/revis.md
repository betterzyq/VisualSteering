# 条件追加 · REVIS 仓库版

在 Tilt 三束组尚未完成且未评分时锁定。若三束实验 Tilt 的 CHAIRi、CHAIRs、DeCo 召回未同时优于 HulluEdit，则运行一次 REVIS 官方仓库比较。若已经同时胜出，停止。REVIS 没有发布固定 CHAIR 面板，采用新抽 100 张 MS COCO val2014，按 captions_val2014.json 的 images 顺序剔除阶段二登记图、阶段六 CHAIR、当前 500 和以往 POPE 面板后，用 Python Random(1223).sample。校验图像哈希不重叠。名单在生成前冻结，不看标签选图。

固定 75f4d29 仓库 main_all_visual_only.py 的 run --benchmark chair，使用作者预计算 llava15_none_image.pt 和全套默认引导参数。保留作者处理器、提示、无采样生成、最多 512 token 和评分。作者脚本导入了仓库缺失、与 CHAIR 无关的 text_halu 和 mmhal_bench。为两个缺失导入提供调用即报错的占位模块。未改上游文件。其它模型和评分的依赖由本轮隔离目录提供。在同一脚本的 vector_file none 路径上分别运行原模型和仅接入冻结 Tilt 的对照。单束每次仅一条前缀，沿用相同词表、评分头、权重、等式约束、保护和拒绝规则。原方法在此组不再有束间竞争，不能和 HulluEdit 那组分数横比。

每组一次、单卡，不做新超参搜索。三组各上限 1,800 秒。同一张图对应三组非空输出，拒绝缺失、重复和 Error。主判断为作者脚本的两项 CHAIR 降低、相同解析器的额外实例类别召回提高，另报作者 BLEU、ROUGE_L、CIDEr 和长度。保留原始输出，按图自举，不用截断结果改变主结论。若未达目标，冻结这一版，按两个协议分别汇报，后续只在训练开发集上考虑有限修正。
