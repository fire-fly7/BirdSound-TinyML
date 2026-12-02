# 九类融合位置对照

本轮按用户要求比较融合发生的位置。沿用九类标注清单、源录音/会话划分、32×40 特征、训练期标准化、类别与录音均衡权重、30 轮上限、耐心八轮及种子 42/123/2026。九类 Other 核验未通过时禁止正式训练；不以八类筛选结果填入本轮表格。

## 位置矩阵

| 位置 | 独立部分 | 融合操作 | 融合后部分 |
|---|---|---|---|
| input | 无独立卷积分支 | 输入特征堆叠为两个通道 | 完整单 DS-CNN |
| block1 | 各自第一卷积块，含 BN 与池化 | 拼接，再用 1×1 卷积投影到 32 通道 | 共享第 2、3 块及分类头 |
| block2 | 各自第 1、2 块 | 拼接，再投影到 64 通道 | 共享第 3 块及分类头 |
| embedding | 各自完整卷积主干及全局池化 | 拼接两个 128 维嵌入 | 一个 128 单元分类头 |
| decision | 各自完整主干和分类头 | 两个九类 softmax 概率等权平均 | 最终概率 |

块定义与原 DS-CNN 一致：第 1 块 Conv32，第 2 块 SeparableConv64，第 3 块 SeparableConv128；主路激活/BN/池化次序保持原实现。中间融合新增投影及 ReLU。输出融合是联合训练的双头模型，交叉熵作用于平均概率；不是两个独立训练专家的后验集成，后者应另作实验。

所有模型使用一个打包的 32×40×2 输入，保持单输入 INT8 校准与预测接口；各分支仍接收自己的特征。两种表示均来自同一单声道录音，不属于双麦克风输入。

## 配对与控制

三组输入分别为 LogMel＋PCEN、LogMel＋DeltaLogMel、重复 LogMel，共 15 组配方、45 个三种子训练任务。重复 LogMel 用于观察双分支结构/优化引入的变化，但两个独立编码器仍能学到不同表示，不是完全消除容量因素的控制。单特征参照采用九类维度实验中的 LogMel40、PCEN40；对比前必须核对样本、标签、规范及归一化身份。

当前方法使用固定拼接、投影及平均，先观察位置和独立分支深度；动态门控不在本轮同时改变，以免将两个变量混在一起。

## 证据解释

后移融合通常增加独立参数和计算，因此这是位置与分支深度的联合架构比较，不能将全部分数差归因于位置。必须同时报告参数、MACs、正式 INT8 大小和实测推理代价；若需方法机制结论，还应补相近参数/计算预算的结构控制。MACs 只统计卷积与全连接，未计前端、重排、拼接、池化等操作。预检模型未训练，其文件大小不能代替最终模型资源结论。

指标沿用九类录音级 Macro-F1、目标八类 Macro-F1、Other precision/recall/F1、两类误报/误拒率和完整混淆矩阵。只按源验证集早停；测试集不能用于选择位置。既有来源测试已被历史研究观察，不作为独立确认集。

## 运行

配置：`configs/experiments/birdsound9_fusion_stages_v1.json`，共享 `exports/birdsound9_dimensions_v1/annotations.jsonl`。

```powershell
.venv/Scripts/python.exe src/experiments/research_pipeline.py plan --config configs/experiments/birdsound9_fusion_stages_v1.json
.venv/Scripts/python.exe src/experiments/research_pipeline.py audit --config configs/experiments/birdsound9_fusion_stages_v1.json
# 仅在 Other 核验和数据准备通过后执行科学实验
.venv/Scripts/python.exe src/experiments/research_pipeline.py run --config configs/experiments/birdsound9_fusion_stages_v1.json --recipe logmel_pcen_input --seed 42
```

工程预检：`preflight_fusion_stages.py`。检查分支梯度连接、概率归一性、H5 保存/重载数值、九输出、严格 INT8 转换与推理。结果为 `exports/birdsound9_fusion_stages_v1/preflight/resources.csv`，不是识别性能实验。

端到端回归：`test_staged_fusion.py` 使用临时合成九类夹具验证输入/中间/输出融合的训练、FP32/INT8 评估和汇总。临时音频和模型不加入研究数据。

当前真实数据仍未通过 Other 核验，本轮没有正式训练分数、位置优劣排名或当前实板结论。下一步仍是完成听审包并导入核验 JSON，再执行预先声明的矩阵。
