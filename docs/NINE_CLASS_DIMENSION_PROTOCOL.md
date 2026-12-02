# 九类完整链路与特征维度实验

本轮优先级按用户要求调整为：先落实九类数据和完整运行链路，再测试单特征维度，再比较特征方法，最后才考虑融合。已有八类动态融合结果保留为开发资料，不扩展为当前主实验。

## 数据与 Other 核验

九类顺序为现有八个目标物种加索引 8 的 Other。Other 表示所选一秒中八个目标物种均未出现；不是“主标签不是目标”，也不是模型低置信度。

当前清单 `exports/birdsound9_dimensions_v1/annotations.jsonl` 保持原有 1,920 条目标训练录音；从原验证集合按会话分组、类别分层固定拆为 241 条验证和 239 条测试录音。原验证集合已用于历史研究，新的测试部分明确记为 `previously_observed_source_holdout`，不能称全新独立确认集。原始八类清单与结果不改写。

Other 听审页为 `outputs/other_review_9class_v1/index.html`：12 条候选、86 个一秒窗、8 个元数据会话组，均有原音频哈希和来源。每窗提供单独音频与前后文。全部默认待核验；缺席确认必须明确核对全部八个目标。存在目标或不确定均排除。

会话级建议分配涉及 7 条训练、3 条验证、2 条测试候选录音，若与既有目标会话相同则保持其原集合。此分配不代表已获得这些合格样本；实际数量由人工核验决定。当前只有两种非目标鸟来源，缺环境背景及更广泛的独立来源覆盖。通过最小数据门槛也不意味着论文样本量充分。

操作顺序：

1. 打开听审页，填写核验人，播放片段与前后文。
2. 逐片选择“确认无八个目标种”“存在目标种”或“不确定”；确认缺席时勾选核验声明。
3. 导出 `other_review_decisions.json`。浏览器尝试保存进度，导出的 JSON 才是可导入记录。
4. 导入真实核验记录；工具保存原清单备份及证据，只有确认缺席的所选窗口进入 Other。不确定与未核验窗留在听审包，不进入数据集。

```powershell
.venv/Scripts/python.exe src/experiments/other_review.py import --decisions C:/实际保存位置/other_review_decisions.json
```

导入不启动训练。审计会再次检查记录/会话/文件/窗口隔离、核验人、八目标缺席决策、核验包与音频哈希以及所选窗口覆盖。数据已冻结或已有训练目录时拒绝修改，需新建协议版本。

## 第一阶段：同一特征的维度扫描

配置：`configs/experiments/birdsound9_dimensions_v1.json`。统一一秒、16 kHz、32 时间帧、2048 FFT、512 hop、相同频率范围与单通道 DS-CNN。

| 特征 | 扫描维度 | 维度含义 |
|---|---|---|
| LogMel | 16、24、32、40、64、80 | Mel 频带数 |
| PCEN | 16、24、32、40、64、80 | Mel 频带数，PCEN 参数和每窗重置规则不变 |
| MFCC | 13、20、32、40 | 在固定 128-Mel 滤波器组上保留的倒谱系数数 |

共 16 组配方、种子 42/123/2026，总计 48 个训练任务。优先跑九类 LogMel40 单种子闭环，再执行预先固定的维度矩阵。数据、划分、标准化规则、优化器、最大轮数及早停规则相同；只用训练数据估计标准化和 INT8 校准。采用源录音均衡并进一步平衡九类的训练权重，保存各类权重总和以供核对。类别平衡不能弥补 Other 来源不足。

该 DS-CNN 在卷积后使用全局池化，因此各个单通道维度的九输出参数数均为 30,185。维度仍会改变计算与激活量：13 维约 0.256M、40 维约 1.283M、80 维约 2.762M 卷积/全连接 MACs，未含前端、归一化、激活和池化。不是实板时延。

工程预检已对全部 16 组完成合成输入、九输出、严格 INT8 转换与推理形状检查。结果在 `dimension_preflight/shape_resources.csv`。其中模型未训练，文件大小不能代替正式训练模型大小，也没有识别准确率意义。

## 完整运行入口

```powershell
# 查看矩阵和九类数据状态
.venv/Scripts/python.exe src/experiments/research_pipeline.py plan --config configs/experiments/birdsound9_dimensions_v1.json
.venv/Scripts/python.exe src/experiments/research_pipeline.py audit --config configs/experiments/birdsound9_dimensions_v1.json

# Other 核验通过后，先跑一个九类基线闭环
.venv/Scripts/python.exe src/experiments/research_pipeline.py run --config configs/experiments/birdsound9_dimensions_v1.json --recipe dscnn_logmel40 --seed 42

# 再做维度矩阵；指定种子时只运行该种子，已有且身份匹配的结果跳过
.venv/Scripts/python.exe src/experiments/research_pipeline.py run --config configs/experiments/birdsound9_dimensions_v1.json --seed 42
```

`run` 顺序为 audit → prepare/验证已冻结数据 → train → evaluate → report。审计失败即停止，不以合成 Other、八类结果或未核验候选替代。也可单独运行每个阶段。当前真实 `run` 已验证会在 Other 缺失处停止，没有启动正式训练。

模型选择指标为源验证录音级九类 Macro-F1，最多 30 轮、耐心八轮。测试集合只用于报告预先声明配方的结果，不能用其结果选维度或继续调参。该历史来源测试本来就不是独立确认集；后续仍需要新的确认录音。

输出包括：FP32/严格 INT8 的九类及八目标 Macro-F1、准确率、平衡准确率、各类混淆矩阵、Other precision/recall/F1、Other 误报成目标比例、目标误拒成 Other 比例、逐窗分数、参数、正式 INT8 文件大小和三种子统计。缺对应真值的 Other 指标为空，不能填零。

`deployment_manifest.json` 绑定当前维度特征规范、训练标准化、九类标签与模型哈希，明确未做板端验证。不同维度生成独立特征规范哈希，不更改历史固件 40 频带/八类契约；当前固件不能因此被视为已支持所有维度。

## 第二阶段：相同输出维度比较特征方法

预留配置 `configs/experiments/birdsound9_methods_common40_v1.json`，复用相同标注与划分，保持 32×40 输入：LogMel、PCEN、MFCC40（128-Mel）、MFCC40（40-Mel）控制、DeltaLogMel、MedianLogMel。两个 MFCC 控制有助区分底层频率分辨率与倒谱变换。MFCC 轴与 Mel 轴的语义不同，此阶段单独训练，不逐像素融合。

新增 Delta 使用对称五帧时间导数，中位数残差使用完整一秒，均为非因果前端。不同方法不能只因输出维度相同就声称具有相同信息结构或前端计算成本。已在第一阶段训练的 40 维基线，只有核对输入、标签、训练与样本身份后才可复用，不按文件名认定可比。

本阶段只准备配置和入口，没有先行启动。正式融合与动态门控在维度、单特征基线及 Other 数据稳定后再推进。

## 验证

`test_research_pipeline.py` 验证原九类接口兼容。`test_nine_dimensions.py` 验证旧前端数值一致、新维度九类训练/严格 INT8/汇总、类别与录音权重、真实核验导入规则、存在目标排除及证据篡改拦截。所有测试的音频与标签均为临时合成夹具，不进入研究数据。
