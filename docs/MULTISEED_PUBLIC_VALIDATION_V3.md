# 多 seed 与公开声景扩展验证方案

日期：2026-11-16。目标是检验融合收益的稳定性和数据域依赖性，不预设融合优于单特征。已有 DB3V、SSW 成绩仅作为开发证据，新域在协议与全部检查点封存前不开启模型评分。

## 固定的验证矩阵

当前训练/验证划分保持不变：BirdSet focal8，1,254 / 424 条录音，8,430 / 2,991 个一秒窗，录音者隔离。改变 seed 只改变初始化、训练顺序及 dropout，不改变数据划分。源验证集继续选择 checkpoint，不能改称独立本地测试集。

- 总共 10 个 seed：42、123、2026、3407、7777、11、29、97、2027、8191。
- 前五个作为初始稳定性复核；正式 seed 对比使用九个全新 seed，42 单独标记为已观察过的开发参照。不能看到前几个结果较好就提前停止。
- 每个 seed 固定八个配置：LogMel、连续 PCEN、MFCC-13、DeltaLogMel，LogMel+PCEN 的 input/embedding/decision，以及 LogMel+LogMel 的 embedding。
- 主融合方案固定为 embedding；decision 为次要比较，input 保留为早期融合负对照。同结构重复输入用于检验容量/分支数影响。不按测试集另选最优位置。
- 共 80 个模型、160 个模型/精度组合。seed 42 的 8 个检查点可核验复用，其余 72 个需要正式训练。不能把复用模型描述为重新训练。
- 最多 30 轮，batch=32，patience=8，仅源验证录音 Macro-F1 早停；所有特征只用源训练统计归一化。严格 INT8 仍使用相同的 256 个训练窗索引校准。
- 主比较固定为 embedding 融合分别对 LogMel、连续 PCEN；MFCC、Delta、重复输入为完整报告的对照，不逐 seed 重新选择“最好单特征”。MFCC 为 13 维、其余为 40 维，不能将它们当作等维/等 MAC 比较。

机器配置：`configs/experiments/pcen_multiseed_public_v3.json`。执行清单：`exports/pcen_multiseed_public_v3/execution_plan.json`。

## 公开测试集的实际覆盖

已下载并核验 BirdSet 官方固定版本的标注，未读取新域模型分数。版本为 `806ed2cda4ddcbe6efa194ccafff930aa0e557ce`；选取的是声景 test/test_5s，不把其 Xeno-canto train 子集再当外部测试。

| 集合 | 片段数 | 有目标标注 | 无八类目标标注 | 覆盖目标数 | 统计聚类组 |
|---|---:|---:|---:|---:|---:|
| POW | 4,560 | 2,017 | 2,543 | 6/8 | 4 个上游 Recording_N 组 |
| HSN | 12,000 | 127 | 11,873 | 2/8 | 5 个站点日组 |
| SNE | 23,756 | 3,615 | 20,141 | 3/8 | 4 个站点日组 |
| SSW 扩展开发集 | 195,120 | 18,265 | 176,855 | 7/8 | 21 个站点日组 |

前三个新增域合计 **40,316 个片段**。POW 的 76 个物理分段按文件名 `Recording_1...4` 保守聚为四个上游组；PCEN 在每个实际物理文件内延续，不能假设分段之间时间连续而拼接状态。

SSW 使用全部官方 205,200 个片段，排除原 support 的 14 条录音、10,080 个片段后，得到 271 条录音、195,120 个片段。其中 74 条录音未进入以前的目标正例评估。SSW 已用于开发，扩充负例不会让它重新成为全新确认集。

这些域不能解释为四个完整八类测试：

- POW 缺 Yellow Warbler、American Goldfinch；Red-winged Blackbird 只有 2 个正片段，Brown Creeper 只有 1 个。
- HSN 只有 American Robin 126 个和 Yellow Warbler 1 个正片段。
- SNE 只有 American Robin 3,555 个、Brown Creeper 66 个、American Goldfinch 1 个。
- 四个声景集合共同支持的目标只有 American Robin。不能将它的一类结果称为跨数据集八类 Macro-F1。
- 所有稀有类保留并逐类报告，不为了提高分数删除。支持类数量、每类片段/上游组数量和缺类必须随指标给出。

标注清单与哈希见 `exports/pcen_multiseed_public_v3/public_metadata_audit.json`、`public_manifests/`。这是实际标注统计，不是将数据卡的总物种数当作当前八类覆盖。

## 指标与无目标输出

新域主要指标预注册为 **POW 全部 4,560 个片段上的支持目标类 mAP**：利用多标签和无目标片段，不只保留纯单鸟片段。POW 仅有 38 个“所有标注鸟种中也只有一个目标”的片段，不适合只依赖原来的 globally-singleton F1 判断其总体效果。六类 mAP 中有极少正例类，区间和逐类支持必须同时披露。

同时保留目标单种 Macro-F1（八类目标中仅有一类，允许其他非目标鸟同场）、原定义的 globally-singleton F1、目标正例 Top-1、逐类 AP/F1。它们的样本与支持类集合分别报告，不能互换。

无目标样本按官方标注分为“仅非目标鸟”和“没有鸟类标注”，不是一概称为静音。这里的无目标表示**未标注八种目标鸟**，不保证标注穷尽，也不等于项目人工听审过的 Other 训练样本。

当前模型仍是八输出，采用最大 softmax 分数作为基础拒识分数：

1. 仅使用 SSW 原 14 条 support 录音的完整 10,080 个片段做阈值校准，不做梯度训练。
2. 在其中目标正例上取最大分数的 lower 5% 分位数，低于阈值才拒识，逐模型/seed/精度封存。
3. 这是 support 上的目标**存在性**召回约 95% 操作点，不是鸟种识别召回保证；新域实际 TPR/FPR 需重新评分。
4. 新域报告 presence AUROC/AUPRC、固定阈值的误报率/召回，并分别报告两种负例。严禁在确认集调阈值。
5. 同时保留源训练多数类常量与均匀随机 Top-1 理论期望，避免以类别不均衡造成的命中率冒充识别能力。

本轮不训练第九类，也不绕过原 Other 人工听审门槛。

## 配对统计与允许的结论

- 每个模型报告各 seed、均值和样本标准差；先看配对 seed 差值，不比较两组独立均值。
- 对九个全新 seed 的两条主要 POW mAP 差值做精确双侧 sign-flip 检验，并对这两项作 Holm 校正。它回答固定语料上训练随机性的稳定性，不证明新的地点总体也有效。
- 五个 seed 的精确双侧检验最小 p 为 2/32，无法单独支持 p<0.05；九个全新 seed 最小为 2/512。
- 使用配对 seed＋原录音/站点日的 10,000 次聚类 bootstrap 给出差值区间。同一次重采样对两方法使用相同 seed、相同组；不能把一秒窗或同一录音的五秒片段当独立重复。
- 支持类固定；bootstrap 某类没有正例时按预注册规则记 AP=0，不临时删除该类，并记录缺类重采样次数。
- POW 只有 4 个上游组，HSN/SNE 也只有 5/4 个站点日；bootstrap 不会凭空增加独立地点。即使 seed 检验通过，也只报告这些公开语料上的条件性证据。
- 多域结论必须列出每个域的收益与退化；不能通过跨不同物种覆盖的平均值掩盖某域回退，更不能据此证明所有数据集上融合普遍优越。

统计实现：`paired_seed_statistics.py`。所有评估保存逐片段概率、分组索引和模型/数据哈希，以便配对重采样和后续核查；不只保存汇总分数。

## 执行与防止确认集泄漏

`execution_plan.json` 包含可执行的 27 条训练命令：9 个全新 seed × 单特征、PCEN 融合、容量对照三组。输出写入新版本，不覆盖当前 50 份正式评估。

```powershell
# 所有公开缓存准备、校验完成后冻结协议，仍不开启新域模型评分
.venv/Scripts/python.exe src/experiments/multiseed_public_protocol.py freeze
# 先执行第一批新 seed；训练阶段只看源验证与原开发集
.venv/Scripts/python.exe src/experiments/multiseed_public_protocol.py train --seeds 123 2026 3407 7777
# 后续固定完成全部九个新 seed，不按中途 p 值决定是否继续
.venv/Scripts/python.exe src/experiments/multiseed_public_protocol.py train --seeds 11 29 97 2027 8191
# 80 个模型全部就绪才允许开启新域分数
.venv/Scripts/python.exe src/experiments/multiseed_public_protocol.py seal
.venv/Scripts/python.exe src/experiments/evaluate_public_soundscapes_v3.py
.venv/Scripts/python.exe src/experiments/report_public_multiseed_v3.py
```

新域音频按官方压缩包 SHA-256 核验，并对原始编码文件与重采样 PCM16 做完整文件去重检查；这不等于已排除一切局部裁片或近重复。模型输入保持一秒 32 帧，PCEN 仅延续 IIR 状态；短尾段仅补齐最后不足一秒的输入，片段概率按有效时长加权。

本方案准备与缓存生成不等于已经完成多 seed 训练或新域性能测试。运行状态与数据就绪情况分别记录，禁止用合成工程检查分数代替研究结果。

目前新增 POW/HSN/SNE 的 209 个原始物理文件及 40,316 个片段已完成特征缓存，另外 SSW support 的 10,080 个校准片段也已准备。完整扩展 SSW 的 195,120 段清单已冻结，全部特征仍需单独运行以下阶段；旧有 211 条原始音频按路径引用复用，不复制或改写：

```powershell
.venv/Scripts/python.exe src/dataset_processing/prepare_public_soundscapes_v3.py acquire --datasets SSW
.venv/Scripts/python.exe src/dataset_processing/prepare_public_soundscapes_v3.py prepare --datasets SSW
```

数据就绪与尚未执行项的准确状态见 `exports/pcen_multiseed_public_v3/public_preparation_status.json`。当前没有启动 72 个新增模型的长时训练，没有打开新域神经网络评分。

来源：[BirdSet 官方数据卡](https://huggingface.co/datasets/DBD-research-group/BirdSet/blob/main/README.md)、[作者仓库](https://github.com/DBD-research-group/BirdSet)。数据版本和实际覆盖以上述已下载标注与清单为准。

冻结记录：在任何新增训练与新域模型评分之前，补齐了间接代码依赖、Python 与运行库版本指纹。初次冻结草稿及修订原因保留在 `registration_drafts`，研究假设、seed、数据、主终点与比较对象均未改变；当前冻结文件通过依赖和数据指纹复核。
