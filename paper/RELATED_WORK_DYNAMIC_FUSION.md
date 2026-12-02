# 相关研究与动态融合机制，2026-11-13

检索范围包括鸟声识别、音频前端、动态门控及机制解释。以下依据作者论文、正式出版页面或作者代码；没有进行穷尽检索，不据此主张“首次”。不同论文的数据与任务不一致，不直接比较其准确率。

| 研究 | 已有内容与证据 | 对本研究的直接影响 |
|---|---|---|
| Lei, Gong, Wang，ACML 2019，[Fusing Recalibrated Features and Depthwise Separable Convolution for the Mangrove Bird Sound Classification](https://proceedings.mlr.press/v101/lei19a.html) | 三通道 LogMel、通道重标定、深度可分离卷积，用于鸟种识别 | “DS-CNN＋多通道＋动态通道权重”已有直接先例，不能作原创概括 |
| Ghaffari、Devos，2024，[On the role of audio frontends in bird species recognition，作者代码](https://github.com/houtan-ghaffari/bird-frontends) | 作者报告压缩与归一化可缩小手工/可学习前端差异，分析未见噪声条件 | 最接近本研究归因问题：必须分离特征、归一化与动态压缩的作用；应进一步复现其可比前端 |
| Zeghidour 等，ICLR 2021，[LEAF](https://arxiv.org/abs/2101.08596) | 联合学习滤波、池化、压缩与归一化 | 作为可学习前端对照；不是简单加一个注意力模块 |
| Schlüter、Gutenbrunner，EUSIPCO 2022，[EfficientLEAF](https://arxiv.org/abs/2207.05508) | 降低前端计算成本，但实验中未稳定胜过固定 Mel | 支持同时报告计算代价与负结果，不预设可学习即更好 |
| Meng、Sethu、Ambikairajah，Interspeech 2023，[What is Learnt by LEAF?](https://www.isca-archive.org/interspeech_2023/meng23c_interspeech.html) | 在其语音任务中分析学习来源，PCEN 是关键可学习部分 | 提供组件冻结/只训练某组件的分析思路；不能直接推广其结论至鸟声 |
| Arevalo 等，2017，[Gated Multimodal Units for Information Fusion](https://arxiv.org/abs/1702.01992) | 利用乘性门控决定不同输入对表示的影响 | 门控融合的基础先例；本文不同输入仍来自同一音频，不应称多传感器模态 |
| Gu 等，Applied Sciences 2025，[MUSCA](https://www.mdpi.com/2076-3417/15/8/4595) | 鸟声多尺度表示、卷积和注意力融合 | 进一步限制“鸟声＋多特征＋注意力”的新颖性；性能协议需另核对 |
| Jain、Wallace，NAACL 2019，[Attention is not Explanation](https://aclanthology.org/N19-1357/)；Wiegreffe、Pinter，EMNLP 2019，[Attention is not not Explanation](https://aclanthology.org/D19-1002/) | 对注意力解释作用存在争论，强调评价方式和替代权重检验 | 不把门控热图当机制证明；需要同检查点干预与替代解释控制 |

## 优先尝试的特征

本轮采用现有一秒窗、相同来源和片段身份，所有标准化参数只来自试验训练子集。

| 特征 | 本轮输入 | 期望检验的性质 | 边界 |
|---|---|---|---|
| LogMel | 32×40 | 谱形与相对幅度 | 原有基线 |
| PCEN | 32×40 | 平滑、动态压缩后的局部变化 | 原有每窗重置配置 |
| MFCC | 32×13 | 紧凑谱包络和倒谱表示 | 复用现有 128-Mel/13 系数前端；倒谱轴不是 Mel 频率轴 |
| DeltaLogMel | 32×40 | 时间变化、起音 | 五帧二阶 Savitzky–Golay 的一阶导数；对称窗口，非因果；不同于已有三帧 PCEN 时间卷积 |
| MedianLogMel | 32×40 | 移除每个频带的时间中位数 | 从现有 LogMel 计算；使用完整一秒，非因果，不等同 PCEN 或原论文算法复现 |

Delta 与 Median 都是 LogMel 的确定性变换，理论上不增加原音频信息；收益如果存在，可能来自归纳偏置或优化。MFCC 与 Mel 不逐像素相加，各自编码到 128 维后再融合。以后可加入多时间常数 PCEN、不同频率分辨率、CQT 或 LEAF；应在当前机制诊断后有针对性扩展。

## 可证伪的机制假设

**H1：输入依赖的可靠性选择。** 一条分支受损时，动态门控降低其权重，且重算门控比冻结干净输入门控更能维持性能。

当前可执行检验：同一动态检查点，在两分支分别加入标准化特征空间噪声（标准差 0.5、1.0），对比 live 与 clean-gates-frozen 的录音级 Macro-F1，同时记录受损分支的平均权重变化。此处不是波形 SNR，也不能证明抗真实环境噪声。下一阶段应在原音频上加入已知 SNR 的风噪/设备噪声、增益及频响变化，再重算所有前端。

**H2：收益只是固定重加权或额外容量。** 相同双编码器与分类头比较 uniform、global、dynamic，分支数、已分配参数、初始化、数据与预算一致。global 只让两个全局门控偏置影响权重，uniform 固定 0.5；两者的有效可学习门控自由度较少，不能称函数类完全匹配。

同动态检查点还分别替换为训练集平均门控、均匀门控、仅左/仅右分支。替换为训练均值仍保持性能时，不能把效果归因于逐样本自适应。仅分支干预不是独立训练单特征专家；正式研究仍需单分支训练对照。

**H3：输入–门控对应关系重要。** 以源录音为单位置乱门控 20 次，并先用“本录音平均门控”控制去除窗内变化本身的影响。比较 recording-mean 与 shuffled，而非将差异全部归于动态机制。源录音间门控分布相似时，置乱可能无效；还需按类别/质量分层验证。

**H4：收益主要来自量化尺度。** 比较 FP32 与严格 INT8 下的门控差异、饱和、输入/中间激活误差，再固定同一检查点改变校准或量化接口。当前新双输入门控试验只完成 FP32 机制筛选，未完成严格 INT8 导出和板端接入；此前八类同帧融合 INT8 成功不自动覆盖本结构。

**H5：门控学习背景捷径。** 固定目标声后交换背景，或在同类、同来源质量分层内比较门控与错误；域标签预测率和控制变量回归只能提供线索，需要受控音频干预支持。当前试验没有背景真值，不能由相关性断言捷径。

## 本轮有限预算

种子 42；从既有 Xeno 训练/验证集合分别按类选择 12/6 条源录音，每条最多取既有选中窗中的 4 窗，共 96/48 条源录音。保留原会话隔离，冻结抽样索引和特征哈希。五对输入分别为 LogMel＋PCEN/MFCC/Delta/Median/重复 LogMel，各比较 uniform/global/dynamic，每组最多 5 轮，仅源验证集选轮次；未查看新的外部集结果。

这是 **15 个单种子小数据开发筛选模型**，不是完整数据三种子研究。双分支资源预算高于原单 DS-CNN；不能把与历史约 30k 参数模型的差值归因于门控。重复 LogMel 控制双分支冗余与优化收益。输出保存在 `exports/dynamic_fusion_pilot_v1`。

正式扩展条件：先核验 Other 并冻结九类数据；加入单分支和完整预算控制；再做三种子重复、来源聚类配对不确定性、预先冻结的独立确认、当前包量化与板端资源测量。无论筛选排名如何，都不把这轮排名写成九类结果或新机制已证实。

首轮已观察到短训练的单类别预测，现单列保留训练数据 BN 重估诊断。第二轮 `dynamic_fusion_pilot_v2` 对同一子集的 PCEN/MFCC 两对输入统一使用 BN momentum=0.9、最多 20 轮及耐心六轮，比较同样三种门控。它是训练稳定性复核，不与首轮分数合并排名。

补充 `dynamic_fusion_pilot_v3` 在与 v2 完全相同的已冻结样本、特征、种子、标准化和训练预算下补 DeltaLogMel、MedianLogMel、重复 LogMel 三对输入。汇总脚本会核对这些身份及配方后再合并展示，共 15 组稳定性复核模型。

对 PCEN/MFCC 两组动态检查点另做门控 logit 的径向/方向分解，以及只修改门控上下文、保持分类嵌入不变的范数干预。这些是局部计算诊断，不是声学因果结论。详细结果见 [动态融合结果](evidence/dynamic_fusion/RESULTS.md) 与 [门控机制诊断](evidence/dynamic_fusion/GATE_MECHANISM.md)。

当前动态门控粒度是每个一秒窗的一对权重，不是每个 Mel 时间帧的权重。主干使用两条独立编码分支，未声称仍满足原约 30k 参数预算。

## 复现

`.venv/Scripts/python.exe src/experiments/run_dynamic_fusion.py prepare`

`.venv/Scripts/python.exe src/experiments/run_dynamic_fusion.py run`

`.venv/Scripts/python.exe -m unittest discover -s src/experiments -p test_dynamic_fusion.py`

每组保存可加载模型、模型/协议哈希、逐窗概率和门控、训练记录与干预结果。汇总 `results.csv` 的分数单位为 0–1。feature-space 噪声仅用于识别门控反应，不作为真实环境泛化性能。
