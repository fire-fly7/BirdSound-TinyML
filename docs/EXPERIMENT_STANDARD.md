# 八类鸟声实验规范 v1

> 2026-10-28 会议后新增的架构对照、域偏移分析和九类扩展规则见[会议后实验方案](MEETING_20261028_EXPERIMENTS.md)。本页保留 v1 数据与历史比较口径。

生效日期：2026-10-23。目标是统一现有实验及其后续扩展，不修改旧模型、旧划分和旧报告。
后续研究方向见 [研究深化方案](POST_PUBLICATION_RESEARCH.md)。当前结果与缺口由脚本生成到 `src/experiments/Standardized_8class_v1/`。

## 1. 基准数据库与 baseline 模型

| 项目 | 规范 |
|---|---|
| 基准数据库 | Xeno-canto 当前八类、2,400 条来源录音 |
| 训练/验证 | 1,920 / 480 条，按完整 session 隔离；验证集用于早停和选型，不称独立测试集 |
| 统一输入 | 单声道 16 kHz PCM16；每窗 1 s；每来源最多 8 窗且录音总训练权重相同 |
| 模型主基线 | DS-CNN；不把存在模型结构代码等同于完成架构对照 |
| 前端消融 | MFCC 32×13、LogMel 32×40、PCEN 32×40，三者共享录音划分和切片身份 |
| 已选主链路 | Xeno-canto / LogMel / DS-CNN，由内部验证选定；外部 test 的结果不用于倒选前端 |
| 精度版本 | 同一权重的 FP32 和严格 INT8，分别记录文件哈希、量化配置、校准身份及转换器版本 |
| 校准 | 仅 Xeno 训练和本轮允许的 support；禁止验证/test 进入校准 |

标签 0–7 的唯一顺序以 `shared/deployment_contract.json` 为准。旧模型的标签侧车必须与其一致。
严禁用先前 demo 的固定回放输出代替模型评估。

## 2. 外部数据库与实验角色

| 数据/分区 | 用途 | 统计单位和主指标 | 可否用于训练/选型 |
|---|---|---|---|
| Xeno validation | 基线早停、前端选型、适配后的源域验证保留率 | 480 条录音 Macro-F1 | 可作验证，不反称盲测 |
| DB3V full | 历史零样本和 BirdSet 适配后的跨域检查 | 1,363 条原始来源 Macro-F1 | 外部 test，不参与选型 |
| DB3V common | 统一零样本对照及 DB3V 5/10/20-shot 适配评价 | 970 条来源、7,660 个八秒块、61,280 个一秒窗；源录音 Macro-F1 | query 不参与训练/选型 |
| DB3V support | 地区适配 | 每地区每类独立来源数，兼报块数/窗口数/短缺 | 允许拟合；按来源分组做内部验证 |
| BirdSet SSW common | 零样本与声景适配统一 query | 197 条长录音、18,265 个五秒片段；Top-1 命中任一标签；另报纯单物种支持类 F1 | query 不参与选型 |
| BirdSet support | 弱标签多标签适配 | 独立长录音与正五秒片段数；记录不足 | 允许拟合，完整长录音隔离 |

DB3V full 与 common 分开命名、分开制表，不跨分母相减。BirdSet full/旧 held-out 不混入 common 表。
BirdSet common 中 `Setophaga_ruticilla` 无正例，故“支持类 F1”不等于完整八类 F1。五秒弱标签不得直接解释为每秒鸟声真值。

## 3. 标准实验序列

| ID | 实验 | 固定项 | 变化项 |
|---|---|---|---|
| E0 | 数据与工件审计 | 类别、源录音身份、split、模型/前端/标签哈希 | 不训练 |
| E1 | Xeno 内部 baseline | DS-CNN、同录音划分/窗口 | 三前端；后续独立重复基线训练 seed |
| E2 | 外部零样本泛化 | 已冻结 Xeno 模型，不访问 support | DB3V full/common、BirdSet common，各自单独指标 |
| E3 | 外部少样本适配 | 同 feature 的 Xeno 起点、同 query、同 support draw | 5/10/20-shot、预定策略、训练 seed |
| E4 | 量化配对 | 同权重、同 query、同聚合规则 | FP32 → INT8，校准仅合法训练来源 |
| E5 | 系统复验 | 同 PCM/张量、同工件哈希、同计时边界 | 桌面/实板、参考/优化内核 |

E3 不能被称作零样本泛化。DB3V/BirdSet 自训练模型仅作诊断对照，不能替代 E1 主基线；一旦消耗外部数据，其测试角色必须重建。
后续 CNN / BC-ResNet 等架构对照必须使用相同 E1 数据划分、调参预算和资源约束。当前只把已核验的 DS-CNN 作为已完成结果，不补写其他架构指标。

## 4. 结果表与计算规则

必须分别提供：

1. **基准表**：前端、模型、训练/验证数、seed、Xeno 验证 Macro-F1、FP32/INT8。
2. **零样本泛化表**：每个外部分区一列/一表，注明单位、覆盖类别和样本数。不同任务指标不可相减或合成一个平均分。
3. **适配表**：每个 feature/shot 的预先选定策略、seed 数、FP32/INT8、同 feature 同精度同 query 的零样本基线及适配差值。
4. **量化表**：逐模型 `INT8 − FP32`，单位 pp；不能把量化提升叫作适配收益。
5. **系统表**：真实模型/固件 hash、Flash、静态 RAM、栈峰值、端到端 p95、丢窗、能量。缺失填待测，不使用 GIF、桌面耗时或目标电压代替。

所有机读分数存为 0–1；显示表乘 100；差值用百分点 pp。同组训练 seed 使用样本 SD（ddof=1）。固定模型的来源 bootstrap CI 与 seed SD、support draw 不确定性分开呈现。
当前三个 seed 共享外部 support 池，不能描述为三次独立 support 抽样。
源域指标下降写作“Xeno 验证集变化”，不称为独立源域 test 结果。

只有以下键一致才可计算适配差值：`dataset + split_id + sample_identity + metric + aggregation + label_coverage + feature + precision`。
历史报告未保存身份 hash 时，标记身份待核验，不能仅因文件名或样本数相同就断言样本一致。
新补算使用新的路径，保留旧报告供追溯。来源报告 SHA-256 是报告内容指纹，不等于数据/模型身份 hash。

## 5. 当前缺口与补足规则

| 缺口 | 本轮处理或后续条件 |
|---|---|
| 名称为 DB3V common 的部分旧报告仍含 10,197 个块且无源录音级指标 | 不覆盖旧文件；使用当前 970 来源 manifest 与现有模型重新推理，生成三前端 FP32/INT8 新基线 |
| DB3V region 2 common 仅 3 条来源，全部同一类别 | 单列样本/类别覆盖；八类 Macro-F1 不作地区能力结论；现有数据内无法凭重采样补齐缺失类别 |
| BirdSet common 无 `Setophaga_ruticilla` 正例 | 明确 7/8 类正例覆盖及 per-class support；需新增独立长录音，而非把 support 复制进 test |
| 三前端 baseline 只有一个来源训练结果 | 暂报固定模型结果；独立多 seed 训练属于下一轮，不把固定模型 bootstrap 当训练方差 |
| 大量窗口不等于大量独立来源 | bootstrap 在原始源录音上进行，保留同源全部块；不逐窗重采样虚增置信度 |
| 支持来源不足、support 固定抽样 | 记录每地区每类实际 shot；先冻结新 support pool/query，再做重复 draw，不泄漏既有 query |
| 新方法来自已观察外部 test | 历史外部集仅作探索性/兼容比较；确认研究需新的来源/时间/地点盲测 |
| 系统证据与新模型包不一致 | 只有绑定新 hash 的板端原始日志才补为完成；麦克风、功耗、实时性保持待测 |

不足不能一律通过重跑解决：缺少独立类别/地区来源需要新数据；没有电流设备就不能补成功耗；统计重采样不能增加真实独立样本数。

## 6. 可复现入口

```powershell
# 补算当前公共 DB3V 分区的三前端、两精度零样本基线；不训练或重新量化
.\.venv\Scripts\python.exe src\experiments\complete_standardized_baselines.py

# 生成标准结果台账、外部泛化表、适配对比和缺口清单
.\.venv\Scripts\python.exe src\experiments\build_standardized_results.py
```

新结果保存在 `src/experiments/Standardized_8class_v1/`。可续跑的基线必须核对原始数组 SHA-256、模型 SHA-256、统一样本身份、TF 版本和 batch。
本轮使用桌面 TensorFlow 2.19.0；TFLite 默认 CPU 内核的结果不能代替板端 batch=1 `BUILTIN_REF` 数值对拍。
