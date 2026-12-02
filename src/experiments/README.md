# 实验目录

**多 seed 确认实验（2026-11-16）**：[冻结协议](../../docs/MULTISEED_PUBLIC_VALIDATION_V3.md)与 `multiseed_public_protocol.py` 提供 plan/freeze/train/seal；全部检查点封存后才允许公开新域评估。新增三域 40,316 段缓存已就绪；训练与新域模型评分尚未开始。

**旧版清理（2026-11-16）**：活动配置缺失将报错，不再自动切回旧数据；重置版仅保留显式对照/历史兼容用途。旧提取算法见 `shared/legacy/pcen_reset.py`，归档入口与缓存合并记录见[清理说明](../../archives/pcen_reset_cleanup_20261116/README.md)。

**正式结果更新**：八类主矩阵 50/50 份评估与时延复测已完成，见[本轮结果](../../exports/pcen_results_update_v2/RESULTS.md)。`report_pcen_results_v2.py` 验证模型/协议/报告后导出 benchmark、逐类及配对差值；相同证据已复制至 `paper/evidence/pcen_results_v2`。工程 smoke 数据未纳入。

**当前默认（2026-11-15）**：PCEN 实验别名由活动 profile 指向 PCENStateful，训练与外部评估成套切换；重置对照使用 `configs/datasets/pcen_reset_v2.json`。九类/维度新配置为 `*_pcen_stateful_v2.json`。汇总报告写到各研究输出目录。详见[PCEN 全实验链](../../docs/PCEN_FULL_CHAIN_V2.md)；下文 v1 结果与配置保留历史语义。

跨窗口 PCEN 同步与配对性能：`compare_pcen_stateful.py train/evaluate/report`，独立数据版本 `PCEN_stateful_external_v1`。使用同波形重置对照，见[状态延续性能](../../docs/PCEN_STATEFUL_PERFORMANCE.md)；DB3V 只在可确认连续的八秒文件内保留状态，SSW 使用完整原始长录音。

跨秒 PCEN 提取新增 `PCENStateful`：同一录音连续保留 IIR 状态，离线稀疏选窗会先处理全部历史音频；接口、缓存生成与边界见[跨窗口 PCEN](../../docs/PCEN_STATEFUL_FEATURES.md)。原 `PCEN` 与既有 benchmark 保持逐窗重置语义。

BirdSet 主训练集的五阶段融合实验：`run_fusion_stages_8class.py --external`，使用新八类活动配置，三配对 × 五位置 × FP32/INT8。汇总入口为 `report_birdset_fusion.py`，见[BirdSet 融合结果](../../docs/BIRDSET_FUSION_RESULTS.md)。复用已完成的同数据单特征基线，旧 Xeno 融合结果保留独立版本。

**2026-11-14 主训练集迁移**：`Tranin.py` 与 `run_fusion_stages_8class.py` 默认读取 `configs/datasets/active_training.json`；新数据为 BirdSet 焦点八类，结果写入新目录。`run_matched_single_baselines_8class.py` 跟随对应融合研究冻结的数据目录。详见[迁移记录](../../docs/BIRDSET_PRIMARY_TRAINING_MIGRATION.md)。显式 `--dataset-profile legacy` 使用旧 Xeno 数据；其余历史脚本仍按各自冻结配置执行，不会自动转换。Other 继续暂缓。

按用户暂缓 Other 的指示，八类完整源数据的融合位置与同标准化单特征对照已经单独运行，见[八类融合结果](../../docs/FUSION_STAGE_8CLASS_RESULTS.md)。入口为 `run_fusion_stages_8class.py --external`、`run_matched_single_baselines_8class.py`，汇总 `report_fusion_stages_8class.py`。不改写九类结论。

融合位置对照入口见[融合阶段协议](../../docs/FUSION_STAGE_PROTOCOL.md)：`staged_fusion.py` 提供五个位置，使用统一九类主链路；未核验 Other 时仅允许工程验证。

当前优先入口：[九类维度实验](../../docs/NINE_CLASS_DIMENSION_PROTOCOL.md)。`other_review.py` 生成/导入人工听审，`feature_frontends.py` 提供版本化维度，`preflight_dimensions.py` 检查九输出与严格 INT8，`research_pipeline.py run --config configs/experiments/birdsound9_dimensions_v1.json` 串联完整实验。真实 Other 未核验时不训练。

九类新实验统一入口：`research_pipeline.py`，阶段为 init → audit → prepare → train → evaluate → report。定义、审核要求与使用方法见[九类实验链路](../../docs/NINE_CLASS_EXPERIMENT_PIPELINE.md)。当前 Other 尚未完成核验，禁止将旧八类结果当作九类结果。

动态融合开发筛选：`run_dynamic_fusion.py`；归一化失败诊断：`diagnose_dynamic_fusion_bn.py`；门控计算分解：`analyze_gate_mechanism.py`；汇总：`summarize_dynamic_fusion.py`。[研究先例与机制方案](../../paper/RELATED_WORK_DYNAMIC_FUSION.md)明确了八类子集结果的使用范围。

10 月 28 日会议后的实验以[会议后实验方案](../../docs/MEETING_20261028_EXPERIMENTS.md)为入口：`run_meeting_20261028.py` 运行 MLP、普通 CNN、原 DS-CNN 与训练期统计混合消融；`analyze_meeting_domain_shift.py` 生成按物种和源录音统计的分布分析。既有 v1 与少样本适配保留为独立结果。

当前执行规则见[实验规范 v1](../../docs/EXPERIMENT_STANDARD.md)。`Standardized_8class_v1/RESULTS.md` 是统一的 baseline、外部泛化、适配对比与不足清单入口；旧实验目录作为原始来源保留，不按文件名自动视为当前分区。

- `complete_standardized_baselines.py`：用既有模型补算当前公共 DB3V 测试，保存数据/模型哈希、逐来源预测与置信区间，可用 `--chain-id` 复验原预选适配模型。
- `build_standardized_results.py`：生成长表、标准对比表、数据覆盖和缺口状态，禁止未核验身份的跨分区增益计算。

本目录集中保存项目的模型构建、训练实验、模拟工件与评估报告：

- `construct_model/`：DS-CNN、CNN、BC-ResNet 和 MobileNetV2 模型结构；
- `Tranin.py`：八类单标签训练入口；
- `Train_birdset.py`：BirdSet 多标签候选基准诊断训练入口；
- `fine_tune_db3v.py`：从 Xeno-canto DS-CNN 权重开始的 DB3V
  5/10/20-shot 地区适配与无泄漏选型入口；仅支持严格
  Head-Only、BN+Head、BN+Head+Replay、Full Fine-Tuning；
- `run_db3v_ablation_multiseed.py`：执行三种特征、三种shot、四种严格策略和
  三个随机种子的108组实验，并生成逐seed和均值/样本标准差汇总；
- `fine_tune_birdset.py`：从 Xeno-canto DS-CNN 权重开始的 BirdSet SSW
  grouped 5/10/20-shot 多标签适配入口；仅支持严格
  Head-Only、BN+Head、BN+Head+Replay、Full Fine-Tuning；
- `run_birdset_ablation_multiseed.py`：执行三种特征、三种shot、四种严格策略和
  三个随机种子的108组BirdSet实验，并完成共同BirdSet held-out、Xeno遗忘和
  完整DB3V跨域复测；
- `int8_inference.py`：MFCC、LogMel、PCEN 特征感知的严格 INT8 转换、接口验证
  和批量 TFLite 推理；
- `evaluate_int8_experiments.py`：复测当前 FP32 已选中的零样本与严格小样本链路，
  并生成逐链路量化报告；
- `birdset_test_protocol.py`：定义并校验统一BirdSet公共test的录音、片段、窗口、
  特征一致性和样本身份哈希；
- `evaluate_db3v.py`、`evaluate_birdset_ssw.py`：外部数据集评估入口；
- `convert.py`：模型转换与部署工件生成入口；
- `TinyML_model_8class/`：MFCC 兼容基准模型及报告；
- `Feature_comparison_8class/`：Xeno-canto 三特征正式实验；
- `BirdSet_baseline_8class/`、`BirdSet_feature_comparison_8class/`：BirdSet 候选基准诊断；
- `DB3V_baseline_diagnostic_8class/`：DB3V 候选基准诊断；
- `DB3V_fewshot_ablation_multiseed_8class/`：严格四策略的108组模型、Xeno遗忘
  测试、共同DB3V held-out、选中链路BirdSet复测以及36组聚合统计；
- `DB3V_strict_INT8_quantization_8class/`：DB3V严格实验按三seed平均适配分数
  选中的9组策略、27个seed模型的严格INT8量化和三域聚合结果；
- `BirdSet_fewshot_ablation_multiseed_8class/`：BirdSet严格四策略的108组模型、
  三域复测、逐seed记录以及36组均值/样本标准差；
- `ZeroShot_strict_INT8_quantization_8class/`：3条当前零样本严格INT8模型、
  输入接口、三域报告和工件SHA-256；
- `BirdSet_strict_INT8_quantization_8class/`：BirdSet严格实验中按三seed平均适配
  分数选中策略后，对全部选中seed模型执行的严格INT8量化与聚合；
- `BirdSet_common_test_8class/`：当前所有BirdSet横向比较采用的固定样本协议；
  197条长录音、18,265个五秒片段、91,325个一秒窗口。
- `legacy_single_seed_reference.md`：从已删除旧链路迁移出的必要结论、局限和
  原汇总文件SHA-256；不参与任何当前实验。

正式基准模型仍只由 Xeno-canto 训练和内部验证决定；BirdSet 和 DB3V 的候选基准
实验只用于方法诊断，不改变两者作为外部测试集与小样本增强集的正式角色。小样本
策略使用各自 support 与 Xeno-canto 保留率选型，但不读取 held-out。完整协议、
指标解释和数据来源见项目根目录的 `README.md`。
