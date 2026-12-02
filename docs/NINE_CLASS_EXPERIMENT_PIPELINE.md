# 九类实验链路

当前优先任务已调整为九类单特征维度扫描，使用独立配置及数据版本，详见[九类维度实验协议](NINE_CLASS_DIMENSION_PROTOCOL.md)。本页保留原 v1 七组配方说明。

本入口对应八个目标种加 Other 的单标签 softmax 任务。Other 表示所选一秒片段中八个目标种均未出现，不能由“主标签是别的鸟”推导。旧八类实验、固件接口和结果保持原有身份，不视为九类实验。

## 统一入口与顺序

在项目根目录使用 `.venv/Scripts/python.exe src/experiments/research_pipeline.py <阶段>`，默认配置为 `configs/experiments/birdsound9_v1.json`。

1. `init`：从原训练/验证源录音划分生成标注清单，并导入待核验 Other 候选；不会覆盖已有清单。
2. `audit`：检查录音、会话、音频文件哈希是否跨集合重复，拦截重复片段、空标签与未核验 Other。失败返回码为 2。
3. `prepare`：审计通过后从原音频重新生成 LogMel/PCEN，冻结配置、标注、前端、原音频及特征哈希。数据已生成时要求使用新版本输出目录。
4. `train --recipe dscnn_fusion_std --seed 42`：显式启动指定训练。只按源验证集的录音级九类 Macro-F1 选择轮次；各录音的片段总训练权重相同。
5. `evaluate --recipe dscnn_fusion_std --seed 42`：保存 FP32 与严格 INT8 的片段分数、录音级混淆矩阵与各类指标。归一化只用训练集统计，量化校准只用训练片段。量化失败单独记录，不产生合格模型结论。
6. `report`：生成逐种子 `results.csv`、均值与样本标准差 `summary.json`、缺失项 `coverage.json`。单种子标准差为空。

省略 recipe/seed 会遍历配置中的七组方法和三个种子。因此正式批量训练必须在数据审计和预算确认后显式执行，当前没有启动。

## 标注与外部测试

标注清单为 `exports/birdsound9_v1/annotations.jsonl`，每行对应一条源录音，包括 `source`、`recording_id`、`session_id`、`split`、`label`、`slice_indices`。片段索引从 0 开始，必须为完整一秒，不补零扩充。

Other 还必须填写 `annotation=verified_target_absence`、列出全部八个种的 `verified_absent_targets`、与所选片段一致的 `reviewed_slice_indices`，以及真实核验者 `reviewer`。候选原始身份需要核对后补充；禁止只改字段来绕过审核。目标类保持原始主标签单标签协议，混合鸟声不是 Other。

外部原始音频通过同一清单的 `split=test` 接入，必须在 prepare 前冻结，按 source 自动分别报告，训练和校准不读取 test。DB3V 与 SSW 已反复观察，配置明确标为 development evaluation，不能作为全新独立确认集。原有八列标签/缓存不能直接伪装成完整九类测试；若没有经过目标缺席核验的 Other 样本，无法估计其外部误报率。SSW 多标签任务仍由原多标签评估入口承担，不能直接转换成此处的单标签 test。

## 对照和边界

配置包括 MLP-BN、普通 CNN、原 DS-CNN、标准化 LogMel、标准化 PCEN、原尺度双特征融合、标准化双特征融合，统一种子 42/123/2026。这个阶段先建立九类可比基线；已有时序融合和残差实验仍是八类证据，尚未迁移到九类矩阵。

同时报告九类 Macro-F1、目标八类 Macro-F1、Other 被误判为目标比例、目标被拒为 Other 比例。后两者在对应真值类别缺失时为空，不填零。

严格 INT8 通过后导出 `deployment_manifest.json`，绑定模型哈希、九类标签、输入形状、训练归一化与前端哈希，状态明确为未进行板端验证。不会修改或烧写八类历史固件。运行时延、RAM、功耗和板端一致性仍需独立测量。

命令入口使用输出目录锁避免并发写入；异常退出遗留锁时先确认对应进程确实结束，再移除锁。已有训练会校验模型、数据和配方身份后跳过；修改协议应新建配置及输出目录。

## 本次真实状态

已导入 2,400 条目标类录音和 12 条待核验 Other 候选。当前审计未通过：12 条候选未分配/核验，训练与验证均无合格 Other。合成音频测试只检验流程，不属于论文性能结果。未启动九类正式训练。

验证命令：`.venv/Scripts/python.exe -m unittest discover -s src/experiments -p test_research_pipeline.py`。
