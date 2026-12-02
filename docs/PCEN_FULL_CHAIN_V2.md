# PCEN 全实验链更新（2026-11-15）

> **2026-11-16 清理更新**：主 PCEN 预处理入口不再提供重置分支；活动配置丢失时禁止自动回退旧数据。历史算法与重复缓存已经集中整理，正式对照仍按原路径保留，见[清理归档](../archives/pcen_reset_cleanup_20261116/README.md)。

> 后续正式结果更新已完成：25 个模型、50 份评估（21 个已核验正式权重复评、4 个新增训练），并统一复测主机时延。见[完整结果与 benchmark](../exports/pcen_results_update_v2/RESULTS.md)。下文工程验证记录描述链路更新阶段，不替代这份正式结果。

当前默认 `PCEN` 实验别名指向 **PCENStateful**。同一录音内延续 IIR 平滑状态，跨录音重置；离线选窗前处理全部历史和间隔音频。底层 `resolve({}, "PCEN")` 仍表示历史逐窗口重置算法，避免改变旧配置和旧结果含义。

## 数据与协议

- 活动配置：`configs/datasets/active_training.json`，数据 ID `birdset_focal8_pcen_stateful_v2`。
- 显式重置对照：`configs/datasets/pcen_reset_v2.json`。它与连续状态版本使用同一批原始波形、窗口、标签和划分，仅替换 PCEN。
- 完整缓存：`src/dataset_processing/output/PCEN_full_chain_v2`。源训练/验证、DB3V test/support、SSW test/support 均包含 LogMel、PCEN（重置）、PCENStateful、MFCC。
- 校验：`validation_summary.json` 检查 132 个缓存文件的哈希、维度、有限值和非特征数组一致性。新增 SSW MFCC 对所有 211 条录音的选定片段核对与既有 LogMel 的波形一致性；DB3V MFCC 每个地区抽查一个实际 PCM 文件后复用缓存。
- 源数据仍为 1,254 / 424 条训练/验证录音，8,430 / 2,991 个一秒窗口，录音者隔离；没有因 PCEN 状态改变划分。
- DB3V 不能从分片文件名可靠重建完整原录音时间线，因此每个实际 8 秒文件单独初始化，内部连续。源训练集与 SSW 使用完整原始录音上下文。
- STFT 仍按每个一秒窗口生成 32 帧，只延续 PCEN IIR；这不是连续 STFT 或严格采样级因果前端。
- 原 `PCEN_stateful_external_v1` 以及所有历史 benchmark、模型和报告保留原版本。活动配置切换前的备份为 `configs/datasets/pre_pcen_v2_active.json`。

## 已接入的入口

| 环节 | 入口及行为 |
|---|---|
| 单特征公平基线 | `benchmark_active_training.py`：源训练和全部外部评估一起跟随 profile；训练统计归一化、严格 INT8 校准 |
| 单独训练 | `Tranin.py`：跟随 profile，保留原先不标准化的训练行为，导出中明确记录 identity normalization |
| 输入通道融合 | `run_channel_fusion.py`：成套选择源/外部数据；保留原先原始特征实验设计 |
| 五位置融合 | `run_fusion_stages_8class.py`：输入、block1、block2、embedding、decision，训练/评估使用同版数据 |
| 匹配单特征对照 | `run_matched_single_baselines_8class.py`：读取对应融合协议冻结的源和外部目录，不跟随之后变化的活动配置 |
| 多时间点与残差融合 | `run_temporal_pcen.py`：与同 profile 的通道基线核对全部数据哈希，记录时间变换及融合权重 |
| 动态融合 | `run_dynamic_fusion.py prepare/run`：从完整状态缓存抽取子集，冻结 profile、索引、归一化和数据哈希 |
| 会议实验 / TDNN | `run_meeting_20261028.py`、`run_tdnn_baseline.py`：读取统一数据配置；TDNN 比较路径可显式指定 |
| 维度 / 九类配置 | 四份 `*_pcen_stateful_v2.json` 将各维度 PCEN 的 kind 显式设为 PCENStateful，旧 v1 配置保留 |
| 九类工程检查 | `preflight_dimensions.py`、`preflight_fusion_stages.py`：按录音上下文提取人工合成音频，仅验证九输出图与严格 INT8 |
| 九类主链路 | `research_pipeline.py` 默认使用 v2；Other 人工核验门槛仍有效，未运行未核验的真实九类训练 |
| 汇总与 benchmark | `report_active_benchmark.py`、`report_birdset_fusion.py`：读取对应 profile，报告写入本研究目录的 RESULTS.md，避免覆盖历史报告 |

历史 Xeno 少样本适配脚本仍是冻结的旧模型/旧 support 协议。运行含 PCEN 的新训练必须显式 `--legacy-reset`，不能自动把旧基模型与连续状态输入拼在一起。新的连续状态 support 特征已准备；本次未将旧适配结果标为新协议结果，也未补跑新的正式少样本矩阵。

旧裁片式数据预处理的 PCEN 路径也要求 `--legacy-reset`；当前录音级提取入口为 `prepare_pcen_stateful.py` 和 `sync_pcen_stateful_external.py`。完整缓存组装与激活分别为 `prepare_full_chain_profile.py`、`activate_pcen_full_chain.py`，禁止覆盖已有缓存版本。

## 量化与部署边界

新训练导出 `model.frontend.json`（独立训练入口为模型同名侧文件）：绑定模型 SHA-256、各通道特征规格/状态、输入顺序及拟合的归一化参数。严格 INT8 元数据携带该信息，校准数据已在模型输入域。单独 `convert.py` 会用对应源训练数据及已保存参数校准，并拒绝 PCEN 模式不匹配或无前端契约的转换。

历史 `shared/deployment_contract.json` 不改写。连续 PCEN 及外部归一化需要固件前端 API v2 适配，现有固件打包工具在写入/同步前拒绝这类不兼容输入；不能仅替换模型数组就声称板端更新完成。本次没有烧录、UART 回放或 STM32 时延验证。

## 验证与正式重跑

最终工程审计：`exports/pcen_full_chain_update_v2/validation_summary.json`，状态 passed。11 个独立进程测试模块共 42 项测试通过；6 个训练后严格 INT8 模型、15 个动态融合 FP32 模型、16 个合成维度配置和 15 个合成九类融合配置通过检查。99 个从既有同步集复制的文件与原文件哈希一致。部署防护验证确认两个旧打包入口均拒绝不兼容输入，且不写出误导性部署文件。

本次执行独立版本的工程验证：

- `exports/pcen_full_chain_v2_smoke_single`：完整源训练 1 轮，PCEN 的 FP32/INT8 与 DB3V/SSW 评估。
- `exports/pcen_full_chain_v2_smoke_stages`：PCEN 配对的五位置各训练 1 轮，共 10 份 FP32/INT8 报告。
- `exports/pcen_full_chain_v2_smoke_dynamic`：每类各 2 条训练/验证录音的小子集，5 个配对 × uniform/global/dynamic，仅 FP32。
- `outputs/pcen_chain_test_modules/summary.json`：按模块独立进程运行回归测试。TensorFlow 线程配置为进程全局，直接把全部测试放在同一个进程会发生线程配置冲突，因此采用隔离测试入口 `tools/run_experiment_tests.py`。

以上 1 轮/小子集结果只验证链路，不加入论文性能排名，也不用于推断模型提升；并行工程检查中的主机时延不是正式 benchmark。

正式重跑命令（默认完整训练预算；链路工程更新阶段未启动，后续结果更新任务已完成本轮主矩阵）：

```powershell
.venv/Scripts/python.exe src/experiments/benchmark_active_training.py
.venv/Scripts/python.exe src/experiments/run_fusion_stages_8class.py --external
.venv/Scripts/python.exe src/experiments/run_matched_single_baselines_8class.py
.venv/Scripts/python.exe src/experiments/report_active_benchmark.py
.venv/Scripts/python.exe src/experiments/report_birdset_fusion.py
```

重置对照在训练和汇总时都加 `--dataset-profile configs/datasets/pcen_reset_v2.json`；匹配单特征脚本用 `--study exports/fusion_stages_pcen_reset_v2`。当前正式 PCEN 连续状态性能证据仍见 `docs/PCEN_STATEFUL_PERFORMANCE.md`，其中模型与这次工程验证模型分别保存。
