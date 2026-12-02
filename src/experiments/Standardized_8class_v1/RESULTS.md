# 规范化实验结果

机读分数为 0–1，下表为百分数。v1 保留旧结果并补算公共 DB3V 基线；不包含新训练或新硬件实验。

## Baseline 与外部零样本泛化

| 前端 | 精度 | Xeno 验证 F1 | DB3V full 来源 F1（历史） | DB3V common 来源 F1（新补算） | BirdSet common Top-1 | BirdSet 纯单物种支持类 F1 |
|---|---|---:|---:|---:|---:|---:|
| MFCC | FP32 | 49.62 | 55.55 | 55.54 | 16.99 | 9.74 |
| MFCC | INT8 | 48.77 | 56.75 | 55.62 | 15.36 | 9.40 |
| LogMel | FP32 | 63.56 | 72.87 | 70.15 | 17.78 | 9.88 |
| LogMel | INT8 | 59.01 | 70.05 | 67.93 | 18.42 | 10.22 |
| PCEN | FP32 | 52.69 | 66.15 | 65.14 | 19.52 | 8.04 |
| PCEN | INT8 | 35.07 | 53.48 | 55.66 | 21.40 | 9.20 |

Xeno 是选型验证集；DB3V full 与 common 不同分母；BirdSet 是多标签 Top-1，不能与单标签 Macro-F1 相减。
BirdSet common 无 Setophaga_ruticilla 正例，支持类 F1 只覆盖有正例的类别。

## 既有预选策略的适配结果

只列原流程预先选中的策略，不按外部 test 重新选最大值。历史报告缺少当前样本身份 hash，此表为范围匹配的描述性并列，不计算未经身份复核的适配增益。

| 适配域 | 前端 | shot | 策略 | seed数 | FP32 目标指标 | INT8 目标指标 | INT8 Xeno验证 F1 |
|---|---|---:|---|---:|---:|---:|---:|
| birdset | LogMel | 5 | bn_head_replay | 3 | 20.31 ± 2.17 | 20.22 ± 5.03 | 53.14 ± 1.57 |
| birdset | LogMel | 10 | bn_head_replay | 3 | 20.39 ± 2.02 | 23.09 ± 4.19 | 54.40 ± 1.88 |
| birdset | LogMel | 20 | head_only | 3 | 18.66 ± 0.91 | 21.18 ± 1.76 | 55.62 ± 2.18 |
| birdset | MFCC | 5 | bn_head_replay | 3 | 20.06 ± 0.57 | 20.15 ± 0.82 | 48.39 ± 1.59 |
| birdset | MFCC | 10 | bn_head_replay | 3 | 19.88 ± 0.29 | 20.69 ± 0.57 | 47.81 ± 0.71 |
| birdset | MFCC | 20 | bn_head_replay | 3 | 23.89 ± 0.44 | 24.12 ± 1.43 | 47.72 ± 0.95 |
| birdset | PCEN | 5 | bn_head | 3 | 36.11 ± 1.11 | 19.78 ± 0.09 | 17.97 ± 2.16 |
| birdset | PCEN | 10 | bn_head | 3 | 37.56 ± 2.08 | 19.84 ± 0.04 | 19.03 ± 1.08 |
| birdset | PCEN | 20 | bn_head | 3 | 29.68 ± 0.41 | 19.28 ± 0.18 | 16.85 ± 1.33 |
| db3v | LogMel | 5 | head_only | 3 | 67.23 ± 0.48 | 63.79 ± 0.19 | 53.32 ± 0.32 |
| db3v | LogMel | 10 | bn_head_replay | 3 | 68.12 ± 0.38 | 66.67 ± 0.96 | 59.38 ± 0.50 |
| db3v | LogMel | 20 | bn_head_replay | 3 | 68.84 ± 0.68 | 67.73 ± 0.59 | 60.01 ± 1.32 |
| db3v | MFCC | 5 | head_only | 3 | 55.17 ± 0.20 | 54.63 ± 0.18 | 47.78 ± 0.31 |
| db3v | MFCC | 10 | bn_head_replay | 3 | 57.49 ± 0.27 | 56.17 ± 0.63 | 47.01 ± 0.50 |
| db3v | MFCC | 20 | bn_head_replay | 3 | 57.40 ± 0.86 | 56.99 ± 0.92 | 48.02 ± 0.55 |
| db3v | PCEN | 5 | full | 3 | 71.93 ± 0.48 | 55.20 ± 1.10 | 37.15 ± 0.50 |
| db3v | PCEN | 10 | full | 3 | 71.78 ± 1.00 | 46.09 ± 6.09 | 32.34 ± 2.42 |
| db3v | PCEN | 20 | full | 3 | 71.27 ± 0.20 | 37.73 ± 9.40 | 28.08 ± 4.86 |

± 为训练 seed 的样本 SD，不是 support 重采样方差或来源 bootstrap CI。DB3V 指标为源录音 Macro-F1，BirdSet 指标为五秒 Top-1。

## 新补算：同模型、同 query、同运行时的适配对照

代表组为历史预选的 LogMel 20-shot bn_head_replay，按既有推荐事先确定，不是本轮按 test 选择。区间只反映固定模型的来源抽样，不覆盖训练、support 或地点不确定性。

| 链路 | 精度 | 零样本 F1 | 适配 F1 | 差值 pp | 配对来源 bootstrap 95% CI（pp） |
|---|---|---:|---:|---:|---|
| db3v_strict_20shot_logmel_bn_head_replay_seed_123 | FP32 | 70.15 | 69.45 | -0.69 | [-3.40, +1.95] |
| db3v_strict_20shot_logmel_bn_head_replay_seed_123 | INT8 | 67.93 | 67.67 | -0.25 | [-3.76, +3.03] |
| db3v_strict_20shot_logmel_bn_head_replay_seed_2026 | FP32 | 70.15 | 68.95 | -1.20 | [-3.81, +1.46] |
| db3v_strict_20shot_logmel_bn_head_replay_seed_2026 | INT8 | 67.93 | 67.17 | -0.76 | [-3.85, +2.52] |
| db3v_strict_20shot_logmel_bn_head_replay_seed_42 | FP32 | 70.15 | 68.10 | -2.04 | [-4.72, +0.72] |
| db3v_strict_20shot_logmel_bn_head_replay_seed_42 | INT8 | 67.93 | 68.34 | +0.41 | [-2.52, +3.52] |

FP32 三 seed 适配均值 68.84% ± 0.68%，相对固定零样本差值均值 -1.31 pp。

INT8 三 seed 适配均值 67.73% ± 0.59%，相对固定零样本差值均值 -0.20 pp。

以上各 seed 的配对来源区间均包含零，不能据此宣称已确认适配收益或显著退化；不能把未显著差异解释为等价。

## 数据覆盖与尚缺实验

| 缺口 | 优先级 | 状态 | 内容 |
|---|---|---|---|
| G01 | P0 | completed | 三前端两精度 DB3V common 同口径基线 |
| G02 | P0 | completed | LogMel 20-shot 三 seed 适配配对复验及来源 CI |
| G03 | P0 | needs_new_independent_data | DB3V region 2 common 仅 3 条来源且仅 1 类，不能证明八类地区泛化 |
| G04 | P0 | needs_new_independent_data | BirdSet common 缺少 Setophaga_ruticilla 正例 |
| G05 | P1 | requires_new_training | 三前端 baseline 多个独立训练 seed；公平架构对照尚未形成 |
| G06 | P1 | requires_new_split_and_training | 重复 support draw，独立盲测与跨地点/时间复验 |
| G07 | P1 | requires_hardware_measurement | 新版模型/前端实板一致性、麦克风、峰值 RAM、连续实时性和功耗 |
| G08 | P1 | remaining_rechecks | 其余前端/shot 的适配配对来源置信区间 |

DB3V common 各地区来源/类别计数：

- region 1: 489 条独立来源，8/8 类，类别计数 [125, 70, 42, 77, 66, 4, 2, 103]
- region 2: 3 条独立来源，1/8 类，类别计数 [0, 3, 0, 0, 0, 0, 0, 0]
- region 3: 478 条独立来源，8/8 类，类别计数 [89, 150, 4, 52, 27, 52, 25, 79]

相同 query 上，适配结果可以低于零样本；本台账不将已完成适配等同于已证实收益。
