# 外部研究基线复现

本轮完成 TDNN＋BN 的八类同数据重训，以及 BirdSet EfficientNet-B1-XCL 公开权重在 SSW common 上的评估。两种基线分别对应架构对照和公开预训练模型参考。

## TDNN＋BN 同数据重训

根据 [DB3V 相关研究公开的 TDNN＋BN 实现](https://github.com/JianiD/bird_vocalization_db3v_improvement/blob/2588ba0f87fd091aa24ca0018d6f375ca8c396d4/TDNN2/tdnn_BN.py) 在 Keras 中重建。保留五层时序卷积的宽度、卷积核、膨胀率和均值＋样本标准差统计池化。输入适配为本项目的 1 秒 40 频带 LogMel，输出适配为八类。使用项目既定的 Adam、录音均衡权重、最多 30 轮、Xeno 验证集录音级 Macro-F1 早停，复用种子 42、123、2026。源论文的十类跨地区分数属于另一协议。

表中为 FP32 三种子均值 ± 样本标准差，单位为 %。Xeno 为 480 条内部验证录音，DB3V common 为 970 条源录音，BirdSet SSW common 为 18,265 个五秒片段。SSW 单物种 Macro-F1 只覆盖有正例的支持类。

| 模型 | 参数量 | Xeno 验证 Macro-F1 | DB3V 源录音 Macro-F1 | SSW Top-1 | SSW 纯单物种 Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 原 LogMel DS-CNN | 30,056 | 60.29 ± 1.81 | 64.65 ± 1.88 | 25.74 ± 2.37 | 19.72 ± 3.12 |
| 分别缩放的同帧融合 DS-CNN | 30,344 | 64.48 ± 1.43 | 70.08 ± 1.10 | 31.04 ± 0.89 | 22.38 ± 1.61 |
| TDNN＋BN | 4,526,456 | 62.36 ± 0.66 | 70.57 ± 2.59 | 29.26 ± 3.51 | 23.46 ± 2.54 |

TDNN 对比原 LogMel DS-CNN，DB3V Macro-F1 高 5.92 个百分点，SSW Top-1 高 3.53 个百分点。对比同帧融合 DS-CNN，DB3V 高 0.49 个百分点，SSW Top-1 低 1.77 个百分点。TDNN 参数约为融合版的 149 倍。三个种子使用同一批外部录音，结果描述训练重复下的表现。

**严格 INT8 未通过。** 三个检查点转换后的统计池化路径保留浮点张量。检查种子 42 的图确认了 `DEQUANTIZE → SQRT → CONCATENATION → QUANTIZE` 路径。运行目录里的 `model.int8.tflite` 是失败的转换产物。正式对比仅纳入已通过评估的 FP32 结果。

## EfficientNet-B1-XCL 预训练参考

使用 [BirdSet 官方权重](https://huggingface.co/DBD-research-group/EfficientNet-B1-BirdSet-XCL/tree/2db0607ef5c950f7d1a679663c0f4b89d029db6a)，输入按 [XCL 官方训练配置](https://github.com/DBD-research-group/BirdSet/blob/86a0777cae76f26d278391e63a6ae4da1bdec772/configs/experiment/birdset_neurips24/XCL/efficientnet.yaml) 使用 5 秒、32 kHz、2048 点 FFT、256 点帧移和 256 个 Mel 频带。按 eBird 代码匹配八个输出，按当前闭集口径评估。同一测试集内片段与 DS-CNN 的样本身份哈希一致。大规模预训练录音与评估集的逐条重叠尚未核验。

| 模型 | 参数量 | 权重文件 | SSW Top-1 | SSW 纯单物种 Macro-F1 |
|---|---:|---:|---:|---:|
| EfficientNet-B1-XCL，公开 FP32 权重 | 18,984,424 | 76,252,648 B | 66.97% | 63.83% |

## 复现入口

```powershell
.\.venv\Scripts\python.exe src/experiments/run_tdnn_baseline.py --output exports/external_baselines_8class_v1/tdnn_bn
.\.venv\Scripts\python.exe src/experiments/evaluate_birdset_xcl_baseline.py --assets exports/external_baselines_8class_v1/assets --output exports/external_baselines_8class_v1/efficientnet_xcl
```

[TDNN 逐种子 CSV](../exports/external_baselines_8class_v1/tdnn_bn/results.csv) · [TDNN 配对汇总](../exports/external_baselines_8class_v1/tdnn_bn/summary.json) · [EfficientNet 评估结果](../exports/external_baselines_8class_v1/efficientnet_xcl/results.json)
