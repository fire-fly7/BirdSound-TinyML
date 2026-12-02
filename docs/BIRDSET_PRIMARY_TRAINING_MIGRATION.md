# BirdSet 主训练集迁移（2026-11-14）

新训练集的实际训练、FP32/严格 INT8 和外部开发评估见[性能测试报告](BIRDSET_PRIMARY_PERFORMANCE.md)。报告按已完成模型更新，未完成项不视为已有结果。

## 研究协议

主训练来源改为 BirdSet 的 **SSW train 焦点录音**，不是 SSW 声景测试录音。保留原八种鸟和标签顺序；Other 按当前指示暂缓。官方来源为 [BirdSet 数据仓库](https://huggingface.co/datasets/DBD-research-group/BirdSet)，冻结版本 `806ed2cda4ddcbe6efa194ccafff930aa0e557ce`。

BirdSet 焦点音频仍来自 Xeno-canto，不能作为独立平台来源或直接证明数据库规模增加。原始录音、逐条许可证和录音者元数据保留在本地选择清单中。音频不提交 Git。

元数据包含 3,362 条目标八类录音，质量等级为 A/B/C。按顺序排除 DB3V 原始录音 ID 重叠 1,053 条、旧 Xeno 验证录音重叠 263 条、伴随标签包含其他目标种 236 条、无检测事件 124 条，留下 1,686 条下载候选。该候选中有 786 条与旧训练源 ID 相同；与旧验证集隔离并不代表与所有旧数据独立。

下载后对原始文件做 SHA-256 校验，统一解码为 16 kHz 单声道，去除完全相同的 PCM 音频；若完全相同音频出现冲突标签，则排除相关记录。裁剪或重新编码导致的近重复检测尚未完成。

用录音者分组的分层五折划分取固定一折作验证（seed 42），同一录音者的全部录音仅属于一侧；同时检查录音 ID 和完整 PCM 哈希无交集。分组约束使实际录音比例为 74.7%/25.3%，不是精确 80/20。录音者名称归一化不能发现别名，应保留为限制。

每条录音最多均匀抽取 8 个一秒窗口，窗口须与自动检测事件至少重叠 0.2 秒。**这是焦点种弱标签和自动事件提议，不是逐秒人工真值**，窗口仍可能包含背景或伴随声。沿用当前前端：LogMel/PCEN 32×40，MFCC 32×13；三前端使用完全一致的源录音、窗口和标签。训练按类别总权重相同、同类源录音权重相同处理数量不平衡。

## 实际生成与验收

1,686 条候选全部下载。解码后排除 5 条完整 PCM 重复和 3 条无完整事件窗口的录音，最终保留 **1,678 条**。

| 数据 | 训练 | 验证 |
|---|---:|---:|
| 源录音 | 1,254 | 424 |
| 一秒窗口 | 8,430 | 2,991 |
| 录音者 | 251 | 65 |
| Agelaius phoeniceus | 280 | 80 |
| Cardinalis cardinalis | 247 | 93 |
| Certhia americana | 85 | 50 |
| Corvus brachyrhynchos | 99 | 17 |
| Setophaga aestiva | 117 | 34 |
| Setophaga ruticilla | 138 | 46 |
| Spinus tristis | 61 | 21 |
| Turdus migratorius | 227 | 83 |

各物种行单位为源录音。生成清单 `src/dataset_processing/output/BirdSet_focal8_v1/manifest.json` 是实际划分与数组哈希的权威记录；SHA-256 为 `77b06f12ec2a3d4edc4a30344391d4987915abe6bf9957384aa5c8fc5d250ba4`。

已通过：全部数组哈希、三前端有限值/形状/八类标签、训练类别总权重及同类录音权重一致、三前端 DS-CNN 实际前向推理、融合入口 LogMel/PCEN 配对与现有外部输入审计。4 项迁移单元检查及既有融合封装回归检查通过。检查不代表新模型训练或性能 benchmark 已完成。

## 训练与版本隔离

默认训练配置为 `configs/datasets/active_training.json`，版本副本为 `configs/datasets/birdset_focal8_v1.json`。启用前必须下载完整、生成特征并通过实际数组和 DS-CNN 前向检查。验证报告为 `outputs/birdset_focal_validation.json`。

单特征基线：

```powershell
.venv/Scripts/python.exe src/experiments/Tranin.py --feature LogMel --model DS_CNN_Model
```

新数据上的单组融合实验示例：

```powershell
.venv/Scripts/python.exe src/experiments/run_fusion_stages_8class.py --pairs pcen --stages input --external
```

单特征结果写入 `exports/birdset_focal8_v1_baseline/<feature>`，融合研究写入 `exports/fusion_stages_birdset8_v1`。同标准化单特征对照跟随相应融合研究冻结的数据目录。显式 `--dataset-profile legacy` 可读取旧 Xeno 数据；旧融合目录已冻结，代码改动后的重新运行应使用新的输出目录。

仅上述当前八类入口接入活动配置，其余历史实验脚本仍使用各自固定协议。九类审核门槛不变，不会将未核验 Other 自动加入。

## 论文结果边界

旧 2,400 条 Xeno 源录音及已完成 18 个模型的融合 benchmark 保留，全部仍属于旧数据协议。**更换主训练集不产生新准确率，也不能将旧指标作为 BirdSet 训练结果。** 新数据需要重新训练基线和融合方法，再进行同口径对比。

DB3V 和 SSW 声景沿用现有 support/评估划分，作为外部开发评估。BirdSet focal 的源 ID 已与 DB3V 排除重叠，但未完成训练音频与所有外部声景的内容近重复审计。外部集合被此前实验反复观察，不能再声称为未接触的确认测试。SSW common 与 singleton 标签协议及缺少部分目标种的问题仍需单独报告。

后续优先工作：同一新划分重新训练 LogMel/PCEN/MFCC 和融合对照；多 seed 与量化复验；人工抽查事件窗口标签；完成近重复审计，并另留新的确认评估数据。
