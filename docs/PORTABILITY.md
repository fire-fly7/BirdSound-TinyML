# 项目迁移与数据恢复

本仓库保存代码、配置、研究协议、已训练的小型H5/TFLite检查点与结果表。原始音频、特征缓存、逐片段预测数组、虚拟环境和临时展示文件不进入Git。完整数据来源见 `reproducibility/dataset_links.json`：BirdSet固定revision及132个官方文件链接/大小/SHA-256，DB3V固定DOI/下载地址/MD5。下载前确认各录音的许可证与署名义务；Xeno-canto焦点录音许可证可能各异。

`reproducibility/metadata_snapshot.json.gz`仅保存JSON来源信息、固定划分与标注配方，不包含音频、特征或预测。保留这些元信息是为了恢复同一批样本，避免重新抽样改变研究协议。元信息文件哈希见 `metadata_lock.json`。

## 环境

验证环境是64位Python 3.11.9（历史冻结要求补丁号一致），Windows CPU/TensorFlow 2.19；Linux x86-64 CPU可按同一入口安装。其他Python版本、macOS/ARM、GPU/CUDA需单独验证，不能保证逐位一致。建议预留至少100GB，下载完整分片可能需要更多空间；恢复前先查看数据链接中的文件大小。FFmpeg为历史音频转换可选依赖，DB3V的RAR解压需要7-Zip或unrar。Linux建议安装 `libsndfile1`、`unrar`。

```bash
git clone https://github.com/fire-fly7/BirdSound-TinyML.git
cd BirdSound-TinyML
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tools/portable_project.py doctor
python -m unittest discover -s src/experiments -p test_public_protocol_v3.py
```

Windows用 `py -3.11 -m venv .venv` 创建环境，然后用 `.venv/Scripts/python.exe` 代替上文python。无需激活也能执行。可选外部基线安装 `requirements-baselines.txt`；`environment-windows-py311.txt`是原机器完整包清单，仅作证据，不直接用于跨平台安装。

## 恢复当前数据：按需显式执行

下面命令会下载大量公开数据，不能省略到“首次运行自动下载”。所有命令从仓库根目录执行。使用已保存的划分，不重新运行旧plan/activate阶段。

```bash
# 仅恢复JSON元信息；拒绝覆盖不同内容
python tools/portable_project.py restore-metadata
# 源训练录音：按固定selection和shard索引从官方分片获取
python src/dataset_processing/prepare_birdset_focal8.py acquire
# SSW support/test使用的原始长录音
python src/dataset_processing/sync_pcen_stateful_external.py acquire
# DB3V归档校验及解压；目标须包含extracted/data_wav_8s_2
python src/row_dataset/data_crawler_DB3V.py --extract
# 从固定录音、窗口顺序、状态边界重建当前活动缓存
python tools/rebuild_current_features.py source
python tools/rebuild_current_features.py db3v
python tools/rebuild_current_features.py ssw
python tools/rebuild_current_features.py verify
```

新入口直接从当前元信息重建缓存，不依赖旧版被忽略的npy。已有数组不会被改写；中断遗留`.tmp`不会被当作完成缓存。严格verify比较原始manifest中的哈希；不同系统的音频解码/数值库可能产生浮点差异。出现差异必须记录新环境、新数据版本并验证容差，禁止为通过检查而重写历史哈希。当前入口恢复PCEN状态时仍消费原始录音的前序上下文。

## 新公开测试集

```bash
python src/dataset_processing/audit_birdset_public_expansion.py metadata
python src/dataset_processing/prepare_public_soundscapes_v3.py acquire --datasets POW HSN SNE
python tools/restore_public_results.py caches
python src/dataset_processing/validate_public_expansion_v3.py
```

恢复入口会在临时目录生成数据，只有全部数组匹配历史哈希才安装到缓存目录，并保留原始摘要；原评估入口会校验已存在的预测数组，因此无预测数组时使用上述专用恢复入口，不能直接跳过完整性检查。public_manifests已通过元信息恢复，不需重复audit。完整扩展SSW的195120段仅有划分元信息，原实验未生成完整特征；若需要，另执行acquire/prepare的 `--datasets SSW`，不要把它解释为已完成的新结果。

## 模型、评估与续做研究

80个当前模型及严格INT8文件位于 `exports/pcen_multiseed_public_v3/runs` 和 `sealed_checkpoints.json`指向的seed42目录。训练/测试流程已完成，480份结果见 `multiseed_summary.csv`、`paired_confirmation_statistics.json`。预测数组不上传，可在恢复数据后重新计算；因此只克隆仓库不能立刻重新运行依赖npy的统计汇总。

```bash
# 已恢复数据、版本一致时重建公开测试预测，再汇总
python tools/restore_public_results.py predictions
python src/experiments/report_public_multiseed_v3.py
```

历史冻结门禁会核验Python/库版本、代码、数据、模型和前端SHA。不要重冻或覆盖已有协议来绕过跨环境差异。若开展全新训练，在新输出目录/新协议下复制设计，而不是在已封存目录上训练；元信息中所有旧结果仍属于其原始环境。

旧Xeno研究、听审包和板端演示不是当前必需运行链。其音频需按各自清单重新获取；未人工听审的Other候选不能作正式第九类。固件独立仓库：https://github.com/fire-fly7/BirdSound-STM32 。当前模型的实板验证仍需模型/固件哈希与原始日志闭环，主机INT8结果不代替实板测量。

## 迁移验证范围

交付前会从Git索引导出不含本地数据的干净副本，执行环境检查、元信息恢复、固定协议/模型SHA核验、10项纯合成协议测试和模型加载/推理检查。此检查验证可移植入口与文件依赖，不代表已在另一台物理设备完成全量数据下载、72次重新训练或实板测试。

可选EfficientNet-XCL参考模型不随仓库分发，其模型/配置下载链接与SHA也记录在dataset_links.json的optional_external_baseline。按文件名放入 `exports/external_baselines_8class_v1/assets/efficientnet/`，原始SSW_test5s分片按固定soundscape_revision下载到assets/ssw并写revision.txt；该评估脚本使用分片原始音频，不使用本地一秒特征替代。

交付验证记录见 `reproducibility/portability_validation.json`；恢复元信息后，可用 `python tools/check_portable_models.py` 复核80个检查点并运行8种代表模型的合成输入推理。该检查不需要下载音频。
