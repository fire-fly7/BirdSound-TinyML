# 旧版逐窗口 PCEN 清理归档

当前实验仍由 `configs/datasets/active_training.json` 指向 PCENStateful。没有移动或改写已经进入正式评估的数据、模型和原始报告路径。

## 已清理

- 取消缺少活动配置时自动回退旧 Xeno/重置 PCEN 数据的行为；历史版本只能显式选择。
- `data_sugment_PCEN.py` 只启动连续状态提取，移除主入口中的 `--legacy-reset` 分支。
- 重置算法的三份内联实现合并到 `shared/legacy/pcen_reset.py`，仅供历史回放和显式重置对照调用。
- 旧源数据生成入口移至 `src/dataset_processing/legacy/prepare_reset_pcen.py`；需要指定新的输出目录。旧缓存禁止原地再生成。
- 42 份完全相同的旧 `.npy` 缓存合并为 22 组 NTFS 硬链接；预计减少 1,182,429,184 字节（约 1.10 GiB）重复占用。路径、文件内容和 SHA-256 均保持不变。
- 所有共享缓存设为只读，防止从旧路径覆盖同一份数据。

## 保留项与恢复

独有的历史数据、旧模型、v1 配置以及正式重置对照保留原位置，作为研究可追溯性依赖。它们不进入当前默认链路。`plan.json` 列出全部 129 个旧缓存文件及合并关系；没有删除独有数据。

`before_cleanup.zip` 保存清理前的相关入口、前端、测试与配置，成员校验和见 `snapshot_manifest.json`。`journal.json` 保存每个替换文件对应的 canonical 路径与 SHA-256。

需要历史重置数据时，在新的版本目录运行归档入口，例如：

```powershell
.venv/Scripts/python.exe src/dataset_processing/legacy/prepare_reset_pcen.py --output-dir src/dataset_processing/output/PCEN_reset_replay_new
```

需要独立缓存副本时，将 keeper 的内容复制到新的版本目录即可。不要原地修改只读共享缓存，不要把清理前的源代码直接覆盖到当前活动工作区；历史代码应在独立副本中恢复。

## 验证

`completed.json` 记录合并与磁盘空间变化；`validation_summary.json` 校验新旧提取输出逐位一致、当前活动模式、硬链接与只读属性，以及正式结果未改变。正式 50 份评估和论文证据保持原内容。

42 项回归测试与 7 项入口保护检查通过；保护检查覆盖当前入口拒绝旧开关、历史入口要求新目录，以及源/DB3V/SSW 重置预处理拒绝覆盖已有缓存。
