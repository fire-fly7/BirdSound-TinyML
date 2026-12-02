# 跨窗口 PCEN 状态（2026-11-15）

当前活动实验 profile 已将 `PCEN` 别名映射到 PCENStateful，完整训练/融合/外部评估/量化链见[PCEN 全实验链 v2](PCEN_FULL_CHAIN_V2.md)。下文“原 PCEN”指底层历史 kind 与冻结 v1 配置，仍保持逐窗口重置。

训练/验证、DB3V 与 SSW 的同步及首次配对性能测试已完成，见[状态延续性能报告](PCEN_STATEFUL_PERFORMANCE.md)。原重置版模型在同步波形上重新评估，未混用历史外部分数。

新增特征名 `PCENStateful`，原 `PCEN` 继续代表逐窗口重置的历史基线。新版保持 16 kHz 单声道、每秒 32×40 输出，以及原增益/压缩/平滑时间常数；更改的是平滑状态的生命周期。

## 实现规则

每个频带的背景估计按 `M[t] = (1-b) M[t-1] + b S[t]` 更新。上一秒保留的是 `librosa.pcen(..., return_zf=True)` 返回的 IIR 滤波延迟 `zf`，下一秒作为 `zi` 输入；不把 PCEN 输出误当作平滑状态。

- 同一录音、连续秒：继承状态。
- 新录音、重复秒、时间倒退或缺少中间秒：实时接口自动重置，防止串接无关音频。
- 离线抽样：先从录音第 0 秒顺序处理所有前置和间隔音频，再保留选中的窗口。例如选取 `[2,5,8]` 时实际处理 0–8 秒，不能只串接这三个窗口。
- 训练、验证的独立录音分别创建状态；不跨录音或数据分区传递。同一原始录音若拆成连续文件分片，应复用实时接口对象并提供相同录音 ID、连续的全局秒索引。
- 不完整的末尾一秒不产生训练窗口，也不会补造标签。

## 调用方式

```python
from feature_frontends import resolve, extract_recording
from pcen_stateful import StatefulPCEN

spec = resolve({}, "PCENStateful")

# 实时顺序处理：pcm0、pcm1 为各含 16000 样本的 float32 单声道数组。
stream = StatefulPCEN(spec)
f0 = stream.process_window(pcm0, recording_id="recording_a", second=0)
f1 = stream.process_window(pcm1, recording_id="recording_a", second=1)

# 离线完整录音，包含选中窗口之前/之间的真实音频。
features = extract_recording(wave, spec, [2, 5, 8], recording_id="recording_a")
```

无录音边界的 `extract(shuffled_windows, PCENStateful_spec)` 会明确报错，避免随机批次引入虚假的时间依赖。通用实验链路的 prepare 已接入按录音处理的接口；真实九类实验的 Other 听审门槛保持不变。

每次 `extract_recording` 调用都会创建新状态，因此应传入完整原始录音，不能将独立五秒裁剪伪装为完整时间上下文。按时间提取完成后，模型训练可以随机打乱已提取的特征窗口。

## 新源数据缓存

```powershell
.venv/Scripts/python.exe src/dataset_processing/prepare_pcen_stateful.py
```

默认生成 `src/dataset_processing/output/BirdSet_focal8_pcen_stateful_v1/`。沿用原 BirdSet 划分、标签、选中窗口、录音索引和训练权重，只重新提取 PCEN。目标目录已存在时拒绝覆盖。

`manifest.json` 记录原始音频校验值、基础划分哈希、新特征规格与实现哈希、实际处理的上下文秒数、与旧 PCEN 的差异。该目录仅包含新版 PCEN 源特征，不会自动改写 `configs/datasets/active_training.json`。

实际已生成并验证：

| 数据 | 训练 | 验证 |
|---|---:|---:|
| 源录音 | 1,254 | 424 |
| 保存窗口 | 8,430 | 2,991 |
| 相对旧 PCEN 改变的窗口 | 7,938 | 2,789 |
| 处理上下文秒数 | 59,964 | 30,115 |
| 特征均值 | 0.447418 | 0.444385 |
| 特征标准差 | 0.291600 | 0.304759 |

已核对 694 个实际位于录音第 0 秒的窗口与旧版一致。原缓存全部数组哈希、新旧标签/录音索引/权重一致性，以及旧三特征规格哈希均通过；细节见新缓存目录的 `validation_summary.json`。7 项状态/链路测试和 3 项旧前端回归检查通过。此处记录特征生成阶段的验收；后续训练和分类结果见上方性能报告。

旧模型的归一化参数和训练结果不适用于直接声明新版性能。后续对比必须重新训练，并在 DB3V/SSW 中按各自完整原始录音重新提取同策略特征；不能把新的源 PCEN 与旧的逐窗重置外部 PCEN 混合评估。

## 验证与适用边界

状态延续结果与同一个 Mel 帧序列一次性 PCEN 运算等价；首秒与旧 PCEN 一致；后续秒受历史影响。测试还覆盖跨录音/间隔/倒序重置、稀疏抽样保留上下文、状态副本隔离及 prepare 链路的录音边界。

本版保留原来的逐秒局部 STFT、中心填充和每秒 32 帧。它验证的是“只延续 PCEN IIR 状态”的效果，不是完整连续 STFT：原采样率与 hop=512 对应 31.25 帧/秒，局部 32 帧网格仍有边界/帧时钟近似。PCEN 平滑只使用过去帧，但整个前端不能据此宣称为逐采样严格因果。

基础 `shared/deployment_contract.json` 和历史固件没有修改。新状态数组当前由 Python/librosa 保存；STM32 持久状态、录音边界信号和 C/Python 数值一致性尚需另行实现与验收。
