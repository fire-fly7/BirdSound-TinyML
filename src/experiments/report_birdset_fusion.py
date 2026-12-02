"""Verified active-cohort fusion comparisons against existing matched baselines."""
import csv
import argparse
from pathlib import Path
from training_dataset_registry import load_profile
from published_latency import timing_for
from research_pipeline import ROOT,read,write,digest

METRICS=("source_macro_f1","db3v_macro_f1","ssw_top1","ssw_singleton_macro_f1")
PAIRS={"pcen":"LogMel+PCEN","delta":"LogMel+Delta","duplicate":"LogMel+LogMel"}
STAGES={"input":"输入端","block1":"第一块后","block2":"第二块后","embedding":"池化后","decision":"概率平均"}

def per_class_rows(result,labels,family,pair,stage,precision):
    source=result["source"] if family=="single" else result["xeno"]
    groups={"source":source["recording_level"],
        "db3v":result["db3v"]["pooled"]["source_recording_level"],
        "ssw_singleton":result["ssw"]["globally_singleton_clip_level"]}
    rows=[]
    for dataset,metrics in groups.items():
        matrix=metrics["confusion_matrix"]
        if len(matrix)!=len(labels) or any(len(r)!=len(labels) for r in matrix):raise ValueError("Unexpected confusion shape")
        if sum(map(sum,matrix))!=metrics["samples"]:raise ValueError("Confusion support differs")
        for i,label in enumerate(labels):
            support=sum(matrix[i]);predicted=sum(row[i] for row in matrix);tp=matrix[i][i]
            rows.append(dict(family=family,pair=pair,stage=stage,precision=precision,dataset=dataset,label=label,
                support=support,predicted=predicted,precision_score=tp/predicted if predicted else 0.,
                recall=tp/support if support else 0.,f1=2*tp/(support+predicted) if support+predicted else 0.,
                supported_macro_member=support>0))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-profile',default=None)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args();profile=load_profile(args.dataset_profile)
    folder=args.folder or ROOT/profile['experiment_output']
    baseline=args.baseline or ROOT/'exports'/(profile['dataset_id']+'_performance_v1')
    folder=folder.resolve();baseline=baseline.resolve()
    protocol=read(folder/"protocol.json");baseproto=read(baseline/"protocol.json")
    if protocol["training_dataset_id"]!=baseproto["dataset_id"] or protocol["seed"]!=baseproto["seed"] or protocol["epochs"]!=baseproto["epochs"]:
        raise ValueError("Baseline protocol differs")
    for kind,feature in (("LogMel","LogMel"),("PCEN","PCEN"),("DeltaLogMel","LogMel")):
        for dataset,files in baseproto["dataset_sha256"][kind].items():
            for name,sha in files.items():
                if protocol["dataset_sha256"][dataset][name][feature]!=sha:raise ValueError("Baseline arrays differ")
    rows=[];evidence={};baselines={};latencies={};class_rows=[];input_contracts=[]
    for feature in baseproto["features"]:
        for precision in ("FP32","INT8"):
            path=baseline/"runs"/feature/(precision+".json")
            if not path.exists():raise ValueError("Missing measured baseline")
            result=read(path)
            if result["model_sha256"]!=digest(path.parent/"model.h5") or result["protocol_sha256"]!=digest(baseline/"protocol.json"):raise ValueError("Baseline changed")
            if precision=="INT8" and (not result["int8"]["strict_int8"] or result["int8"]["tflite_sha256"]!=digest(path.parent/"model.int8.tflite")):
                raise ValueError("Baseline INT8 changed")
            baselines[feature,precision]=dict(result['summary'])
            measured=timing_for(result)
            if measured:baselines[feature,precision].update(host_batch1_median_ms=measured['median_ms'],host_batch1_p95_ms=measured['p95_ms'])
            class_rows.extend(per_class_rows(result,protocol["labels"],"single",feature,"single",precision))
    for pair in protocol["pairs"]:
        for stage in protocol["stages"]:
            dest=folder/"runs"/f"{pair}_{stage}_{protocol['seed']}"
            for precision in ("FP32","INT8"):
                path=dest/(precision+".json")
                if not path.exists():continue
                result=read(path)
                if result["model_sha256"]!=digest(dest/"model.h5") or result["protocol_sha256"]!=digest(folder/"protocol.json"):
                    raise ValueError("Fusion evidence changed")
                if precision=="INT8" and (not result["int8"]["strict_int8"] or result["int8"]["tflite_sha256"]!=digest(dest/"model.int8.tflite")):
                    raise ValueError("Invalid strict INT8 evidence")
                if precision=="INT8":
                    training=read(dest/"training.json")
                    input_contracts.append(dict(pair=pair,stage=stage,
                        frontend_runtime=result['int8'].get('frontend_runtime'),
                        channel_order=["LogMel",{"pcen":"PCEN","delta":"DeltaLogMel","duplicate":"LogMel"}[pair]],
                        float_tensor_shape=[1,32,40,2],source_dtype="float32",
                        normalization=[dict(mean=m,std=s) for m,s in training["normalization"]],
                        transform_order="extract raw features; derive Delta if applicable; normalize each channel; stack; quantize",
                        delta_parameters=dict(window_length=5,polyorder=2,deriv=1,axis=1,mode="nearest") if pair=="delta" else None,
                        tflite_path=(dest/"model.int8.tflite").relative_to(ROOT).as_posix(),
                        tflite_sha256=result["int8"]["tflite_sha256"],integer_input_interface=result["int8"]["input"],
                        base_frontend_contract_sha256=result["int8"]["frontend_contract_sha256"]))
                row=dict(result["summary"]);row["source_macro_f1"]=row.pop("xeno_macro_f1")
                row["training_dataset_id"]=protocol["training_dataset_id"]
                timing_path=dest/"host_latency.json"
                if timing_path.exists():
                    timing=read(timing_path)
                    if timing["identity"]["model_sha256"]!=result["model_sha256"] or timing["identity"]["protocol_sha256"]!=digest(folder/"protocol.json"):
                        raise ValueError("Timing identity changed")
                    latencies[pair,stage,precision]=timing["timings"][precision]
                measured=timing_for(result) or latencies.get((pair,stage,precision),{})
                row["host_batch1_median_ms"]=measured.get("median_ms")
                row["host_batch1_p95_ms"]=measured.get("p95_ms")
                rows.append(row);evidence[str(path.relative_to(ROOT))]=digest(path)
                class_rows.extend(per_class_rows(result,protocol["labels"],"fusion",pair,stage,precision))
    keyed={(r["pair"],r["stage"],r["precision"]):r for r in rows};comparisons=[]
    for row in rows:
        singles=["LogMel"]+({"pcen":["PCEN"],"delta":["DeltaLogMel"],"duplicate":[]}[row["pair"]])
        repeated=keyed.get(("duplicate",row["stage"],row["precision"]))
        comparisons.append(dict(pair=row["pair"],stage=row["stage"],precision=row["precision"],
            matched_single_features=singles,
            against_each_single_pp={feature:{metric:100*(row[metric]-baselines[feature,row["precision"]][metric]) for metric in METRICS} for feature in singles},
            against_strongest_single_pp={metric:100*(row[metric]-max(baselines[f,row["precision"]][metric] for f in singles)) for metric in METRICS},
            against_duplicate_same_stage_pp={metric:100*(row[metric]-repeated[metric]) for metric in METRICS} if repeated else None))
    expected=len(protocol["pairs"])*len(protocol["stages"])*2
    complete=len(rows)==expected
    text=["# BirdSet 八类融合实验", "",f"状态：{'完成' if complete else '进行中'}，{len(rows)}/{expected} 份评估。单 seed {protocol['seed']}，每组最多 {protocol['epochs']} 轮。",
        "训练集固定为 BirdSet focal8 v1（1,254 条训练录音、424 条验证录音），录音者隔离；Other 暂缓。",
        "内部录音级 Macro-F1 早停，类别/录音均衡权重，训练统计归一化，训练窗校准严格 INT8。已有单特征基线与本轮数据哈希逐项一致，直接复用，不重复训练。", "",
        "| 特征配对 | 位置 | 精度 | 内部 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % | 参数 | MACs | INT8 KiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        scores=[f"{100*row[m]:.2f}" for m in METRICS]
        text.append("| "+" | ".join([PAIRS[row["pair"]],STAGES[row["stage"]],row["precision"],*scores,str(row["parameters"]),str(row["macs"]),
            f"{row['int8_bytes']/1024:.2f}" if row["int8_bytes"] else "—"])+" |")
    text += ["", "## 已测单特征基线", "",
        "| 特征 | 精度 | 内部 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % |", "|---|---|---:|---:|---:|---:|"]
    for (feature,precision),row in baselines.items():
        text.append("| "+" | ".join([feature,precision,*[f"{100*row[m]:.2f}" for m in METRICS]])+" |")
    text += ["", "## INT8 相对配对中较强单特征的差值", "",
        "每列分别取配对内单特征的较高值作参照，单位百分点。该参照可能随指标变化。", "",
        "| 配对 | 位置 | DB3V Δ | SSW Top-1 Δ | SSW 单种 F1 Δ |", "|---|---|---:|---:|---:|"]
    for comparison in comparisons:
        if comparison["precision"]!="INT8":continue
        differences=comparison["against_strongest_single_pp"]
        text.append("| "+" | ".join([PAIRS[comparison["pair"]],STAGES[comparison["stage"]],
            *[f"{differences[m]:+.2f}" for m in METRICS[1:]]])+" |")
    text += ["", "## INT8 相对同位置重复输入的差值", "",
        "该对照保持分支结构与参数量一致，单位百分点。结果未齐时不填补数值。", "",
        "| 配对 | 位置 | DB3V Δ | SSW Top-1 Δ | SSW 单种 F1 Δ |", "|---|---|---:|---:|---:|"]
    for comparison in comparisons:
        differences=comparison["against_duplicate_same_stage_pp"]
        if comparison["precision"]!="INT8" or comparison["pair"]=="duplicate" or differences is None:continue
        text.append("| "+" | ".join([PAIRS[comparison["pair"]],STAGES[comparison["stage"]],
            *[f"{differences[m]:+.2f}" for m in METRICS[1:]]])+" |")
    quantization=[]
    for row in rows:
        if row["precision"]!="INT8":continue
        fp=keyed.get((row["pair"],row["stage"],"FP32"))
        if fp:
            quantization.append(dict(pair=row["pair"],stage=row["stage"],
                int8_minus_fp32_pp={m:100*(row[m]-fp[m]) for m in METRICS}))
    if complete:
        text += ["", "## 本轮结果", ""]
        quantized=[r for r in rows if r["precision"]=="INT8"]
        for metric,title in zip(METRICS[1:],("DB3V F1","SSW Top-1","SSW 单种 F1")):
            best=max(quantized,key=lambda r:r[metric]);strong=max(baselines[f,"INT8"][metric] for f in baseproto["features"])
            text.append(f"融合组 {title} 最高：{PAIRS[best['pair']]} / {STAGES[best['stage']]}，{100*best[metric]:.2f}%；比四种单特征中的最高值变化 {100*(best[metric]-strong):+.2f} 个百分点。")
        wins=[c for c in comparisons if c["precision"]=="INT8" and c["pair"]!="duplicate" and
            c["against_duplicate_same_stage_pp"] and all(c["against_strongest_single_pp"][m]>0 and c["against_duplicate_same_stage_pp"][m]>0 for m in METRICS[1:])]
        text.append(f"同时在三项外部指标上超过配对强单特征和同位置重复输入对照的互补特征配置：{len(wins)} 个。单 seed 的描述性胜出仍不能证明统计显著或机制因果。")
    if latencies:
        text += ["", "## 桌面单窗口时延", "",
            "全部训练结束后测量，10 次预热、100 次 batch=1。含配对变换/归一化/拼接与推理，不含音频前端和 IO；FP32 Keras CPU 8 线程、INT8 TFLite CPU 4 线程。不同运行时不能直接推断板端加速。", "",
            "| 配对 | 位置 | FP32 中位 ms | INT8 中位 ms | INT8 P95 ms |", "|---|---|---:|---:|---:|"]
        for pair in protocol["pairs"]:
            for stage in protocol["stages"]:
                fp=latencies.get((pair,stage,"FP32"));q=latencies.get((pair,stage,"INT8"))
                if fp and q:text.append(f"| {PAIRS[pair]} | {STAGES[stage]} | {fp['median_ms']:.3f} | {q['median_ms']:.3f} | {q['p95_ms']:.3f} |")
    spotcheck=folder/"feature_cache_spotcheck.json"
    if spotcheck.exists():
        checked=read(spotcheck)
        error=max(r["maximum_absolute_error"] for r in checked["rows"])
        text += ["", "## 前端与缓存抽查", "",
            f"可用历史原始 WAV 按八种鸟、三种特征各抽查一个窗口，共 {len(checked['rows'])} 项；状态 `{checked['status']}`，最大绝对差 {error:.7g}。",
            "新旧提取代码的合成信号一致性测试亦通过。此处仅为抽样兼容性证据，外部原始音频未重新提取，历史缓存元数据也未完整记录生成代码版本；外部比较依赖本轮冻结的相同缓存和哈希。"]
    diagnostic=folder/"input_quantization_diagnostics.json"
    if diagnostic.exists():
        diagnosis=read(diagnostic)
        text += ["", "## 输入量化诊断", "",
            f"完成 {diagnosis['rows']} 条采样通道记录，详见 `input_quantization_diagnostics.csv`。",
            f"同一配对在五个位置是否使用相同输入量化尺度：{diagnosis['all_stages_share_same_input_scale_per_pair']}。",
            "若输入尺度相同，位置间精度变化不能单独归因于输入尺度差异；该检查未测量内部激活量化误差，不能据此确定完整机制。"]
    text += ["", "## 边界与复现", "",
        "DB3V 为 970 条源录音，SSW 为 18,265 个五秒片段；均为此前已观察的开发评估。SSW 单种 F1 仅覆盖支持类，不能当作完整八类多标签 F1。",
        "三个配对、五个位置同时比较存在开发选择偏差；需要多 seed 和新的确认测试。源标签与自动事件窗口仍为弱标签。",
        "中间融合带 1×1 投影，晚期融合有更多独立层；参数与容量随位置改变。重复输入对照可揭示部分容量效应，但不能完全隔离容量与位置。",
        "MACs 仅统计 Conv2D、SeparableConv2D 和 Dense 的乘加，不含拼接、归一化、激活、softmax、数据搬运或音频前端。",
        "所有位置均使用同一个两通道输入张量，INT8 两特征共享输入尺度；晚期融合不是两个独立量化尺度输入的模型。输入量化误差诊断使用采样窗口，不代替全量分类评估，也不能代表内部激活误差。",
        "概率平均为联合训练的两个 softmax 头平均。Delta 使用对称五帧差分，前端并非严格因果。",
        "INT8 模型大小和 MACs 不代表 STM32 实测时延或内存。无当前实板验收结论。", "",
        "融合输入顺序与训练期归一化参数另存 `fusion_input_contracts.json`。基础前端契约只定义声学特征；直接使用单特征固件输入不足以复现本轮结果。", "",
        "运行：`.venv/Scripts/python.exe src/experiments/run_fusion_stages_8class.py --external`。",
        "汇总：`.venv/Scripts/python.exe src/experiments/report_birdset_fusion.py`。"]
    (folder/'RESULTS.md').write_text("\n".join(text)+"\n",encoding="utf-8")
    if rows:
        with (folder/"comparison_all.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    combined=[]
    for (feature,precision),row in baselines.items():
        combined.append(dict(training_dataset_id=protocol["training_dataset_id"],family="single",pair=feature,stage="single",precision=precision,seed=protocol["seed"],
            parameters=row["parameters"],macs=row["macs"],model_file_bytes=row["model_bytes"],
            **{m:row[m] for m in METRICS},host_batch1_median_ms=row["host_batch1_median_ms"],host_batch1_p95_ms=row["host_batch1_p95_ms"]))
    for row in rows:
        dest=folder/"runs"/f"{row['pair']}_{row['stage']}_{row['seed']}"
        combined.append(dict(training_dataset_id=protocol["training_dataset_id"],family="fusion",pair=row["pair"],stage=row["stage"],precision=row["precision"],seed=row["seed"],
            parameters=row["parameters"],macs=row["macs"],model_file_bytes=(dest/("model.h5" if row["precision"]=="FP32" else "model.int8.tflite")).stat().st_size,
            **{m:row[m] for m in METRICS},host_batch1_median_ms=row["host_batch1_median_ms"],host_batch1_p95_ms=row["host_batch1_p95_ms"]))
    with (folder/"benchmark_with_baselines.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
    for row in class_rows:row["training_dataset_id"]=protocol["training_dataset_id"]
    with (folder/"per_class_benchmark.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(class_rows[0]));writer.writeheader();writer.writerows(class_rows)
    write(folder/"matched_score_differences.json",dict(comparisons=comparisons,status="descriptive_single_seed"))
    write(folder/"quantization_differences.json",dict(comparisons=quantization))
    write(folder/"fusion_input_contracts.json",dict(training_dataset_id=protocol["training_dataset_id"],labels=protocol["labels"],
        deployment_status="host validated only; firmware normalization, packing and operator integration not validated",models=input_contracts))
    write(folder/"evidence_summary.json",dict(status="complete" if complete else "in_progress",completed=len(rows),expected=expected,
        rows=rows,source_report_sha256=evidence,protocol_sha256=digest(folder/"protocol.json"),baseline_protocol_sha256=digest(baseline/"protocol.json")))
    print(dict(completed=len(rows),expected=expected))

if __name__=="__main__":main()
