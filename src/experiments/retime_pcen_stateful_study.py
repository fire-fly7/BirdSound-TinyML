"""Repeat INT8 latency with a uniform wrapper, after all model/data jobs finish."""
import os
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from compare_pcen_stateful import DATA,STUDY,FEATURES,model_jobs
from research_pipeline import ROOT,read,write,digest
from int8_inference import FeatureInputSpec,StrictInt8Predictor

def main():
    if (STUDY/".evaluate.lock").exists() or (STUDY/".train.lock").exists():raise ValueError("Finish other jobs before timing")
    target=STUDY/"int8_repeated_latency.json"
    if target.exists():
        result=read(target)
        if result["implementation_sha256"]!=digest(Path(__file__)):raise ValueError("Frozen timing implementation changed")
    else:
        rows=[]
        for name,features,model_folder,_ in model_jobs():
            report=read(STUDY/"evaluation"/name/"INT8.json")
            model=STUDY/"evaluation"/name/"model.int8.tflite" if name in FEATURES else model_folder/"model.int8.tflite"
            if digest(model)!=report["int8"]["tflite_sha256"]:raise ValueError("INT8 changed")
            norm=read(model_folder/"training.json")["normalization"]
            if len(features)==1 and not isinstance(norm[0],list):norm=[norm]
            raw=[np.load(DATA/"source"/f/"validation_data.npy",mmap_mode="r") for f in features]
            predictor=StrictInt8Predictor(model,FeatureInputSpec(name,(32,40),channel_dimension=len(features),class_count=8),batch_size=1,num_threads=4)
            def invoke(i):
                parts=[((a[i:i+1]-m)/s).astype(np.float32) for a,(m,s) in zip(raw,norm)]
                return predictor.predict(parts[0] if len(parts)==1 else np.stack(parts,axis=-1))
            for i in range(100):invoke(i)
            times=[];rounds=[]
            for round_index in range(3):
                current=[]
                for k in range(1000):
                    i=(round_index*1000+k)%len(raw[0]);start=perf_counter();invoke(i)
                    current.append((perf_counter()-start)*1000)
                times.extend(current);rounds.append(float(np.median(current)))
            row=dict(model=name,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                per_round_median_ms=rounds,tflite_sha256=digest(model))
            rows.append(row);print(row,flush=True)
        result=dict(status="complete",implementation_sha256=digest(Path(__file__)),warmup=100,rounds=3,repeats_per_round=1000,
            batch_size=1,threads=4,processor=platform.processor(),logical_cpus=os.cpu_count(),rows=rows,
            scope="uniform wrapper: feature normalization, stacking, quantization, invoke, dequantization; excludes audio frontend and IO",
            evaluation_protocol_sha256=digest(STUDY/"evaluation_protocol.json"))
        write(target,result)
    text=["", "## 补充诊断与时延复测", "",
        "原始 JSON/CSV 中的初次时延测量保持不变。以下为统一轻量封装下的 INT8 复测：100 次预热，3 轮各 1,000 次，batch=1、4 线程；含归一化/拼接/量化及推理，不含音频前端和 IO。不同封装的调用开销不同，不应直接把两张时延表的差异解释为模型变化。", "",
        "| 模型 | INT8 中位 ms | P95 ms |", "|---|---:|---:|"]
    for r in result["rows"]:text.append(f"| {r['model']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} |")
    reset=read(STUDY/"evaluation/FusionReset/INT8.json");state=read(STUDY/"evaluation/FusionStateful/INT8.json")
    ratio=state["int8"]["input"]["scale"]/reset["int8"]["input"]["scale"]
    text += ["",f"融合输入的量化步长从 {reset['int8']['input']['scale']:.6f} 变为 {state['int8']['input']['scale']:.6f}，约为原来的 {ratio:.2f} 倍。",
        f"两版在 SSW 的输入截断比例分别为 {reset['ssw']['inference']['input_saturation_fraction']:.3g} 和 {state['ssw']['inference']['input_saturation_fraction']:.3g}。",
        "状态延续融合在 FP32 下已出现 SSW 退化，INT8 进一步扩大差距；不能将下降全归因于输入截断。共享尺度变粗是可验证的后续因素，但仍需独立输入尺度或缩放消融才能证明其因果作用。"]
    document=ROOT/"docs/PCEN_STATEFUL_PERFORMANCE.md"
    original=document.read_text(encoding="utf-8").split("\n## 补充诊断与时延复测")[0]
    document.write_text(original.rstrip()+"\n"+"\n".join(text)+"\n",encoding="utf-8")

if __name__=="__main__":main()
