"""Paired reset/stateful PCEN study with waveform-matched external controls."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from research_pipeline import ROOT,read,write,digest

DATA=ROOT/"src/dataset_processing/output/PCEN_stateful_external_v1"
STUDY=ROOT/"exports/pcen_stateful_sync_v1"
FEATURES={"PCENStateful":["PCENStateful"],"FusionStateful":["LogMel","PCENStateful"]}
OLD=ROOT/"exports/birdset_focal8_v1_performance_v1"
FUSION=ROOT/"exports/fusion_stages_birdset8_v1"

def arrays(split,features):
    return [np.load(DATA/"source"/f/f"{split}_data.npy",mmap_mode="r") for f in features]

def pack(values,norm):
    parts=[((np.asarray(a)-m)/s).astype(np.float32) for a,(m,s) in zip(values,norm)]
    return parts[0][...,None] if len(parts)==1 else np.stack(parts,axis=-1)

def train():
    import shutil
    import tensorflow as tf
    from construct_model.DS_CNN_Model import create_model as single
    from staged_fusion import create_model as fusion
    from evaluate_int8_experiments import aggregate_recordings
    from evaluate_db3v import classification_metrics
    from preflight_dimensions import model_macs
    from shared.deployment_contract import CONTRACT
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    STUDY.mkdir(parents=True,exist_ok=True)
    protocol=dict(seed=42,epochs=30,batch_size=32,patience=8,labels=CONTRACT["labels"],
        source_provenance=read(DATA/"source_provenance.json"),features=FEATURES,
        source_hashes={str(p.relative_to(DATA)):digest(p) for p in (DATA/"source").rglob("*.npy")},
        implementation_sha256=digest(Path(__file__)),tensorflow=tf.__version__,
        selection="source recording macro-F1 only; no external access during training")
    if (STUDY/"training_protocol.json").exists() and read(STUDY/"training_protocol.json")!=protocol:
        raise ValueError("Frozen source training protocol changed")
    write(STUDY/"training_protocol.json",protocol)
    snapshot=STUDY/"code_snapshot";snapshot.mkdir(exist_ok=True)
    shutil.copyfile(__file__,snapshot/"training_driver.py")
    lock=STUDY/".train.lock";handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(handle)
    try:
        source=DATA/"source/LogMel"
        y,w,yv,index=[np.load(source/f) for f in ("train_label.npy","train_sample_weight.npy","validation_label.npy","validation_recording_index.npy")]
        for name,features in FEATURES.items():
            dest=STUDY/"runs"/name;dest.mkdir(parents=True,exist_ok=True)
            raw=arrays("train",features);norm=[[float(a.mean(dtype=np.float64)),float(a.std(dtype=np.float64))] for a in raw]
            x=pack(raw,norm);xv=pack(arrays("validation",features),norm)
            if len(x)!=len(y) or len(xv)!=len(yv) or not np.isfinite(x).all() or not np.isfinite(xv).all():raise ValueError("Invalid source arrays")
            write(STUDY/"training_progress.json",dict(model=name,status="training"))
            if (dest/"training.json").exists():
                info=read(dest/"training.json")
                if info["model_sha256"]!=digest(dest/"model.h5") or info["normalization"]!=norm:raise ValueError("Checkpoint changed")
                continue
            tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(42)
            model=single((32,40,1),8) if len(features)==1 else fusion((32,40,2),8,"input")
            class Score(tf.keras.callbacks.Callback):
                def on_epoch_end(self,epoch,logs=None):
                    p=np.concatenate([np.asarray(self.model(xv[i:i+128],training=False)) for i in range(0,len(xv),128)])
                    truth,probs=aggregate_recordings(yv,p,index)
                    logs["val_recording_macro_f1"]=classification_metrics(truth,probs,protocol["labels"])["macro_f1"]
            model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")
            options=tf.data.Options();options.threading.private_threadpool_size=2
            batches=tf.data.Dataset.from_tensor_slices((x,y,w)).shuffle(len(x),seed=42).batch(32).with_options(options)
            start=perf_counter()
            history=model.fit(batches,epochs=30,verbose=2,callbacks=[Score(),
                tf.keras.callbacks.ModelCheckpoint(dest/"best.keras",monitor="val_recording_macro_f1",mode="max",save_best_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1",mode="max",patience=8,restore_best_weights=True)])
            model.save(dest/"model.h5",include_optimizer=False)
            write(dest/"training.json",dict(features=features,normalization=norm,parameters=model.count_params(),macs=model_macs(model),
                history=history.history,training_seconds=perf_counter()-start,model_sha256=digest(dest/"model.h5"),
                training_protocol_sha256=digest(STUDY/"training_protocol.json")))
        write(STUDY/"training_progress.json",dict(status="complete",models=2))
    finally:lock.unlink()

def model_jobs():
    jobs=[("LogMelReset",["LogMel"],OLD/"runs/LogMel",OLD/"runs/LogMel"),
        ("PCENReset",["PCEN"],OLD/"runs/PCEN",OLD/"runs/PCEN"),
        ("FusionReset",["LogMel","PCEN"],FUSION/"runs/pcen_input_42",FUSION/"runs/pcen_input_42")]
    jobs.extend((name,features,STUDY/"runs"/name,STUDY/"runs"/name) for name,features in FEATURES.items())
    return jobs

def evaluate():
    import tensorflow as tf
    from benchmark_active_training import NormalizedPredictor,latency
    from run_channel_fusion import Fp32Predictor,evaluate_xeno,evaluate_db3v,evaluate_birdset
    from run_fusion_stages_8class import Wrapper,combine
    from int8_inference import FeatureInputSpec,StrictInt8Predictor,convert_strict_int8
    from shared.deployment_contract import CONTRACT
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    if (STUDY/".train.lock").exists() or read(STUDY/"training_progress.json")["status"]!="complete":raise ValueError("Training incomplete")
    sync=read(DATA/"validation_summary.json")
    if sync["status"]!="passed":raise ValueError("Data synchronization incomplete")
    reference=read(OLD/"protocol.json")
    if reference["profile"]["manifest_sha256"]!=read(DATA/"source_provenance.json")["base_manifest_sha256"]:
        raise ValueError("Historical controls use a different source cohort")
    protocol=dict(training_protocol_sha256=digest(STUDY/"training_protocol.json"),
        synchronization_sha256=digest(DATA/"validation_summary.json"),implementation_sha256=digest(Path(__file__)),
        model_sha256={n:digest(p/"model.h5") for n,_,p,_ in model_jobs()},labels=CONTRACT["labels"],
        external_role="previously observed development sets, identical clip identities, all variants re-extracted from same original waveform",
        note="Historical numbers are not reused: frozen reset models are reevaluated on waveform-matched features")
    if (STUDY/"evaluation_protocol.json").exists() and read(STUDY/"evaluation_protocol.json")!=protocol:
        raise ValueError("Frozen evaluation changed")
    write(STUDY/"evaluation_protocol.json",protocol)
    lock=STUDY/".evaluate.lock";fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    rows=[]
    try:
        for name,features,model_folder,qfolder in model_jobs():
            dest=STUDY/"evaluation"/name;dest.mkdir(parents=True,exist_ok=True)
            info=read(model_folder/"training.json");norm=info["normalization"]
            if len(features)==1 and not isinstance(norm[0],list):norm=[norm]
            raw=arrays("train",features)
            expected=[[float(a.mean(dtype=np.float64)),float(a.std(dtype=np.float64))] for a in raw]
            np.testing.assert_allclose(norm,expected,atol=1e-12,rtol=1e-12)
            if digest(model_folder/"model.h5")!=info["model_sha256"]:raise ValueError("Control or trained checkpoint changed")
            spec=FeatureInputSpec(name,(32,40),channel_dimension=len(features),class_count=8)
            dirs={"LogMel":dict(xeno=DATA/"source/LogMel",db3v=DATA/"db3v/LogMel",ssw=DATA/"ssw/LogMel/test"),
                "PCEN":dict(xeno=DATA/"source"/features[-1],db3v=DATA/"db3v"/features[-1],ssw=DATA/"ssw"/features[-1]/"test")}
            for precision in ("FP32","INT8"):
                write(STUDY/"evaluation_progress.json",dict(model=name,precision=precision,completed=len(rows),expected=10))
                path=dest/(precision+".json")
                if path.exists():
                    cached=read(path)
                    if cached["protocol_sha256"]!=digest(STUDY/"evaluation_protocol.json"):raise ValueError("Stale result")
                    rows.append(cached["summary"]);continue
                meta=None
                if precision=="FP32":
                    predictor=Fp32Predictor(tf.keras.models.load_model(model_folder/"model.h5",compile=False),spec);one=predictor
                else:
                    target=qfolder/"model.int8.tflite"
                    if name in FEATURES:
                        calibration=pack([a[np.linspace(0,len(a)-1,256,dtype=int)] for a in raw],norm)
                        if len(features)==1:calibration=calibration[...,0]
                        np.save(dest/"calibration.npy",calibration)
                        meta=convert_strict_int8(model_folder/"model.h5",dest/"model.int8.tflite",spec,[dest/"calibration.npy"])
                        target=dest/"model.int8.tflite"
                    else:
                        original=read(qfolder/"INT8.json")
                        if original["int8"]["tflite_sha256"]!=digest(target):raise ValueError("Historical INT8 control changed")
                        meta=original["int8"]
                    predictor=StrictInt8Predictor(target,spec)
                    one=StrictInt8Predictor(target,spec,batch_size=1,num_threads=4)
                if len(features)==1:
                    wrapped=lambda dataset:NormalizedPredictor(predictor,features[0],norm[0])
                    first=lambda dataset:DATA/("ssw" if dataset=="ssw" else "source" if dataset=="xeno" else "db3v")/features[0]/("test" if dataset=="ssw" else "")
                    rawv=np.load(DATA/"source"/features[0]/"validation_data.npy",mmap_mode="r")
                    timing=latency(NormalizedPredictor(one,features[0],norm[0]),rawv)
                else:
                    wrapped=lambda dataset:Wrapper(predictor,dirs,dataset,"pcen",norm)
                    first=lambda dataset:dirs["LogMel"][dataset]
                    av=[np.asarray(a[:100]) for a in arrays("validation",features)]
                    times=[]
                    for it in range(110):
                        i=it if it<10 else it-10;start=perf_counter()
                        one.predict(combine([a[i:i+1] for a in av],norm))
                        if it>=10:times.append((perf_counter()-start)*1000)
                    timing=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
                internal=evaluate_xeno(wrapped("xeno"),first("xeno"),CONTRACT["labels"])
                db=evaluate_db3v(wrapped("db3v"),first("db3v"),CONTRACT["labels"],(32,40))
                ssw=evaluate_birdset(wrapped("ssw"),first("ssw"),CONTRACT["labels"])
                row=dict(model=name,precision=precision,source_macro_f1=internal["recording_level"]["macro_f1"],
                    db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
                    ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"],parameters=info["parameters"],
                    macs=info["macs"],model_bytes=(model_folder/"model.h5").stat().st_size if precision=="FP32" else meta["tflite_bytes"],
                    host_batch1_median_ms=timing["median_ms"],host_batch1_p95_ms=timing["p95_ms"])
                write(path,dict(summary=row,source=internal,db3v=db,ssw=ssw,int8=meta,host_latency=timing,
                    model_sha256=info["model_sha256"],model_folder=str(model_folder),protocol_sha256=digest(STUDY/"evaluation_protocol.json")))
                rows.append(row)
                with (STUDY/"results.csv").open("w",encoding="utf-8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                print(row,flush=True)
        write(STUDY/"evaluation_progress.json",dict(status="complete",completed=len(rows),expected=10))
    finally:lock.unlink()

def report():
    rows=[];hashes={}
    for path in sorted((STUDY/"evaluation").glob("*/*.json")):
        if path.name not in ("FP32.json","INT8.json"):continue
        r=read(path)
        if r["model_sha256"]!=digest(Path(r["model_folder"])/"model.h5"):raise ValueError("Model changed")
        if r["protocol_sha256"]!=digest(STUDY/"evaluation_protocol.json"):raise ValueError("Evaluation changed")
        if path.name=="INT8.json":
            target=path.parent/"model.int8.tflite" if r["summary"]["model"] in FEATURES else Path(r["model_folder"])/"model.int8.tflite"
            if not r["int8"]["strict_int8"] or digest(target)!=r["int8"]["tflite_sha256"]:raise ValueError("INT8 changed")
        rows.append(r["summary"]);hashes[str(path.relative_to(ROOT))]=digest(path)
    keyed={(r["model"],r["precision"]):r for r in rows}
    metrics=("source_macro_f1","db3v_macro_f1","ssw_top1","ssw_singleton_macro_f1");changes=[]
    for new,old in (("PCENStateful","PCENReset"),("FusionStateful","FusionReset")):
        for precision in ("FP32","INT8"):
            if (new,precision) in keyed and (old,precision) in keyed:
                changes.append(dict(model=new,reference=old,precision=precision,
                    delta_percentage_points={m:100*(keyed[new,precision][m]-keyed[old,precision][m]) for m in metrics}))
    text=["# 跨窗口 PCEN：同步数据与性能", "",f"完成 {len(rows)}/10 份评估。八类、seed 42、最多 30 轮、源录音验证 F1 早停。", "",
        "逐秒重置和状态延续使用相同音频、划分、标签、窗口与训练权重。源数据相同；外部特征全部从同一原始波形重提。旧重置模型权重冻结并重新评估，不直接搬用历史外部分数。",
        "SSW 按完整原始长录音从零顺序处理全部历史，再保留既定五秒片段；DB3V 无可靠跨文件全局时间映射，仅在每个实际连续八秒片段内保留状态，片段间重置。", "",
        "| 模型 | 精度 | 源 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % | KiB | 主机单窗 ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:text.append("| "+" | ".join([r["model"],r["precision"],*[f"{100*r[m]:.2f}" for m in metrics],f"{r['model_bytes']/1024:.2f}",f"{r['host_batch1_median_ms']:.3f}"])+" |")
    text += ["", "## 状态延续减重置对照：百分点", "",
        "| 模型 | 精度 | 源 Δ | DB3V Δ | SSW Top-1 Δ | SSW 单种 F1 Δ |", "|---|---|---:|---:|---:|---:|"]
    for r in changes:text.append("| "+" | ".join([r["model"],r["precision"],*[f"{r['delta_percentage_points'][m]:+.2f}" for m in metrics]])+" |")
    text += ["", "## 边界", "",
        "仅单 seed 和已观察的外部开发集，不能据此报告统计显著或独立确认泛化。源标签与自动事件窗口为弱标签；SSW 单种 F1 仅支持类，不是完整八类多标签 F1。",
        "保留原逐窗 STFT/32 帧网格，仅改变 PCEN IIR 状态；不是完整连续 STFT 或逐采样严格因果前端。",
        "桌面 CPU 时延含归一化/拼接和推理，不含音频前端；FP32 Keras 8 线程、INT8 TFLite 4 线程。未修改或验收 STM32 固件。",
        "旧活动训练配置和历史缓存保留。本轮使用独立同步数据版本与训练/评估协议。"]
    (ROOT/"docs/PCEN_STATEFUL_PERFORMANCE.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write(STUDY/"evidence_summary.json",dict(status="complete" if len(rows)==10 else "in_progress",completed=len(rows),expected=10,
        rows=rows,changes=changes,source_report_sha256=hashes,evaluation_protocol_sha256=digest(STUDY/"evaluation_protocol.json")))
    print(dict(completed=len(rows),expected=10))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("train","evaluate","report"))
    globals()[parser.parse_args().stage]()
