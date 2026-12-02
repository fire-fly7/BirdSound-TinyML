"""Train and benchmark active eight-class source-only baselines with frozen provenance."""
from __future__ import annotations
import argparse
import csv
import os
import platform
from pathlib import Path
from time import perf_counter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
import numpy as np
import tensorflow as tf
from scipy.signal import savgol_filter
from training_dataset_registry import load_profile,feature_dir
from research_pipeline import ROOT,read,write,digest
from Tranin import load_data,validate_data
from construct_model.DS_CNN_Model import create_model
from run_channel_fusion import dataset_dirs,Fp32Predictor,evaluate_xeno,evaluate_db3v,evaluate_birdset,FILES
from evaluate_int8_experiments import aggregate_recordings,add_inference_stats
from evaluate_db3v import classification_metrics
from int8_inference import FeatureInputSpec,StrictInt8Predictor,convert_strict_int8
from preflight_dimensions import model_macs

def transform(values,kind):
    values=np.asarray(values,dtype=np.float32)
    return savgol_filter(values,5,2,deriv=1,axis=1,mode="nearest").astype(np.float32) if kind=="DeltaLogMel" else values

class NormalizedPredictor:
    def __init__(self,predictor,kind,norm):self.predictor,self.kind,self.norm=predictor,kind,norm
    def predict(self,values):
        scores=[];stats=[]
        for start in range(0,len(values),512):
            chunk=(transform(values[start:start+512],self.kind)-self.norm[0])/self.norm[1]
            p,s=self.predictor.predict(chunk.astype(np.float32));scores.append(p);stats.append(s)
        return np.concatenate(scores),add_inference_stats(stats)

def latency(predictor,values):
    for i in range(10):predictor.predict(values[i:i+1])
    times=[]
    for i in range(100):
        start=perf_counter();predictor.predict(values[i%len(values):i%len(values)+1]);times.append((perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
        repeats=100,warmup=10,batch_size=1,scope="host feature-array to probabilities; excludes audio frontend and IO")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile",default=None)
    parser.add_argument("--features",nargs="+",choices=("LogMel","PCEN","MFCC","DeltaLogMel"),default=["LogMel","PCEN","MFCC","DeltaLogMel"])
    parser.add_argument("--epochs",type=int,default=30);parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    profile=load_profile(args.dataset_profile);labels=profile["labels"]
    output=args.output or ROOT/"exports"/(profile["dataset_id"]+"_performance_v1")
    output.mkdir(parents=True,exist_ok=True)
    lock=output/".run.lock";handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(handle,str(os.getpid()).encode());os.close(handle)
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    try:
        dirs={};hashes={}
        for kind in args.features:
            base="LogMel" if kind=="DeltaLogMel" else kind
            dirs[kind]=dataset_dirs(base,profile)
            hashes[kind]={}
            for dataset,names in FILES.items():
                folder=dirs[kind][dataset]
                if read(folder/"label_map.json")!=dict(zip(labels,range(8))):raise ValueError("Class order changed")
                hashes[kind][dataset]={name:digest(folder/name) for name in (*names,"label_map.json")}
        protocol=dict(dataset_id=profile["dataset_id"],profile=profile,features=args.features,seed=args.seed,epochs=args.epochs,
            normalization="global mean/std from training windows per feature",weighting="class and source balanced",
            early_stopping="source recording macro-F1, patience 8",calibration="256 uniformly spaced training windows",
            dataset_sha256=hashes,implementation_sha256=digest(Path(__file__)),
            dependencies={name:digest(Path(__file__).with_name(name)) for name in ("Tranin.py","int8_inference.py","run_channel_fusion.py","evaluate_int8_experiments.py","evaluate_db3v.py")},
            tensorflow=tf.__version__,python=platform.python_version(),platform=platform.platform(),
            external_role="previously observed development evaluations; no external checkpoint selection",seeds_scope="single seed preliminary")
        if (output/"protocol.json").exists() and read(output/"protocol.json")!=protocol:raise ValueError("Frozen benchmark changed; use a new output")
        write(output/"protocol.json",protocol);rows=[]
        for kind in args.features:
            folder=dirs[kind]["xeno"];data=load_data(folder);validate_data(*data)
            base="LogMel" if kind=="DeltaLogMel" else kind
            raw,y,w,rawv,yv,index,_=data
            x=transform(raw,kind);xv=transform(rawv,kind)
            norm=[float(x.mean(dtype=np.float64)),float(x.std(dtype=np.float64))]
            if norm[1]<=0:raise ValueError("Constant feature")
            x=((x-norm[0])/norm[1]).astype(np.float32);xv=((xv-norm[0])/norm[1]).astype(np.float32)
            dest=output/"runs"/kind;dest.mkdir(parents=True,exist_ok=True)
            write(output/"progress.json",dict(feature=kind,status="training",completed_reports=len(rows)))
            if not (dest/"training.json").exists():
                tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(args.seed)
                model=create_model((*x.shape[1:],1),8)
                class Score(tf.keras.callbacks.Callback):
                    def on_epoch_end(self,epoch,logs=None):
                        p=np.concatenate([np.asarray(self.model(xv[i:i+128,...,None],training=False)) for i in range(0,len(xv),128)])
                        truth,prob=aggregate_recordings(yv,p,index)
                        logs["val_recording_macro_f1"]=classification_metrics(truth,prob,labels)["macro_f1"]
                        print("recording_macro_f1",logs["val_recording_macro_f1"],flush=True)
                model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")
                options=tf.data.Options();options.threading.private_threadpool_size=2
                batches=tf.data.Dataset.from_tensor_slices((x[...,None],y,w)).shuffle(len(x),seed=args.seed).batch(32).with_options(options)
                start=perf_counter()
                history=model.fit(batches,epochs=args.epochs,verbose=2,callbacks=[Score(),
                    tf.keras.callbacks.ModelCheckpoint(dest/"best.keras",monitor="val_recording_macro_f1",mode="max",save_best_only=True),
                    tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1",mode="max",patience=8,restore_best_weights=True)])
                model.save(dest/"model.h5",include_optimizer=False)
                write(dest/"training.json",dict(normalization=norm,parameters=model.count_params(),macs=model_macs(model),
                    model_sha256=digest(dest/"model.h5"),training_seconds=perf_counter()-start,history=history.history))
            info=read(dest/"training.json")
            if info["model_sha256"]!=digest(dest/"model.h5") or info["normalization"]!=norm:raise ValueError("Checkpoint changed")
            spec=FeatureInputSpec(kind,tuple(x.shape[1:]),class_count=8)
            from frontend_runtime import contract,write_contract
            write_contract(dest/"model.h5",contract({base:dirs[kind]},[kind],[norm]))
            for precision in ("FP32","INT8"):
                report=dest/f"{precision}.json"
                write(output/"progress.json",dict(feature=kind,status="evaluating_"+precision,completed_reports=len(rows)))
                if report.exists():
                    saved=read(report)
                    if saved["protocol_sha256"]!=digest(output/"protocol.json") or saved["model_sha256"]!=info["model_sha256"]:raise ValueError("Stale report")
                    if precision=="INT8" and saved["int8"]["tflite_sha256"]!=digest(dest/"model.int8.tflite"):raise ValueError("TFLite changed")
                    rows.append(saved["summary"]);continue
                meta=None
                if precision=="FP32":
                    predictor=Fp32Predictor(tf.keras.models.load_model(dest/"model.h5",compile=False),spec)
                    single=predictor
                else:
                    np.save(dest/"calibration.npy",x[np.linspace(0,len(x)-1,256,dtype=int)])
                    meta=convert_strict_int8(dest/"model.h5",dest/"model.int8.tflite",spec,[dest/"calibration.npy"])
                    predictor=StrictInt8Predictor(dest/"model.int8.tflite",spec)
                    single=StrictInt8Predictor(dest/"model.int8.tflite",spec,batch_size=1,num_threads=4)
                timing=latency(NormalizedPredictor(single,kind,norm),rawv)
                wrapped=NormalizedPredictor(predictor,kind,norm)
                internal=evaluate_xeno(wrapped,folder,labels)
                db=evaluate_db3v(wrapped,dirs[kind]["db3v"],labels,spec.feature_shape)
                ssw=evaluate_birdset(wrapped,dirs[kind]["ssw"],labels)
                row=dict(feature=kind,seed=args.seed,precision=precision,parameters=info["parameters"],macs=info["macs"],
                    model_bytes=(dest/"model.h5").stat().st_size if meta is None else meta["tflite_bytes"],
                    source_macro_f1=internal["recording_level"]["macro_f1"],
                    db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],
                    ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
                    ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"],
                    host_batch1_median_ms=timing["median_ms"],host_batch1_p95_ms=timing["p95_ms"])
                write(report,dict(summary=row,source=internal,db3v=db,ssw=ssw,int8=meta,host_latency=timing,
                    model_sha256=info["model_sha256"],protocol_sha256=digest(output/"protocol.json")))
                rows.append(row)
                with (output/"results.csv").open("w",encoding="utf-8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                print(row,flush=True)
        write(output/"progress.json",dict(status="complete",completed_reports=len(rows),expected=2*len(args.features)))
    except Exception as exc:
        write(output/"progress.json",dict(status="failed",error=str(exc)));raise
    finally:lock.unlink()

if __name__=="__main__":main()
