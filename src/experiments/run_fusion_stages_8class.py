"""Full-source eight-class fusion-stage experiment; FP32/strict INT8 and external development evaluation."""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from scipy.signal import savgol_filter
from run_channel_fusion import (dataset_dirs, audit_inputs, evaluate_xeno, evaluate_db3v,
    evaluate_birdset, Fp32Predictor, add_inference_stats)
from research_pipeline import ROOT, read, write, digest
from staged_fusion import create_model, STAGES
from shared.deployment_contract import CONTRACT
from int8_inference import FeatureInputSpec, StrictInt8Predictor, convert_strict_int8
from evaluate_int8_experiments import aggregate_recordings
from evaluate_db3v import classification_metrics
from preflight_dimensions import model_macs
from training_dataset_registry import load_profile,feature_dir

PAIRS = ("pcen", "delta", "duplicate")


def paired(dirs, dataset, filename, pair):
    left = np.load(dirs["LogMel"][dataset]/filename, mmap_mode="r")
    if pair == "pcen":
        right = np.load(dirs["PCEN"][dataset]/filename, mmap_mode="r")
    elif pair == "delta":
        right = savgol_filter(np.asarray(left), 5, 2, deriv=1, axis=1, mode="nearest").astype(np.float32)
    else:
        right = left
    return left,right


def combine(arrays, norm):
    return np.stack([(a-m)/s for a,(m,s) in zip(arrays,norm)], axis=-1).astype(np.float32)


class Wrapper:
    def __init__(self,predictor,dirs,dataset,pair,norm):
        self.predictor,self.dirs,self.dataset,self.pair,self.norm=predictor,dirs,dataset,pair,norm
    def predict(self,reference):
        filename=Path(reference.filename).name
        left=np.load(self.dirs["LogMel"][self.dataset]/filename,mmap_mode="r")
        right=np.load(self.dirs["PCEN"][self.dataset]/filename,mmap_mode="r") if self.pair=="pcen" else None
        scores,stats=[],[]
        for start in range(0,len(left),512):
            a=np.asarray(left[start:start+512])
            b=np.asarray(right[start:start+512]) if right is not None else (
                savgol_filter(a,5,2,deriv=1,axis=1,mode="nearest").astype(np.float32) if self.pair=="delta" else a)
            p,timing=self.predictor.predict(combine((a,b),self.norm))
            scores.append(p);stats.append(timing)
        return np.concatenate(scores),add_inference_stats(stats)


def train(dest,dirs,pair,stage,norm,seed,epochs):
    if (dest/"training.json").exists():
        info=read(dest/"training.json")
        if info["model_sha256"]!=digest(dest/"model.h5"):
            raise ValueError("Checkpoint changed")
        return info
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
    source=dirs["LogMel"]["xeno"]
    x=combine(paired(dirs,"xeno","train_data.npy",pair),norm)
    xv=combine(paired(dirs,"xeno","validation_data.npy",pair),norm)
    y,w,yv,index=[np.load(source/f) for f in ("train_label.npy","train_sample_weight.npy",
        "validation_label.npy","validation_recording_index.npy")]
    model=create_model((32,40,2),8,stage)
    class Score(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            p=np.concatenate([np.asarray(model(xv[i:i+128],training=False)) for i in range(0,len(xv),128)])
            truth,prob=aggregate_recordings(yv,p,index)
            logs["val_recording_macro_f1"]=classification_metrics(truth,prob,CONTRACT["labels"])["macro_f1"]
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")
    options=tf.data.Options();options.threading.private_threadpool_size=2
    data=tf.data.Dataset.from_tensor_slices((x,y,w)).shuffle(len(x),seed=seed).batch(32).with_options(options)
    start=perf_counter()
    history=model.fit(data,epochs=epochs,verbose=2,callbacks=[Score(),
        tf.keras.callbacks.ModelCheckpoint(dest/"best.keras",monitor="val_recording_macro_f1",mode="max",save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1",mode="max",patience=8,restore_best_weights=True)])
    model.save(dest/"model.h5",include_optimizer=False)
    info=dict(pair=pair,stage=stage,seed=seed,parameters=model.count_params(),macs=model_macs(model),
        normalization=norm,model_sha256=digest(dest/"model.h5"),history=history.history,
        training_seconds=perf_counter()-start)
    write(dest/"training.json",info)
    from frontend_runtime import contract,write_contract
    features=["LogMel", "PCEN" if pair=="pcen" else "DeltaLogMel" if pair=="delta" else "LogMel"]
    write_contract(dest/"model.h5",contract(dirs,features,norm))
    return info


def evaluate(dest,dirs,pair,stage,norm,seed,precision,external):
    path=dest/f"{precision}.json"
    if path.exists():
        return read(path)["summary"]
    info=read(dest/"training.json")
    if digest(dest/"model.h5")!=info["model_sha256"]:
        raise ValueError("Checkpoint changed")
    spec=FeatureInputSpec("fusion_stages",(32,40),channel_dimension=2,class_count=8)
    meta=None
    if precision=="FP32":
        predictor=Fp32Predictor(tf.keras.models.load_model(dest/"model.h5",compile=False),spec)
    else:
        arrays=paired(dirs,"xeno","train_data.npy",pair)
        indices=np.linspace(0,len(arrays[0])-1,256,dtype=int)
        np.save(dest/"calibration.npy",combine([a[indices] for a in arrays],norm))
        try:
            meta=convert_strict_int8(dest/"model.h5",dest/"pending.tflite",spec,[dest/"calibration.npy"])
            predictor=StrictInt8Predictor(dest/"pending.tflite",spec)
            os.replace(dest/"pending.tflite",dest/"model.int8.tflite")
            meta["tflite_path"]=str(dest/"model.int8.tflite")
        except Exception as exc:
            write(dest/"INT8_failure.json",dict(status="failed",error=str(exc)))
            return None
    labels=CONTRACT["labels"]
    xeno=evaluate_xeno(Wrapper(predictor,dirs,"xeno",pair,norm),dirs["LogMel"]["xeno"],labels)
    db=ssw=None
    if external:
        db=evaluate_db3v(Wrapper(predictor,dirs,"db3v",pair,norm),dirs["LogMel"]["db3v"],labels,(32,40))
        ssw=evaluate_birdset(Wrapper(predictor,dirs,"ssw",pair,norm),dirs["LogMel"]["ssw"],labels)
    row=dict(pair=pair,stage=stage,seed=seed,precision=precision,parameters=info["parameters"],macs=info["macs"],
        int8_bytes=meta["tflite_bytes"] if meta else None,xeno_macro_f1=xeno["recording_level"]["macro_f1"],
        db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"] if db else None,
        ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"] if ssw else None,
        ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"] if ssw else None)
    write(path,dict(summary=row,xeno=xeno,db3v=db,ssw=ssw,int8=meta,model_sha256=info["model_sha256"],
        protocol_sha256=digest(dest.parent.parent/"protocol.json"),status="eight_class_full_source_development"))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--dataset-profile",default=None,help="Active profile by default; use legacy for the historical Xeno cohort")
    parser.add_argument("--pairs",nargs="+",choices=PAIRS,default=list(PAIRS))
    parser.add_argument("--stages",nargs="+",choices=STAGES,default=list(STAGES))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    profile=load_profile(args.dataset_profile)
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    output=(args.output or ROOT/profile["experiment_output"]).resolve();output.mkdir(parents=True,exist_ok=True)
    lock=output/".run.lock";handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(handle,str(os.getpid()).encode());os.close(handle)
    try:
        dirs={f:dataset_dirs(f,profile) for f in ("LogMel","PCEN")}
        protocol_path=output/"protocol.json"
        identity=dict(seed=args.seed,epochs=args.epochs,pairs=args.pairs,stages=args.stages,external=args.external,
            dataset_profile=profile,dataset_directories={f:{k:str(p) for k,p in d.items()} for f,d in dirs.items()},
            training_dataset_id=profile["dataset_id"],training_directories={f:str(dirs[f]["xeno"]) for f in dirs},
            labels=CONTRACT["labels"],status="eight_class_full_source_development",early_stopping="source_recording_macro_f1",
            source_implementation_sha256={f:digest(Path(__file__).with_name(f)) for f in ("run_fusion_stages_8class.py","staged_fusion.py")})
        if protocol_path.exists():
            protocol=read(protocol_path)
            if any(protocol.get(k)!=v for k,v in identity.items()):
                raise ValueError("Frozen experiment configuration changed")
        else:
            hashes=audit_inputs(dirs,CONTRACT["labels"])
            write(protocol_path,dict(**identity,dataset_sha256=hashes))
        rows=[]
        for pair in args.pairs:
            arrays=paired(dirs,"xeno","train_data.npy",pair)
            norm=[[float(a.mean(dtype=np.float64)),float(a.std(dtype=np.float64))] for a in arrays]
            del arrays
            for stage in args.stages:
                dest=output/"runs"/f"{pair}_{stage}_{args.seed}";dest.mkdir(parents=True,exist_ok=True)
                write(output/"progress.json",dict(pair=pair,stage=stage,status="training",completed_reports=len(rows)))
                train(dest,dirs,pair,stage,norm,args.seed,args.epochs)
                for precision in ("FP32","INT8"):
                    write(output/"progress.json",dict(pair=pair,stage=stage,status="evaluating_"+precision,completed_reports=len(rows)))
                    row=evaluate(dest,dirs,pair,stage,norm,args.seed,precision,args.external)
                    if row is not None:
                        rows.append(row)
                        with (output/"results.csv").open("w",encoding="utf-8",newline="") as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                        print(row,flush=True)
        write(output/"progress.json",dict(status="complete",completed_reports=len(rows),expected=len(args.pairs)*len(args.stages)*2))
    finally:
        lock.unlink()


if __name__=="__main__":
    main()
