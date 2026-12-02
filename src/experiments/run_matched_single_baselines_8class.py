"""Matched standardized single-feature baselines, queued after fusion training."""
import csv
import os
from pathlib import Path
import time


def main():
    import argparse
    from training_dataset_registry import load_profile
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",type=Path)
    args=parser.parse_args()
    study=(args.study or root/load_profile()["experiment_output"]).resolve()
    if not (study/"progress.json").exists():raise RuntimeError("Run the matching fusion study first")
    output=study/"single_baselines";output.mkdir(parents=True,exist_ok=True)
    while (study/".run.lock").exists():
        time.sleep(20)
    import json
    if json.loads((study/"progress.json").read_text())["status"]!="complete":
        raise RuntimeError("Fusion experiment did not finish normally")
    import numpy as np
    import tensorflow as tf
    from run_fusion_stages_8class import paired, Wrapper, dataset_dirs, audit_inputs
    from run_channel_fusion import Fp32Predictor, evaluate_xeno, evaluate_db3v, evaluate_birdset
    from research_pipeline import read,write,digest
    from shared.deployment_contract import CONTRACT
    from construct_model.DS_CNN_Model import create_model
    from int8_inference import FeatureInputSpec,StrictInt8Predictor,convert_strict_int8
    from evaluate_int8_experiments import aggregate_recordings
    from evaluate_db3v import classification_metrics
    from preflight_dimensions import model_macs
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    lock=output/".run.lock";handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(handle)
    try:
        dirs={f:dataset_dirs(f) for f in ("LogMel","PCEN")}
        reference=read(study/"protocol.json")
        if reference.get("dataset_directories"):
            dirs={f:{k:Path(p) for k,p in d.items()} for f,d in reference["dataset_directories"].items()}
        else:
            dirs={f:dataset_dirs(f, "legacy") for f in ("LogMel","PCEN")}
            for feature,path in reference.get("training_directories",{}).items():dirs[feature]["xeno"]=Path(path)
        source=dirs["LogMel"]["xeno"]
        hashes=audit_inputs(dirs,CONTRACT["labels"])
        if hashes!=reference["dataset_sha256"]:
            raise ValueError("Baseline and fusion datasets differ")
        seed,epochs=reference["seed"],reference["epochs"]
        protocol=dict(seed=seed,epochs=epochs,standardize=True,recording_balanced=True,labels=CONTRACT["labels"],
            reference_protocol_sha256=digest(study/"protocol.json"),dataset_sha256=hashes,
            implementation_sha256=digest(Path(__file__)),status="eight_class_full_source_development")
        if (output/"protocol.json").exists() and read(output/"protocol.json")!=protocol:
            raise ValueError("Baseline identity changed")
        write(output/"protocol.json",protocol)
        y,w,yv,index=[np.load(source/f) for f in ("train_label.npy","train_sample_weight.npy",
            "validation_label.npy","validation_recording_index.npy")]
        class SingleAdapter:
            def __init__(self,predictor,channel):self.predictor,self.channel=predictor,channel
            def predict(self,values):return self.predictor.predict(values[...,self.channel])
        rows=[]
        for kind,pair,channel in (("logmel","duplicate",0),("pcen","pcen",1),("delta","delta",1)):
            dest=output/"runs"/kind;dest.mkdir(parents=True,exist_ok=True)
            arrays=paired(dirs,"xeno","train_data.npy",pair)
            norm=[[float(a.mean(dtype=np.float64)),float(a.std(dtype=np.float64))] for a in arrays]
            x=((arrays[channel]-norm[channel][0])/norm[channel][1]).astype(np.float32)
            validation=paired(dirs,"xeno","validation_data.npy",pair)[channel]
            xv=((validation-norm[channel][0])/norm[channel][1]).astype(np.float32)
            del arrays,validation
            write(output/"progress.json",dict(feature=kind,status="training",completed_reports=len(rows)))
            if not (dest/"training.json").exists():
                tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
                model=create_model((32,40,1),8)
                class Score(tf.keras.callbacks.Callback):
                    def on_epoch_end(self,epoch,logs=None):
                        p=np.concatenate([np.asarray(model(xv[i:i+128,...,None],training=False)) for i in range(0,len(xv),128)])
                        truth,prob=aggregate_recordings(yv,p,index)
                        logs["val_recording_macro_f1"]=classification_metrics(truth,prob,CONTRACT["labels"])["macro_f1"]
                model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")
                options=tf.data.Options();options.threading.private_threadpool_size=2
                data=tf.data.Dataset.from_tensor_slices((x[...,None],y,w)).shuffle(len(x),seed=seed).batch(32).with_options(options)
                history=model.fit(data,epochs=epochs,verbose=2,callbacks=[Score(),
                    tf.keras.callbacks.ModelCheckpoint(dest/"best.keras",monitor="val_recording_macro_f1",mode="max",save_best_only=True),
                    tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1",mode="max",patience=8,restore_best_weights=True)])
                model.save(dest/"model.h5",include_optimizer=False)
                write(dest/"training.json",dict(normalization=norm,parameters=model.count_params(),macs=model_macs(model),
                    model_sha256=digest(dest/"model.h5"),history=history.history))
            info=read(dest/"training.json")
            from frontend_runtime import contract,write_contract
            feature={"logmel":"LogMel","pcen":"PCEN","delta":"DeltaLogMel"}[kind]
            write_contract(dest/"model.h5",contract(dirs,[feature],[norm[channel]]))
            if info["model_sha256"]!=digest(dest/"model.h5") or info["normalization"]!=norm:
                raise ValueError("Baseline checkpoint or normalization changed")
            spec=FeatureInputSpec(kind,(32,40),class_count=8)
            for precision in ("FP32","INT8"):
                write(output/"progress.json",dict(feature=kind,status="evaluating_"+precision,completed_reports=len(rows)))
                report=dest/f"{precision}.json"
                if report.exists():
                    rows.append(read(report)["summary"]);continue
                meta=None
                if precision=="FP32":
                    predictor=Fp32Predictor(tf.keras.models.load_model(dest/"model.h5",compile=False),spec)
                else:
                    selected=np.linspace(0,len(x)-1,256,dtype=int)
                    np.save(dest/"calibration.npy",x[selected])
                    meta=convert_strict_int8(dest/"model.h5",dest/"model.int8.tflite",spec,[dest/"calibration.npy"])
                    predictor=StrictInt8Predictor(dest/"model.int8.tflite",spec)
                def wrapped(dataset):return Wrapper(SingleAdapter(predictor,channel),dirs,dataset,pair,norm)
                labels=CONTRACT["labels"]
                internal=evaluate_xeno(wrapped("xeno"),source,labels)
                db=evaluate_db3v(wrapped("db3v"),dirs["LogMel"]["db3v"],labels,(32,40))
                ssw=evaluate_birdset(wrapped("ssw"),dirs["LogMel"]["ssw"],labels)
                row=dict(pair="single_"+kind,stage="single",seed=seed,precision=precision,
                    parameters=info["parameters"],macs=info["macs"],int8_bytes=meta["tflite_bytes"] if meta else None,
                    xeno_macro_f1=internal["recording_level"]["macro_f1"],
                    db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],
                    ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
                    ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"])
                write(report,dict(summary=row,xeno=internal,db3v=db,ssw=ssw,int8=meta,
                    model_sha256=info["model_sha256"],protocol_sha256=digest(output/"protocol.json")))
                rows.append(row)
                with (output/"results.csv").open("w",encoding="utf-8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                print(row,flush=True)
        write(output/"progress.json",dict(status="complete",completed_reports=len(rows),expected=6))
    except Exception as exc:
        write(output/"progress.json",dict(status="failed",error=str(exc)));raise
    finally:
        lock.unlink()


if __name__=="__main__":main()
