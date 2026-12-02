"""Measure fusion host batch-one latency after all training/evaluation has stopped."""
import os
import argparse
import platform
from pathlib import Path
from time import perf_counter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
import numpy as np
import tensorflow as tf
from scipy.signal import savgol_filter
from research_pipeline import ROOT,read,write,digest
from run_fusion_stages_8class import combine
from run_channel_fusion import Fp32Predictor
from int8_inference import FeatureInputSpec,StrictInt8Predictor

def main():
    from training_dataset_registry import load_profile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--dataset-profile',default=None)
    args=parser.parse_args();profile=load_profile(args.dataset_profile)
    folder=(args.folder or ROOT/profile['experiment_output']).resolve()
    if (folder/".run.lock").exists() or read(folder/"progress.json")["status"]!="complete":
        raise ValueError("Finish fusion training and evaluation before timing")
    protocol=read(folder/"protocol.json")
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    source={f:Path(p) for f,p in protocol["training_directories"].items()}
    left=np.load(source["LogMel"]/"validation_data.npy",mmap_mode="r")
    right=np.load(source["PCEN"]/"validation_data.npy",mmap_mode="r")
    spec=FeatureInputSpec("fusion_stages",(32,40),channel_dimension=2,class_count=8)
    for pair in protocol["pairs"]:
        for stage in protocol["stages"]:
            dest=folder/"runs"/f"{pair}_{stage}_{protocol['seed']}"
            training=read(dest/"training.json")
            if digest(dest/"model.h5")!=training["model_sha256"]:raise ValueError("Checkpoint changed")
            identity=dict(model_sha256=training["model_sha256"],protocol_sha256=digest(folder/"protocol.json"),
                implementation_sha256=digest(Path(__file__)),tensorflow=tf.__version__,repeats=100,warmup=10,
                processor=platform.processor(),logical_cpus=os.cpu_count(),platform=platform.platform(),
                fp32_threads=8,int8_threads=4,batch_size=1,
                scope="host raw feature arrays to probabilities; includes pair transform/normalization/stacking; excludes audio frontend and IO")
            target=dest/"host_latency.json"
            if target.exists():
                if read(target)["identity"]!=identity:raise ValueError("Timing protocol changed")
                continue
            timings={}
            for precision in ("FP32","INT8"):
                report=read(dest/(precision+".json"))
                if report["model_sha256"]!=training["model_sha256"]:raise ValueError("Report changed")
                if precision=="FP32":
                    predictor=Fp32Predictor(tf.keras.models.load_model(dest/"model.h5",compile=False),spec)
                else:
                    if digest(dest/"model.int8.tflite")!=report["int8"]["tflite_sha256"]:raise ValueError("INT8 changed")
                    predictor=StrictInt8Predictor(dest/"model.int8.tflite",spec,batch_size=1,num_threads=4)
                times=[]
                for iteration in range(110):
                    i=iteration if iteration<10 else iteration-10
                    start=perf_counter()
                    a=np.asarray(left[i:i+1])
                    b=np.asarray(right[i:i+1]) if pair=="pcen" else (
                        savgol_filter(a,5,2,deriv=1,axis=1,mode="nearest").astype(np.float32) if pair=="delta" else a)
                    probabilities,_=predictor.predict(combine((a,b),training["normalization"]))
                    elapsed=(perf_counter()-start)*1000
                    if iteration>=10:times.append(elapsed)
                    if not np.isfinite(probabilities).all() or probabilities.shape!=(1,8):raise ValueError("Invalid output")
                timings[precision]=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
            write(target,dict(identity=identity,timings=timings))
            print(dict(pair=pair,stage=stage,timings=timings),flush=True)

if __name__=="__main__":main()
