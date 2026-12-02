"""Sampled input-channel PTQ error; diagnostic only, separate from full-set scores."""
import csv
import math
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from research_pipeline import ROOT,read,write,digest
from run_channel_fusion import dataset_dirs

def main():
    folder=ROOT/"exports/fusion_stages_birdset8_v1"
    if (folder/".run.lock").exists():raise ValueError("Finish training before diagnostic")
    protocol=read(folder/"protocol.json")
    dirs={f:dataset_dirs(f) for f in ("LogMel","PCEN")}
    for feature,path in protocol["training_directories"].items():dirs[feature]["xeno"]=Path(path)
    sets=[("train","xeno","train_data.npy"),("validation","xeno","validation_data.npy"),
        *[(f"db3v_region_{r}","db3v",f"region_{r}_data.npy") for r in (1,2,3)],("ssw","ssw","test_data.npy")]
    rows=[]
    for pair in protocol["pairs"]:
        for stage in protocol["stages"]:
            dest=folder/"runs"/f"{pair}_{stage}_{protocol['seed']}"
            q=read(dest/"INT8.json");training=read(dest/"training.json")
            if digest(dest/"model.int8.tflite")!=q["int8"]["tflite_sha256"]:raise ValueError("TFLite changed")
            interface=q["int8"]["input"];scale=np.float32(interface["scale"]);zero=int(interface["zero_point"])
            for name,dataset,filename in sets:
                left=np.load(dirs["LogMel"][dataset]/filename,mmap_mode="r")
                indices=np.linspace(0,len(left)-1,min(512,len(left)),dtype=int)
                a=np.asarray(left[indices],dtype=np.float32)
                b=np.asarray(np.load(dirs["PCEN"][dataset]/filename,mmap_mode="r")[indices]) if pair=="pcen" else (
                    savgol_filter(a,5,2,deriv=1,axis=1,mode="nearest").astype(np.float32) if pair=="delta" else a)
                for channel,(values,norm,feature) in enumerate(zip((a,b),training["normalization"],
                    ("LogMel",{"pcen":"PCEN","delta":"DeltaLogMel","duplicate":"LogMel"}[pair]))):
                    values=((values-norm[0])/norm[1]).astype(np.float32)
                    codes=np.rint(values/scale)+zero
                    restored=(np.clip(codes,-128,127).astype(np.int8).astype(np.float32)-zero)*scale
                    mse=float(np.square(values-restored).mean(dtype=np.float64))
                    power=float(np.square(values).mean(dtype=np.float64))
                    rows.append(dict(pair=pair,stage=stage,dataset=name,channel=channel,feature=feature,
                        windows=len(indices),input_scale=float(scale),input_zero_point=zero,
                        clipped_fraction=float(np.mean((codes < -128)|(codes > 127))),mse=mse,
                        sqnr_db=10*math.log10(power/mse) if mse>0 and power>0 else None))
    with (folder/"input_quantization_diagnostics.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    scales={pair:sorted({r["input_scale"] for r in rows if r["pair"]==pair}) for pair in protocol["pairs"]}
    write(folder/"input_quantization_diagnostics.json",dict(status="complete",rows=len(rows),
        scope="uniform window samples, up to 512 per data file; input reconstruction error only; not full classification or activation quantization error",
        scales_by_pair=scales,all_stages_share_same_input_scale_per_pair=all(len(v)==1 for v in scales.values()),
        protocol_sha256=digest(folder/"protocol.json"),implementation_sha256=digest(Path(__file__))))
    print(dict(rows=len(rows),scales_by_pair=scales))

if __name__=="__main__":main()
