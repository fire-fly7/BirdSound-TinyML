"""Build a new source PCEN cache with recording history, preserving frozen window IDs."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"src/experiments"))
from research_pipeline import read,write,digest
from feature_frontends import resolve,extract_recording

def main():
    import librosa
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"src/dataset_processing/output/BirdSet_focal8_pcen_stateful_v1")
    args=parser.parse_args();destination=args.output.resolve()
    base=ROOT/"src/dataset_processing/output/BirdSet_focal8_v1"
    manifest=read(base/"manifest.json");spec=resolve({},"PCENStateful")
    if destination.exists():raise ValueError("Use a new output version; existing data are immutable")
    destination.parent.mkdir(parents=True,exist_ok=True)
    lock=destination.parent/(destination.name+".lock");fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            staging=Path(temporary);comparisons={};processed={}
            for split in ("train","validation"):
                parts=[];context_seconds=0;changed=0;maximum=0.
                legacy=np.load(base/"PCEN"/f"{split}_data.npy",mmap_mode="r");offset=0
                for i,record in enumerate(manifest[split]):
                    path=ROOT/record["path"]
                    if digest(path)!=record["source_sha256"]:raise ValueError("Raw audio changed")
                    wave,_=librosa.load(path,sr=16000,mono=True)
                    indices=record["selected_slice_indices"]
                    values=extract_recording(wave,spec,indices,recording_id=str(record["recording_id"]))
                    old=np.asarray(legacy[offset:offset+len(values)])
                    differences=np.max(np.abs(values-old),axis=(1,2))
                    changed+=int(np.sum(differences>1e-5));maximum=max(maximum,float(differences.max()))
                    parts.append(values);offset+=len(values);context_seconds+=indices[-1]+1
                    if (i+1)%50==0:print(f"{split}: {i+1}/{len(manifest[split])} recordings",flush=True)
                features=np.concatenate(parts)
                if features.shape!=legacy.shape or not np.isfinite(features).all():raise ValueError("Invalid features")
                np.save(staging/f"{split}_data.npy",features)
                for suffix in ("label","recording_index"):
                    shutil.copyfile(base/"PCEN"/f"{split}_{suffix}.npy",staging/f"{split}_{suffix}.npy")
                comparisons[split]=dict(windows=len(features),changed_windows=changed,maximum_absolute_difference=maximum)
                processed[split]=context_seconds
            for name in ("train_sample_weight.npy","label_map.json"):shutil.copyfile(base/"PCEN"/name,staging/name)
            updated=dict(manifest,dataset_id="birdset_focal8_pcen_stateful_v1",feature_type="PCENStateful",feature_shape=spec["shape"],
                feature_specs={"PCENStateful":spec},base_manifest_sha256=digest(base/"manifest.json"),
                context_seconds_processed=processed,comparison_to_reset_pcen=comparisons,
                external_stateful_features_ready=False,requires_retraining=True,
                implementation_sha256={name:digest(ROOT/"src/experiments"/name) for name in ("feature_frontends.py","pcen_stateful.py")})
            updated["files"]={p.name:digest(p) for p in staging.glob("*.npy")}
            write(staging/"split_manifest.json",updated)
            write(staging/"manifest.json",updated)
            staging.replace(destination)
        print(dict(output=str(destination),comparison=comparisons,context_seconds=processed),flush=True)
    finally:lock.unlink()

if __name__=="__main__":main()
