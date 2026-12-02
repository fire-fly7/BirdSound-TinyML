"""Re-extract available historical source WAV windows to check frontend compatibility."""
from pathlib import Path
import numpy as np
import librosa
from research_pipeline import ROOT,read,write,digest
from feature_frontends import resolve,extract

def main():
    rows=[];audio={};missing=[]
    for feature in ("LogMel","PCEN","MFCC"):
        folder=ROOT/"src/dataset_processing/output"/(feature+"_dataset_A_8class")
        manifest=read(folder/"split_manifest.json")
        cached=np.load(folder/"train_data.npy",mmap_mode="r")
        recording_indices=np.load(folder/"train_recording_index.npy")
        for label in range(8):
            choices=[(i,r) for i,r in enumerate(manifest["train"]) if r["label"]==label and (ROOT/r["path"]).exists()]
            if not choices:
                missing.append(dict(feature=feature,label=label));continue
            i,record=choices[0];path=ROOT/record["path"]
            if str(path) not in audio:audio[str(path)]=librosa.load(path,sr=16000,mono=True)[0]
            second=record["selected_slice_indices"][0]
            segment=audio[str(path)][second*16000:(second+1)*16000]
            fresh=extract(segment[None,:],resolve({},feature))[0]
            reference=np.asarray(cached[np.flatnonzero(recording_indices==i)[0]])
            rows.append(dict(feature=feature,label=label,recording_id=record["recording_id"],second=second,
                waveform_sha256=digest(path),maximum_absolute_error=float(np.max(np.abs(fresh-reference))),
                mean_absolute_error=float(np.mean(np.abs(fresh-reference))),
                passed=bool(np.allclose(fresh,reference,rtol=1e-4,atol=1e-4))))
    result=dict(status="passed" if len(rows)==24 and all(r["passed"] for r in rows) else "incomplete_or_mismatch",
        scope="one available historical training window per species and feature; not full cache re-generation",
        external_raw_audio_recheck="not performed; searched first canonical external clip was not located locally",
        rows=rows,missing=missing,implementation_sha256=digest(Path(__file__)))
    write(ROOT/"exports/fusion_stages_birdset8_v1/feature_cache_spotcheck.json",result)
    print(dict(status=result["status"],checks=len(rows),largest_error=max(r["maximum_absolute_error"] for r in rows)))

if __name__=="__main__":main()
