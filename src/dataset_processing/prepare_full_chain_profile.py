"""Complete waveform-matched MFCC alongside frozen reset/stateful PCEN variants."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from collections import defaultdict
import numpy as np
import librosa
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"src/experiments"))
from research_pipeline import read,write,digest,project_path
from feature_frontends import resolve,extract
from sync_pcen_stateful_external import recording_name

OLD=ROOT/"src/dataset_processing/output/PCEN_stateful_external_v1"
OUT=ROOT/"src/dataset_processing/output/PCEN_full_chain_v2"
BASE=ROOT/"src/dataset_processing/output"
RAW=ROOT/"src/row_dataset/BirdSet_SSW_stateful_v1/audio"

def halo_clip(handle,start):
    sr=handle.samplerate;first=max(0,start-1);last=min(handle.frames,(start+6)*sr)
    handle.seek(first*sr);wave=handle.read(last-first*sr,dtype="float32",always_2d=True).mean(axis=1)
    wave=librosa.resample(wave,orig_sr=sr,target_sr=16000,res_type="soxr_hq")
    wave=wave[(start-first)*16000:(start-first+5)*16000]
    return np.pad(wave,(0,max(0,80000-len(wave))))[:80000]

def main():
    if OUT.exists():raise ValueError("Use a new dataset version")
    original=read(OLD/"validation_summary.json")
    if original["status"]!="passed":raise ValueError("Base synchronization incomplete")
    with tempfile.TemporaryDirectory(dir=BASE) as temporary:
        staging=Path(temporary)
        for part in ("source","db3v","ssw"):shutil.copytree(OLD/part,staging/part)
        source=staging/"source/MFCC";source.mkdir()
        for path in (BASE/"BirdSet_focal8_v1/MFCC").glob("*"):
            if path.suffix==".npy" or path.name=="label_map.json":shutil.copyfile(path,source/path.name)
        manifest=read(staging/"source/LogMel/split_manifest.json")
        write(source/"split_manifest.json",dict(manifest,feature_type="mfcc",feature_shape=[32,13]))
        db=BASE/"MFCC_DB3V_external_split_20shot_8class";shutil.copytree(db,staging/"db3v/MFCC")
        # Verify one physical PCM block in each region before reusing unchanged MFCC.
        checks=[]
        for region in (1,2,3):
            record=next(r for r in read(db/"manifest.json") if r["region"]==region)
            raw_path=project_path(record["path"])
            if not raw_path.exists():raw_path=ROOT/"src"/record["path"].replace(chr(92),"/")
            wave,_=librosa.load(raw_path,sr=16000,mono=True)
            expected=extract(wave.reshape(-1,16000),resolve({},"MFCC"))
            cached=np.load(db/f"region_{region}_data.npy",mmap_mode="r")[:len(expected)]
            np.testing.assert_allclose(expected,cached,atol=1e-4,rtol=2e-6)
            checks.append(dict(region=region,max_error=float(np.max(np.abs(expected-cached)))))
        ssw=staging/"ssw/MFCC";ssw.mkdir();shutil.copyfile(OLD/"ssw/LogMel/split_manifest.json",ssw/"split_manifest.json")
        jobs=defaultdict(list);arrays={};ref={}
        for split in ("support","test"):
            folder=ssw/split;folder.mkdir();old=OLD/"ssw/LogMel"/split
            prefix=split;manifest=read(old/"manifest.json")
            for name in (f"{prefix}_clip_index.npy",f"{prefix}_clip_multilabel.npy","label_map.json"):shutil.copyfile(old/name,folder/name)
            write(folder/"manifest.json",dict(manifest,feature_type="mfcc",feature_shape=[32,13]))
            arrays[split]=np.lib.format.open_memmap(folder/f"{prefix}_data.npy",mode="w+",dtype=np.float32,shape=(len(manifest["clips"])*5,32,13))
            ref[split]=np.load(old/f"{prefix}_data.npy",mmap_mode="r")
            for i,clip in enumerate(manifest["clips"]):
                recording,start=recording_name(clip["filepath"]);jobs[recording].append((start,split,i))
        verification=[]
        for number,(recording,clips) in enumerate(sorted(jobs.items())):
            path=RAW/(recording+".ogg");full=None;maximum=0.;fallback=False
            with sf.SoundFile(path) as handle:
                for start,split,index in sorted(clips):
                    wave=halo_clip(handle,start) if full is None else full[start*16000:(start+5)*16000]
                    if len(wave)<80000:wave=np.pad(wave,(0,80000-len(wave)))
                    segments=wave.reshape(5,16000)
                    logmel=extract(segments,resolve({},"LogMel"));reference=np.asarray(ref[split][index*5:(index+1)*5])
                    error=float(np.max(np.abs(logmel-reference)))
                    if error>1e-4 and full is None:
                        full,_=librosa.load(path,sr=16000,mono=True);fallback=True
                        wave=full[start*16000:(start+5)*16000];wave=np.pad(wave,(0,max(0,80000-len(wave))))
                        segments=wave.reshape(5,16000);logmel=extract(segments,resolve({},"LogMel"))
                        error=float(np.max(np.abs(logmel-reference)))
                    if error>1e-4:raise ValueError(f"Waveform alignment mismatch: {recording} second {start}: {error}")
                    maximum=max(maximum,error)
                    arrays[split][index*5:(index+1)*5]=extract(segments,resolve({},"MFCC"))
            verification.append(dict(recording_id=recording,clips=len(clips),max_logmel_error=maximum,full_decode_fallback=fallback))
            print(f"MFCC {number+1}/{len(jobs)} recordings",flush=True)
        for values in arrays.values():values.flush()
        del values;arrays.clear();ref.clear()
        files={str(p.relative_to(staging)):digest(p) for p in staging.rglob("*") if p.suffix in (".npy",".json")}
        write(staging/"manifest.json",dict(data_version="pcen_full_chain_v2",status="prepared",files=files,
            base_synchronization_sha256=digest(OLD/"validation_summary.json"),
            frontend_specs={k:resolve({},k) for k in ("LogMel","PCEN","PCENStateful","MFCC")},
            mfcc_db3v_spotchecks=checks,mfcc_waveform_verification=verification,
            waveform_policy="matched original waveforms for every frontend; preserve explicit reset control"))
        staging.replace(OUT)
    print(dict(output=str(OUT),files=len(files)),flush=True)

if __name__=="__main__":main()
