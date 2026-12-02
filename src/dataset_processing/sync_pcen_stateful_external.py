"""Synchronize stateful and matched reset frontends from frozen original recordings."""
import argparse
from collections import defaultdict
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"src/experiments"))
from research_pipeline import read,write,digest,project_path
from feature_frontends import resolve,extract
from pcen_stateful import StatefulPCEN,mel_spectrogram
from shared.deployment_contract import CONTRACT

RAW=ROOT/"src/row_dataset/BirdSet_SSW_stateful_v1"
OUT=ROOT/"src/dataset_processing/output/PCEN_stateful_external_v1"
BASE=ROOT/"src/dataset_processing/output"
KINDS=("LogMel","PCEN","PCENStateful")

def feature_chunks(wave,seconds,chunk_size=64):
    """Consume all prior seconds; batch filtering equals the per-window state API."""
    import librosa
    wanted=set(seconds)
    if not wanted or min(wanted)<0 or max(wanted)>=len(wave)//16000:raise ValueError("Invalid selected seconds")
    p=CONTRACT["pcen"];zi=None
    kwargs=dict(sr=16000,hop_length=CONTRACT["stft"]["hop_length"],gain=p["gain"],bias=p["bias"],
        power=p["power"],time_constant=p["time_constant"],eps=p["eps"],max_size=p["max_size"])
    for start in range(0,max(wanted)+1,chunk_size):
        stop=min(start+chunk_size,max(wanted)+1)
        segments=wave[start*16000:stop*16000].reshape(-1,16000)
        mels=mel_spectrogram(segments,resolve({},"PCENStateful"))
        flat=mels.transpose(1,0,2).reshape(40,-1)
        values,zi=librosa.pcen(flat*p["input_scale"],zi=zi,return_zf=True,**kwargs)
        chosen=[s for s in range(start,stop) if s in wanted]
        if not chosen:continue
        local=np.array(chosen)-start
        carried=values.reshape(40,len(segments),32).transpose(1,2,0)[local].astype(np.float32)
        from shared.legacy.pcen_reset import from_mel
        reset=from_mel(mels[local],max_axis=1).transpose(0,2,1).astype(np.float32)
        logmel=extract(segments[local],resolve({},"LogMel"))
        yield chosen,dict(LogMel=logmel,PCEN=reset,PCENStateful=carried)

def source():
    import shutil
    original=BASE/"BirdSet_focal8_v1";stateful=BASE/"BirdSet_focal8_pcen_stateful_v1"
    destination=OUT/"source"
    if destination.exists():raise ValueError("Source version already exists")
    OUT.mkdir(parents=True,exist_ok=True)
    master=read(original/"manifest.json");sm=read(stateful/"manifest.json")
    if sm["base_manifest_sha256"]!=digest(original/"manifest.json"):raise ValueError("Source versions differ")
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        staging=Path(temporary)
        for kind in KINDS:
            dest=staging/kind;dest.mkdir()
            src=stateful if kind=="PCENStateful" else original/kind
            for name in ("train_data.npy","validation_data.npy","train_label.npy","validation_label.npy",
                "train_recording_index.npy","validation_recording_index.npy","train_sample_weight.npy","label_map.json"):
                shutil.copyfile(src/name,dest/name)
            common={k:master[k] for k in ("classes","sample_rate","coverage","train","validation")}
            write(dest/"split_manifest.json",dict(**common,dataset_id="pcen_streaming_sync_v1",feature_type=kind.lower(),feature_shape=[32,40]))
        staging.replace(destination)
    write(OUT/"source_provenance.json",dict(base_manifest_sha256=digest(original/"manifest.json"),
        stateful_manifest_sha256=digest(stateful/"manifest.json"),feature_specs={k:resolve({},k) for k in KINDS}))
    print("Source feature variants synchronized",flush=True)

def db3v():
    import librosa
    import shutil
    original=BASE/"PCEN_DB3V_external_split_20shot_8class";destination=OUT/"db3v"
    if destination.exists():raise ValueError("DB3V version already exists")
    OUT.mkdir(parents=True,exist_ok=True)
    manifests={"test":read(original/"manifest.json"),"support":read(original/"support_manifest.json")}
    jobs=defaultdict(dict);shapes={};rows={}
    for region in (1,2,3):
        name=f"region_{region}_data.npy";shapes[name]=np.load(original/name,mmap_mode="r").shape
    shapes["support_data.npy"]=np.load(original/"support_data.npy",mmap_mode="r").shape
    offsets=defaultdict(int)
    for split,items in manifests.items():
        for item in items:
            filename="support_data.npy" if split=="support" else f"region_{item['region']}_data.npy"
            # Nested filename suffixes do not prove a global timeline. Each
            # available 8-second waveform is a proven contiguous recording unit.
            block=0
            key=(int(item["region"]),str(item["source_recording_id"]),Path(item["path"]).stem)
            if block in jobs[key]:raise ValueError("Same source block in both partitions")
            jobs[key][block]=(filename,offsets[filename],item)
            offsets[filename]+=int(item["slices"])
    for filename,shape in shapes.items():
        if offsets[filename]!=shape[0]:raise ValueError("Manifest/array order mismatch")
    all_blocks={key:{0:project_path(next(iter(items.values()))[2]["path"])} for key,items in jobs.items()}
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        staging=Path(temporary);arrays={};written={name:0 for name in shapes};contexts=[]
        for kind in KINDS:
            folder=staging/kind;folder.mkdir()
            arrays[kind]={name:np.lib.format.open_memmap(folder/name,mode="w+",dtype=np.float32,shape=shape) for name,shape in shapes.items()}
            for name in ("region_1_label.npy","region_2_label.npy","region_3_label.npy","support_label.npy","support_region.npy","label_map.json","split_manifest.json"):
                shutil.copyfile(original/name,folder/name)
            for name,items in (("manifest.json",manifests["test"]),("support_manifest.json",manifests["support"])):
                write(folder/name,[dict(r,feature_type=kind.lower()) for r in items])
        for number,(key,selected) in enumerate(sorted(jobs.items())):
            blocks=all_blocks[key];indices=sorted(b for b in blocks if b<=max(selected))
            if not set(selected)<=set(indices):raise ValueError("Missing selected original block")
            runs=[]
            for block in indices:
                if not runs or block!=runs[-1][-1]+1:runs.append([])
                runs[-1].append(block)
            used=0
            for run in runs:
                chosen=[b for b in run if b in selected]
                if not chosen:continue
                run=[b for b in run if b<=max(chosen)];pieces=[]
                for block in run:
                    wave,_=librosa.load(blocks[block],sr=16000,mono=True)
                    if len(wave)!=128000:raise ValueError("Expected complete 8-second DB3V block")
                    pieces.append(wave)
                wave=np.concatenate(pieces);start=run[0]*8
                lookup={}
                for block in chosen:
                    filename,offset,item=selected[block]
                    for second in range(int(item["slices"])):lookup[block*8+second-start]=(filename,offset+second)
                for seconds,features in feature_chunks(wave,lookup):
                    for i,second in enumerate(seconds):
                        filename,offset=lookup[second]
                        for kind in KINDS:arrays[kind][filename][offset]=features[kind][i]
                        written[filename]+=1
                used+=len(run)*8
            contexts.append(dict(region=key[0],source_id=key[1],clip_id=key[2],context_seconds=used,
                reset_boundary="each available 8-second clip; global timestamps unavailable"))
            if (number+1)%250==0:print(f"DB3V {number+1}/{len(jobs)} clips",flush=True)
        if written!=offsets:raise ValueError("Incomplete output assignment")
        for kind in arrays:
            for values in arrays[kind].values():values.flush()
        del values;arrays.clear()
        staging.replace(destination)
    write(OUT/"db3v_provenance.json",dict(sources=len({key[:2] for key in jobs}),clips=len(jobs),contexts=contexts,written_windows=written,
        waveform_policy="carry within each 8-second PCM clip; reset between clips because cross-clip timeline is not established",
        selected_manifest_sha256={s:digest(original/("manifest.json" if s=="test" else "support_manifest.json")) for s in manifests}))
    print(dict(sources=len({key[:2] for key in jobs}),clips=len(jobs),windows=written),flush=True)

def ssw():
    import librosa
    import shutil
    original=BASE/"PCEN_BirdSet_external_split_20shot_8class";destination=OUT/"ssw"
    if destination.exists():raise ValueError("SSW version already exists")
    acquired=read(RAW/"acquisition.json")
    if not acquired["complete"]:raise ValueError("Incomplete full recordings")
    OUT.mkdir(parents=True,exist_ok=True)
    manifests={s:read(original/s/"manifest.json") for s in ("support","test")};jobs={};recording_splits={}
    for split,manifest in manifests.items():
        for i,clip in enumerate(manifest["clips"]):
            name,start=recording_name(clip["filepath"])
            if name in recording_splits and recording_splits[name]!=split:raise ValueError("Support/test recording leakage")
            recording_splits[name]=split
            for second in range(start,start+5):
                if second in jobs.setdefault(name,{}):raise ValueError("Overlapping clip identities")
                jobs[name][second]=(split,i*5+second-start)
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        staging=Path(temporary);arrays={};written={s:0 for s in manifests};contexts=[]
        for kind in KINDS:
            arrays[kind]={};folder=staging/kind;folder.mkdir()
            shutil.copyfile(original/"split_manifest.json",folder/"split_manifest.json")
            for split,manifest in manifests.items():
                dest=folder/split;dest.mkdir()
                shape=(len(manifest["clips"])*5,32,40)
                arrays[kind][split]=np.lib.format.open_memmap(dest/f"{split}_data.npy",mode="w+",dtype=np.float32,shape=shape)
                for name in (f"{split}_clip_index.npy",f"{split}_clip_multilabel.npy","label_map.json"):shutil.copyfile(original/split/name,dest/name)
                write(dest/"manifest.json",dict(manifest,feature_type=kind.lower(),waveform_source="pinned original full recordings"))
        for number,(name,lookup) in enumerate(sorted(jobs.items())):
            path=RAW/"audio"/(name+".ogg")
            if digest(path)!=acquired["audio"][path.name]["sha256"]:raise ValueError("Raw recording changed")
            wave,_=librosa.load(path,sr=16000,mono=True)
            required=(max(lookup)+1)*16000;padding=max(0,required-len(wave))
            if padding>5*16000:raise ValueError("Full recording does not cover clip timestamps")
            if padding:wave=np.pad(wave,(0,padding))
            for seconds,features in feature_chunks(wave,lookup):
                for i,second in enumerate(seconds):
                    split,offset=lookup[second]
                    for kind in KINDS:arrays[kind][split][offset]=features[kind][i]
                    written[split]+=1
            contexts.append(dict(recording_id=name,split=recording_splits[name],context_seconds=max(lookup)+1,
                tail_padding_samples=padding,waveform_sha256=acquired["audio"][path.name]["sha256"]))
            print(f"SSW {number+1}/{len(jobs)}: {name}",flush=True)
        if any(written[s]!=len(m["clips"])*5 for s,m in manifests.items()):raise ValueError("Incomplete SSW assignment")
        for kind in arrays:
            for values in arrays[kind].values():values.flush()
        del values;arrays.clear()
        staging.replace(destination)
    write(OUT/"ssw_provenance.json",dict(contexts=contexts,written_windows=written,source_revision=acquired["revision"],
        waveform_policy="whole original recording, resampled once; same waveform for reset/stateful/LogMel",
        clip_manifest_sha256={s:digest(original/s/"manifest.json") for s in manifests}))
    print(dict(recordings=len(jobs),windows=written),flush=True)

def validate():
    import inspect
    from run_channel_fusion import audit_inputs
    from birdset_test_protocol import audit_dataset
    for part in ("source","db3v","ssw"):
        if not (OUT/part).is_dir():raise ValueError("Synchronization incomplete: "+part)
    labels=read(OUT/"source/LogMel/label_map.json")
    ordered=[name for name,_ in sorted(labels.items(),key=lambda item:item[1])]
    hashes={};audits={}
    for kind in ("PCEN","PCENStateful"):
        dirs={"LogMel":dict(xeno=OUT/"source/LogMel",db3v=OUT/"db3v/LogMel",ssw=OUT/"ssw/LogMel/test"),
            "PCEN":dict(xeno=OUT/"source"/kind,db3v=OUT/"db3v"/kind,ssw=OUT/"ssw"/kind/"test")}
        hashes[kind]=audit_inputs(dirs,ordered)
        audits[kind]=audit_dataset(dirs["PCEN"]["ssw"])
    if audits["PCEN"]["sample_identity_sha256"]!=audits["PCENStateful"]["sample_identity_sha256"]:
        raise ValueError("Changed canonical sample identities")
    for kind in KINDS:
        for split in ("support","test"):
            folder=OUT/"ssw"/kind/split;old=BASE/"PCEN_BirdSet_external_split_20shot_8class"/split
            clips=read(folder/"manifest.json")["clips"]
            if clips!=read(old/"manifest.json")["clips"]:raise ValueError("SSW clip order/labels changed")
            idx=np.load(folder/f"{split}_clip_index.npy")
            if not np.array_equal(idx,np.repeat(np.arange(len(clips)),5)):raise ValueError("SSW index order changed")
            for suffix in ("clip_index","clip_multilabel"):
                name=f"{split}_{suffix}.npy"
                if digest(folder/name)!=digest(old/name):raise ValueError("SSW labels or indices changed")
            x=np.load(folder/f"{split}_data.npy",mmap_mode="r")
            if x.shape!=(len(clips)*5,32,40) or not np.isfinite(x).all():raise ValueError("Invalid SSW array")
        old=BASE/"PCEN_DB3V_external_split_20shot_8class"
        for name in ("region_1_label.npy","region_2_label.npy","region_3_label.npy","support_label.npy","support_region.npy"):
            if digest(OUT/"db3v"/kind/name)!=digest(old/name):raise ValueError("DB3V labels changed")
        for name in ("region_1_data.npy","region_2_data.npy","region_3_data.npy","support_data.npy"):
            x=np.load(OUT/"db3v"/kind/name,mmap_mode="r");shape=np.load(old/name,mmap_mode="r").shape
            if x.shape!=shape or not np.isfinite(x).all():raise ValueError("Invalid DB3V array")
    waveform_changes=[]
    for kind in ("LogMel","PCEN"):
        for label,new,old,name in [
            ("db3v1",OUT/"db3v"/kind,BASE/(kind+"_DB3V_external_split_20shot_8class"),"region_1_data.npy"),
            ("db3v2",OUT/"db3v"/kind,BASE/(kind+"_DB3V_external_split_20shot_8class"),"region_2_data.npy"),
            ("db3v3",OUT/"db3v"/kind,BASE/(kind+"_DB3V_external_split_20shot_8class"),"region_3_data.npy"),
            ("ssw",OUT/"ssw"/kind/"test",BASE/(kind+"_BirdSet_external_split_20shot_8class")/"test","test_data.npy")]:
            a=np.load(new/name,mmap_mode="r");b=np.load(old/name,mmap_mode="r")
            selected=np.linspace(0,len(a)-1,min(512,len(a)),dtype=int);u=np.asarray(a[selected]);v=np.asarray(b[selected])
            waveform_changes.append(dict(feature=kind,dataset=label,windows=len(selected),
                mean_absolute_difference=float(np.abs(u-v).mean()),maximum_absolute_difference=float(np.max(np.abs(u-v))),
                correlation=float(np.corrcoef(u.ravel(),v.ravel())[0,1])))
    write(OUT/"waveform_refresh_diagnostics.json",dict(scope="uniform diagnostic windows; not classification results",rows=waveform_changes))
    raw_hashes={r["path"]:digest(project_path(r["path"])) for name in ("manifest.json","support_manifest.json")
        for r in read(BASE/"PCEN_DB3V_external_split_20shot_8class"/name)}
    write(OUT/"db3v_waveform_sha256.json",raw_hashes)
    files={}
    for part in ("source","db3v","ssw"):
        for path in (OUT/part).rglob("*"):
            if path.suffix in (".npy",".json"):files[str(path.relative_to(OUT))]=digest(path)
    source_prov=read(OUT/"source_provenance.json");ssw_prov=read(OUT/"ssw_provenance.json")
    master=dict(status="passed",version="pcen_streaming_sync_v1",labels=ordered,files=files,
        source_provenance=source_prov,source_revision=ssw_prov["source_revision"],
        db3v_context="state within each physical 8-second clip; cross-file timeline unavailable",
        ssw_context="all previous seconds of original long recording",ssw_test_identity=audits["PCENStateful"],
        paired_dataset_sha256=hashes,provenance_sha256={name:digest(OUT/name) for name in
            ("source_provenance.json","db3v_provenance.json","ssw_provenance.json","db3v_waveform_sha256.json","waveform_refresh_diagnostics.json")},
        stage_functions_sha256={fn.__name__:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() for fn in (feature_chunks,source,db3v,ssw)},
        frontend_dependency_sha256={name:digest(ROOT/"src/experiments"/name) for name in ("feature_frontends.py","pcen_stateful.py")})
    write(OUT/"validation_summary.json",master)
    print(dict(status="passed",files=len(files),ssw_test=audits["PCENStateful"]["clips_5s"],windows=audits["PCENStateful"]["slices_1s"]),flush=True)

def recording_name(name):
    match=re.fullmatch(r"(.+)_(\d+)_(\d+)\.ogg",Path(name).name)
    if not match or int(match[3])-int(match[2])!=5:raise ValueError("Unexpected five-second clip ID")
    return match[1],int(match[2])

def metadata():
    import requests
    import pyarrow.parquet as pq
    inventory=read(ROOT/"src/row_dataset/BirdSet_SSW_train_v1/source_inventory.json")
    record=next(f for f in inventory["files"] if f["path"]=="SSW/SSW_metadata_test.parquet")
    RAW.mkdir(parents=True,exist_ok=True);path=RAW/"SSW_metadata_test.parquet"
    if not path.exists():
        url=f"https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{inventory['revision']}/{record['path']}?download=true"
        response=requests.get(url,timeout=(20,90));response.raise_for_status()
        temporary=path.with_suffix(".part");temporary.write_bytes(response.content)
        if digest(temporary)!=record["lfs"]["oid"]:raise ValueError("Official metadata hash mismatch")
        temporary.replace(path)
    if digest(path)!=record["lfs"]["oid"]:raise ValueError("Metadata changed")
    clips={};wanted=set()
    for split in ("support","test"):
        folder=BASE/"PCEN_BirdSet_external_split_20shot_8class"/split
        manifest=read(folder/"manifest.json")
        clips[split]=manifest
        wanted.update(recording_name(c["filepath"])[0] for c in manifest["clips"])
    rows=pq.read_table(path).to_pylist()
    selected=[r for r in rows if Path(r["filepath"]).stem in wanted]
    found={Path(r["filepath"]).stem for r in selected}
    if found!=wanted:raise ValueError(f"Missing original recording metadata: {len(wanted-found)}")
    plan=dict(revision=inventory["revision"],metadata_sha256=digest(path),recordings=selected,
        requested_recordings=sorted(wanted),partitions={s:dict(clips=len(m["clips"]),
            recordings=len({recording_name(c["filepath"])[0] for c in m["clips"]})) for s,m in clips.items()},
        shards=[f for f in inventory["files"] if "/SSW_test_shard_" in f["path"]])
    write(RAW/"selection_plan.json",plan)
    print(dict(metadata_rows=len(rows),selected=len(selected),columns=list(rows[0]),first=selected[0],partitions=plan["partitions"]),flush=True)

def acquire():
    import requests
    plan=read(RAW/"selection_plan.json");wanted={Path(r["filepath"]).name for r in plan["recordings"]}
    audio=RAW/"audio";audio.mkdir(exist_ok=True)
    previous=read(RAW/"acquisition.json") if (RAW/"acquisition.json").exists() else {}
    acquired={n:r for n,r in previous.get("audio",{}).items() if (audio/n).exists() and digest(audio/n)==r["sha256"]}
    def scan(shard):
        found={};pending=wanted-set(acquired)
        if not pending:return dict(shard=shard["path"],audio={},status="already_complete")
        for attempt in range(3):
            try:
                url=f"https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{plan['revision']}/{shard['path']}?download=true&statefulscan={attempt}"
                with requests.get(url,stream=True,timeout=(20,90)) as response:
                    if response.status_code!=200:raise ValueError(f"Full stream required: HTTP {response.status_code}")
                    with tarfile.open(fileobj=response.raw,mode="r|gz",bufsize=1024*1024) as archive:
                        for member in archive:
                            name=Path(member.name).name
                            if not member.isfile() or name not in pending:continue
                            if member.size>512*1024*1024:raise ValueError("Unexpected recording size")
                            temporary=audio/(name+".part")
                            with archive.extractfile(member) as source,temporary.open("wb") as target:
                                while block:=source.read(1024*1024):target.write(block)
                            if temporary.stat().st_size!=member.size:raise ValueError("Truncated member")
                            temporary.replace(audio/name);pending.remove(name)
                            found[name]=dict(sha256=digest(audio/name),bytes=member.size,shard=shard["path"])
                return dict(shard=shard["path"],audio=found,status="complete")
            except Exception as exc:error=type(exc).__name__+":"+str(exc).split("https://")[0][:120]
        return dict(shard=shard["path"],audio=found,status="failed",error=error)
    logs=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(scan,plan["shards"]):
            acquired.update(result["audio"]);logs.append({k:v for k,v in result.items() if k!="audio"})
            write(RAW/"acquisition.json",dict(revision=plan["revision"],audio=acquired,logs=logs,
                complete=set(acquired)>=wanted,selected=len(wanted),acquired=len(acquired)))
            print(dict(shard=result["shard"],status=result["status"],acquired=len(acquired),wanted=len(wanted)),flush=True)
    if wanted-set(acquired):raise ValueError(f"Missing {len(wanted-set(acquired))} original recordings")

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("metadata","acquire","source","db3v","ssw","validate"))
    args=parser.parse_args();RAW.mkdir(parents=True,exist_ok=True)
    globals()[args.stage]()

if __name__=="__main__":main()
