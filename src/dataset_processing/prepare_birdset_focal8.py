"""Pinned BirdSet focal acquisition, leakage filtering, feature preparation and activation."""
from __future__ import annotations
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src/experiments"))
from research_pipeline import read,write,digest
from feature_frontends import resolve,extract
from shared.deployment_contract import CONTRACT,CONTRACT_SHA256
RAW=ROOT/"src/row_dataset/BirdSet_SSW_train_v1"
OUTPUT=ROOT/"src/dataset_processing/output/BirdSet_focal8_v1"
CODES=("rewbla","norcar","brncre","amecro","yelwar","amered","amegfi","amerob")


def eligible(rows,db_ids,old_validation_ids):
    kept,reasons=[],Counter()
    for position,row in enumerate(rows):
        if row["ebird_code"] not in CODES:continue
        identifier=str(row["id"])
        reason=("db3v_overlap" if identifier in db_ids else
            "legacy_validation_overlap" if identifier in old_validation_ids else
            "other_target_secondary_label" if (set(row.get("ebird_code_secondary") or [])&set(CODES))-{row["ebird_code"]} else
            "no_detected_events" if not row.get("detected_events") else
            "missing_recordist" if not str(row.get("recordist") or "").strip() else "eligible")
        reasons[reason]+=1
        if reason=="eligible":
            name=Path(row["filepath"]).name
            if not re.fullmatch(r"XC\d+\.ogg",name) or name!=f"XC{identifier}.ogg":
                raise ValueError("Unexpected focal audio filename")
            kept.append(dict(**row,metadata_position=position,recording_id=identifier,
                species=CONTRACT["labels"][CODES.index(row["ebird_code"])],label=CODES.index(row["ebird_code"])))
    return kept,dict(reasons)


def plan():
    import pyarrow.parquet as pq
    inventory=read(RAW/"source_inventory.json")
    rows=pq.read_table(RAW/"SSW_metadata_train.parquet").to_pylist()
    old_path=ROOT/"src/dataset_processing/output/LogMel_dataset_A_8class/split_manifest.json"
    old=read(old_path)
    oldval={str(r["recording_id"]) for r in old["validation"]}
    db={re.match(r"(\d+)",p.stem).group(1) for p in
        (ROOT/"src/row_dataset/DB3V/extracted/data_wav_8s_2").rglob("*.wav") if re.match(r"(\d+)",p.stem)}
    kept,reasons=eligible(rows,db,oldval)
    value=dict(dataset_id="birdset_focal8_v1",source="BirdSet SSW train / focal XC",revision=inventory["revision"],
        labels=CONTRACT["labels"],metadata_sha256=digest(RAW/"SSW_metadata_train.parquet"),
        legacy_validation_manifest_sha256=digest(old_path),db_source_ids=sorted(db),
        legacy_validation_ids=sorted(oldval),selection_reasons=reasons,
        class_recordings=dict(Counter(r["species"] for r in kept)),recordings=kept,
        intended_split="recordist-disjoint approximately 80/20 train/validation",
        annotation="focal species label with automatic event proposals; not manually verified per second",
        near_duplicate_content_audit="exact encoded and decoded hashes; crop/re-encoding near-duplicate review remains open")
    path=RAW/"selection_plan.json"
    if path.exists() and read(path)!=value:raise ValueError("Selection plan changed; use a new version")
    write(path,value)
    print(json.dumps(dict(eligible=len(kept),reasons=reasons,classes=value["class_recordings"])))
    return value


def acquire():
    import requests
    selection=read(RAW/"selection_plan.json")
    wanted={Path(r["filepath"]).name:r for r in selection["recordings"]}
    audio=RAW/"audio";audio.mkdir(exist_ok=True)
    inventory=read(RAW/"source_inventory.json")
    shards=sorted([f for f in inventory["files"] if "/SSW_train_shard_" in f["path"]],key=lambda r:r["path"])
    probes={r["path"]:r for r in read(RAW/"shard_probe.json")}
    positions={r["metadata_position"] for r in wanted.values()}
    selected=[]
    for i,shard in enumerate(shards):
        lower=probes.get(shard["path"],{}).get("first_metadata_index")
        upper=probes.get(shards[i+1]["path"],{}).get("first_metadata_index") if i+1<len(shards) else None
        if lower is None or upper is None or any(lower<=p<upper for p in positions):selected.append(shard)
    previous=read(RAW/"acquisition.json") if (RAW/"acquisition.json").exists() else {}
    acquired=previous.get("audio",{})
    acquired={name:meta for name,meta in acquired.items() if (audio/name).is_file() and digest(audio/name)==meta["sha256"]}
    positions={r["metadata_position"] for n,r in wanted.items() if n not in acquired}
    selected=[]
    for i,shard in enumerate(shards):
        lower=probes.get(shard["path"],{}).get("first_metadata_index")
        upper=probes.get(shards[i+1]["path"],{}).get("first_metadata_index") if i+1<len(shards) else None
        if lower is None or upper is None or any(lower<=p<upper for p in positions):selected.append(shard)
    class Counting:
        def __init__(self,raw):self.raw,self.count=raw,0
        def read(self,n=-1):
            data=self.raw.read(n);self.count+=len(data);return data
    def scan(shard):
        found={}
        expected={n for n in wanted if n not in acquired}
        if not expected:return dict(shard=shard["path"],audio=found,status="already_complete")
        last_error=None
        for attempt in range(3):
            try:
                url=f"https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{selection['revision']}/{shard['path']}?download=true&focal8scan={attempt}"
                with requests.get(url,stream=True,timeout=(20,90)) as response:
                    if response.status_code!=200:raise RuntimeError(f"HTTP {response.status_code}; full stream required")
                    reader=Counting(response.raw)
                    with tarfile.open(fileobj=reader,mode="r|gz",bufsize=1024*1024) as archive:
                        for member in archive:
                            name=Path(member.name).name
                            if name not in expected or not member.isfile():continue
                            if member.size>256*1024*1024:raise ValueError("Unexpectedly large focal recording")
                            stream=archive.extractfile(member)
                            temporary=audio/(name+".part")
                            with temporary.open("wb") as destination:
                                while block:=stream.read(1024*1024):destination.write(block)
                            if temporary.stat().st_size!=member.size:raise IOError("Incomplete member")
                            temporary.replace(audio/name)
                            found[name]=dict(sha256=digest(audio/name),bytes=member.size,shard=shard["path"])
                            expected.remove(name)
                    return dict(shard=shard["path"],audio=found,status="complete",bytes_read=reader.count)
            except Exception as exc:
                last_error=type(exc).__name__+":"+str(exc).split("https://")[0][:150]
                time.sleep(2)
        return dict(shard=shard["path"],audio=found,status="failed",error=last_error)
    logs=[]
    def scan_batch(batch):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(scan,batch):
                logs.append({k:v for k,v in result.items() if k!="audio"})
                acquired.update(result["audio"])
                write(RAW/"acquisition.json",dict(revision=selection["revision"],audio=acquired,shards=logs,
                    selected=len(wanted),acquired=len(acquired),complete=set(wanted)<=set(acquired)))
                print(json.dumps(dict(shard=result["shard"],status=result["status"],acquired=len(acquired),wanted=len(wanted))),flush=True)
    scan_batch(selected)
    if set(wanted)-set(acquired):
        scan_batch([s for s in shards if s not in selected])
    missing=sorted(set(wanted)-set(acquired))
    write(RAW/"missing_audio.json",missing)
    if missing:raise RuntimeError(f"Missing {len(missing)} selected recordings; activation prohibited")


def event_windows(events,seconds,limit=8):
    candidates=set()
    for event in events:
        if len(event)!=2:continue
        start,end=map(float,event)
        if not math.isfinite(start+end) or end<=start:continue
        for i in range(max(0,math.floor(start)),min(seconds,math.ceil(end))):
            if min(i+1,end)-max(i,start)>=.2:candidates.add(i)
    ordered=sorted(candidates)
    if len(ordered)>limit:
        ordered=[ordered[i] for i in np.linspace(0,len(ordered)-1,limit,dtype=int)]
    return ordered


def split_records(records):
    from sklearn.model_selection import StratifiedGroupKFold
    groups=[" ".join(r["recordist"].casefold().split()) for r in records]
    labels=np.array([r["label"] for r in records])
    for train,val in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(records)),labels,groups):
        if min(np.bincount(labels[train],minlength=8))>=10 and min(np.bincount(labels[val],minlength=8))>=5:
            if {groups[i] for i in train}&{groups[i] for i in val}:raise ValueError("Recordist leakage")
            return {"train":[records[i] for i in train],"validation":[records[i] for i in val]}
    raise ValueError("Cannot build a source/recordist-isolated split with all classes covered")


def prepare():
    import librosa
    import tempfile
    selection=read(RAW/"selection_plan.json");acquisition=read(RAW/"acquisition.json")
    if not acquisition["complete"]:raise ValueError("Audio acquisition incomplete")
    if digest(RAW/"SSW_metadata_train.parquet")!=selection["metadata_sha256"]:raise ValueError("Metadata identity changed")
    if OUTPUT.exists():raise ValueError("Prepared data exists; use a new dataset version")
    candidates=[];excluded=[];seen={};seen_labels={};conflicting=set()
    for record in selection["recordings"]:
        filename=Path(record["filepath"]).name
        path=RAW/"audio"/filename
        if digest(path)!=acquisition["audio"][filename]["sha256"]:raise ValueError("Audio identity changed")
        wave,_=librosa.load(path,sr=16000,mono=True)
        indices=event_windows(record["detected_events"],len(wave)//16000)
        pcm=np.clip(np.rint(wave*32768),-32768,32767).astype("<i2")
        fingerprint=hashlib.sha256(pcm.tobytes()).hexdigest()
        if not indices:
            excluded.append(dict(id=record["recording_id"],reason="no_full_event_windows"));continue
        if fingerprint in seen:
            if seen_labels[fingerprint]!=record["label"]:conflicting.add(fingerprint)
            excluded.append(dict(id=record["recording_id"],reason="exact_pcm_duplicate",duplicate_of=seen[fingerprint]));continue
        seen[fingerprint]=record["recording_id"]
        seen_labels[fingerprint]=record["label"]
        candidates.append(dict(**record,path=str(path.relative_to(ROOT)).replace(chr(92),"/"),
            selected_slice_indices=indices,retained_slices=len(indices),pcm16_sha256=fingerprint,
            source_sha256=acquisition["audio"][filename]["sha256"],
            session_key="recordist:"+" ".join(record["recordist"].casefold().split()),
            annotation="focal_label_automatic_event_proposal"))
    for record in candidates:
        if record["pcm16_sha256"] in conflicting:
            excluded.append(dict(id=record["recording_id"],reason="conflicting_exact_pcm_labels"))
    candidates=[r for r in candidates if r["pcm16_sha256"] not in conflicting]
    splits=split_records(candidates)
    for field in ("recording_id","session_key","pcm16_sha256"):
        if {r[field] for r in splits["train"]}&{r[field] for r in splits["validation"]}:
            raise ValueError("Train/validation overlap: "+field)
    ids={r["recording_id"] for r in candidates}
    if ids&set(selection["db_source_ids"]) or ids&set(selection["legacy_validation_ids"]):
        raise ValueError("Protected evaluation source overlap")
    specs={f:resolve({},f) for f in ("LogMel","PCEN","MFCC")}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        staging=Path(temporary);coverage={}
        for feature in specs:(staging/feature).mkdir()
        for split,records in splits.items():
            labels=[];indices=[];parts={f:[] for f in specs}
            for i,record in enumerate(records):
                wave,_=librosa.load(ROOT/record["path"],sr=16000,mono=True)
                segments=np.stack([wave[s*16000:(s+1)*16000] for s in record["selected_slice_indices"]])
                for f,spec in specs.items():parts[f].append(extract(segments,spec))
                labels.extend([record["label"]]*len(segments));indices.extend([i]*len(segments))
            y=np.array(labels,dtype=np.int64);idx=np.array(indices,dtype=np.int64)
            source_counts=np.bincount([r["label"] for r in records],minlength=8)
            window_counts=np.bincount(idx)
            weights=len(y)/(8*source_counts[y]*window_counts[idx])
            coverage[split]=dict(recordings=len(records),windows=len(y),classes=dict(Counter(r["species"] for r in records)),
                recordists=len({r["recordist"].casefold().strip() for r in records}))
            for f in specs:
                np.save(staging/f/f"{split}_data.npy",np.concatenate(parts[f]).astype(np.float32))
                np.save(staging/f/f"{split}_label.npy",y)
                np.save(staging/f/f"{split}_recording_index.npy",idx)
                if split=="train":np.save(staging/f/"train_sample_weight.npy",weights.astype(np.float32))
        manifest=dict(dataset_id=selection["dataset_id"],classes=CONTRACT["labels"],sample_rate=16000,
            source_revision=selection["revision"],source="BirdSet SSW train focal audio",split_seed=42,
            split_unit="recordist",selection_plan_sha256=digest(RAW/"selection_plan.json"),
            coverage=coverage,excluded_after_decode=excluded,annotation=selection["annotation"],
            labels_are_strong_per_second=False,source_recording_overlap=0,recordist_overlap=0,
            exact_pcm_overlap=0,db_source_id_overlap=0,legacy_validation_id_overlap=0,
            weighting="equal total weight per class, equal source weight within class",**splits)
        for f,spec in specs.items():
            write(staging/f/"split_manifest.json",dict(**manifest,feature_type=f.lower(),feature_shape=spec["shape"]))
            write(staging/f/"label_map.json",dict(zip(CONTRACT["labels"],range(8))))
        write(staging/"manifest.json",dict(**manifest,feature_specs=specs,base_frontend_sha256=CONTRACT_SHA256,
            files={str(p.relative_to(staging)):digest(p) for p in staging.rglob("*.npy")}))
        staging.replace(OUTPUT)
    print(json.dumps(dict(coverage=coverage,excluded=len(excluded),path=str(OUTPUT))))


def activate():
    manifest=read(OUTPUT/"manifest.json")
    validation=read(ROOT/"outputs/birdset_focal_validation.json")
    if validation.get("status")!="passed" or validation.get("manifest_sha256")!=digest(OUTPUT/"manifest.json"):
        raise ValueError("Prepared arrays must pass validation before activation")
    for name,sha in manifest["files"].items():
        if digest(OUTPUT/name)!=sha:raise ValueError("Prepared dataset changed")
    for split in ("train","validation"):
        if len(manifest["coverage"][split]["classes"])!=8:raise ValueError("Missing target species")
    profile=dict(dataset_id=manifest["dataset_id"],labels=CONTRACT["labels"],
        manifest=str((OUTPUT/"manifest.json").relative_to(ROOT)),manifest_sha256=digest(OUTPUT/"manifest.json"),
        feature_dirs={f:str((OUTPUT/f).relative_to(ROOT)) for f in ("LogMel","PCEN","MFCC")},
        experiment_output="exports/fusion_stages_birdset8_v1",source_revision=manifest["source_revision"],
        annotation=manifest["annotation"],external_role="existing DB3V and SSW remain development evaluations")
    destination=ROOT/"configs/datasets";destination.mkdir(parents=True,exist_ok=True)
    write(destination/"birdset_focal8_v1.json",profile)
    write(destination/"active_training.json",profile)
    print(json.dumps(profile))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("plan","acquire","prepare","activate"))
    args=parser.parse_args();RAW.mkdir(parents=True,exist_ok=True)
    lock=RAW/".migration.lock";handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(handle)
    try:globals()[args.stage]()
    finally:lock.unlink()


if __name__=="__main__":main()
