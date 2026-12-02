"""Rebuild current versioned caches from restored metadata and upstream audio.

Never overwrites existing arrays. Historical hashes are verified, never rewritten.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src/experiments'), str(ROOT/'src/dataset_processing')]
import numpy as np
from feature_frontends import extract, extract_recording, resolve
from research_pipeline import digest, read

BASE = ROOT/'src/dataset_processing/output/PCEN_full_chain_v2'
KINDS = ('LogMel', 'PCEN', 'PCENStateful', 'MFCC')

def save(path, values):
    if path.exists():
        if not np.array_equal(np.load(path, mmap_mode='r'), values):
            raise ValueError(f'Existing array differs: {path}')
        return
    temporary = path.with_suffix('.npy.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, values)
    temporary.replace(path)

def source_labels(records):
    y=np.concatenate([np.full(len(r['selected_slice_indices']),r['label'],dtype=np.int64) for r in records])
    idx=np.concatenate([np.full(len(r['selected_slice_indices']),i,dtype=np.int64) for i,r in enumerate(records)])
    counts=np.bincount([r['label'] for r in records],minlength=8)
    weights=(len(y)/(8*counts[y]*np.bincount(idx)[idx])).astype(np.float32)
    return y,idx,weights

def source():
    import librosa
    manifest=read(BASE/'source/LogMel/split_manifest.json')
    for split in ('train','validation'):
        records=manifest[split];y,idx,weights=source_labels(records)
        for kind in KINDS:
            folder=BASE/'source'/kind
            save(folder/f'{split}_label.npy',y);save(folder/f'{split}_recording_index.npy',idx)
            if split=='train':save(folder/'train_sample_weight.npy',weights)
            target=folder/f'{split}_data.npy'
            if target.exists():continue
            temporary=target.with_suffix('.npy.tmp')
            spec=resolve({},kind);a=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=(len(y),*spec['shape']))
            offset=0
            for number,r in enumerate(records):
                raw=ROOT/r['path']
                if digest(raw)!=r['source_sha256']:raise ValueError('Source audio hash mismatch')
                wave,_=librosa.load(raw,sr=16000,mono=True)
                values=extract_recording(wave,spec,r['selected_slice_indices'],recording_id=r['recording_id'])
                a[offset:offset+len(values)]=values;offset+=len(values)
                if (number+1)%100==0:print(split,kind,number+1,flush=True)
            a.flush();a._mmap.close();temporary.replace(target)

def db3v():
    import librosa
    for kind in KINDS:
        folder=BASE/'db3v'/kind
        test=read(folder/'manifest.json');support=read(folder/'support_manifest.json')
        partitions={f'region_{r}':[x for x in test if x['region']==r] for r in (1,2,3)}
        partitions['support']=support
        for split,records in partitions.items():
            labels=np.concatenate([np.full(int(r['slices']),r['label'],dtype=np.int64) for r in records])
            save(folder/f'{split}_label.npy',labels)
            if split=='support':save(folder/'support_region.npy',np.concatenate([np.full(int(r['slices']),r['region'],dtype=np.int8) for r in records]))
            target=folder/f'{split}_data.npy'
            if target.exists():continue
            temporary=target.with_suffix('.npy.tmp');spec=resolve({},kind)
            a=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=(len(labels),*spec['shape']));offset=0
            for r in records:
                raw=ROOT/r['path'].replace(chr(92),'/')
                if not raw.exists():raw=ROOT/'src'/r['path'].replace(chr(92),'/')
                wave,_=librosa.load(raw,sr=16000,mono=True)
                values=extract_recording(wave,spec,list(range(int(r['slices']))),recording_id=str(raw))
                a[offset:offset+len(values)]=values;offset+=len(values)
            a.flush();a._mmap.close();temporary.replace(target);print(kind,split,'ready',flush=True)

def ssw():
    import librosa
    from prepare_public_soundscapes_v3 import context_chunks
    from sync_pcen_stateful_external import recording_name
    for split in ('support','test'):
        manifest=read(BASE/'ssw/LogMel'/split/'manifest.json');clips=manifest['clips'];jobs=defaultdict(list)
        labels=np.zeros((len(clips),8),dtype=np.uint8)
        for i,c in enumerate(clips):
            labels[i,c['labels']]=1;name,start=recording_name(c['filepath'])
            for second in range(5):jobs[name].append((start+second,i*5+second))
        arrays={};targets={}
        for kind in KINDS:
            folder=BASE/'ssw'/kind/split
            save(folder/f'{split}_clip_multilabel.npy',labels);save(folder/f'{split}_clip_index.npy',np.repeat(np.arange(len(clips),dtype=np.int64),5))
            target=folder/f'{split}_data.npy'
            if target.exists():continue
            temporary=target.with_suffix('.npy.tmp');spec=resolve({},kind)
            arrays[kind]=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=(len(clips)*5,*spec['shape']))
            targets[kind]=(temporary,target)
        if not arrays:continue
        try:
            for number,(name,selections) in enumerate(sorted(jobs.items())):
                raw=ROOT/'src/row_dataset/BirdSet_SSW_stateful_v1/audio'/f'{name}.ogg'
                wave,_=librosa.load(raw,sr=16000,mono=True);lookup=dict(selections)
                if max(lookup)>=len(wave)//16000:wave=np.pad(wave,(0,(max(lookup)+1)*16000-len(wave)))
                for start,features in context_chunks(wave):
                    if 'PCEN' in arrays:
                        stop=start+len(features['LogMel']);features['PCEN']=extract(wave[start*16000:stop*16000].reshape(-1,16000),resolve({},'PCEN'))
                    for second in range(start,start+len(features['LogMel'])):
                        if second in lookup:
                            for kind,a in arrays.items():a[lookup[second]]=features[kind][second-start]
                print(split,number+1,'/',len(jobs),flush=True)
        finally:
            for a in arrays.values():a.flush();a._mmap.close()
        for temporary,target in targets.values():temporary.replace(target)

def verify():
    expected=read(BASE/'manifest.json')['files'];errors=[];missing=[]
    for name,sha in expected.items():
        path=BASE/name.replace(chr(92),'/')
        if not path.exists():missing.append(name)
        elif digest(path)!=sha:errors.append(name)
    result=dict(status='passed' if not errors and not missing else 'incomplete_or_changed',checked=len(expected),missing=missing,hash_mismatches=errors)
    print(json.dumps(result,indent=2))
    if errors or missing:raise SystemExit(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('source','db3v','ssw','verify'))
    args=parser.parse_args();globals()[args.stage]()
