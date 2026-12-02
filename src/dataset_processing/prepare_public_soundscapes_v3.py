"""Acquire official soundscapes and prepare context-preserving, label-complete evaluation caches."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src/experiments'))
from research_pipeline import read,write,digest
from feature_frontends import resolve,extract
from pcen_stateful import mel_spectrogram
from shared.deployment_contract import CONTRACT
RAW=ROOT/'src/row_dataset/BirdSet_public_expansion_v3'
STUDY=ROOT/'exports/pcen_multiseed_public_v3'
DEST=ROOT/'src/dataset_processing/output/BirdSet_public_v3'
KINDS=('LogMel','PCENStateful','MFCC')

def acquire(datasets):
    import requests
    import pyarrow.parquet as pq
    source=read(RAW/'source_inventory.json');revision=source['revision']
    for dataset in datasets:
        if dataset=='SSW_support':continue
        audio=RAW/'audio'/dataset;audio.mkdir(parents=True,exist_ok=True)
        archives=RAW/'archives';archives.mkdir(exist_ok=True)
        wanted={Path(r['filepath']).name for r in pq.read_table(RAW/f'{dataset}_metadata_test.parquet',columns=['filepath']).to_pylist()}
        acquisition_path=audio/'acquisition.json';previous=read(acquisition_path) if acquisition_path.exists() else {}
        found={n:v for n,v in previous.get('audio',{}).items()
            if (ROOT/v['relative_path'] if v.get('relative_path') else audio/n).exists()
            and digest(ROOT/v['relative_path'] if v.get('relative_path') else audio/n)==v['sha256']}
        if dataset=='SSW':
            old_root=ROOT/'src/row_dataset/BirdSet_SSW_stateful_v1/audio'
            old=read(old_root.parent/'acquisition.json')
            for name,item in old['audio'].items():
                if name in wanted and name not in found:
                    original_path=old_root/name
                    if digest(original_path)!=item['sha256']:raise ValueError('Existing SSW original audio changed')
                    found[name]=dict(item,relative_path=str(original_path.relative_to(ROOT)))
        if set(found)==wanted:
            write(acquisition_path,dict(revision=revision,audio=found,complete=True))
            print(dataset,'all originals already available',flush=True);continue
        shards=[f for f in source['files'][dataset] if f'/{dataset}_test_shard_' in f.get('path','')]
        for shard in shards:
            archive_path=archives/Path(shard['path']).name;expected=shard['lfs']['oid']
            if not archive_path.exists():
                temporary=archive_path.with_suffix('.part')
                url=f'https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{revision}/{shard["path"]}?download=true'
                with requests.get(url,stream=True,timeout=(20,120)) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as stream:
                        for chunk in response.iter_content(1024*1024):stream.write(chunk)
                if digest(temporary)!=expected:raise ValueError(f'Official archive hash mismatch: {shard["path"]}')
                temporary.replace(archive_path)
            if digest(archive_path)!=expected:raise ValueError('Cached archive changed')
            with tarfile.open(archive_path,'r:gz') as archive:
                for member in archive:
                    name=Path(member.name).name
                    if not member.isfile() or name not in wanted or name in found:continue
                    # Basename-only extraction; never trust archive-relative paths.
                    target=audio/name
                    if target.exists():raise ValueError('Unrecorded audio file; inspect before reuse')
                    with archive.extractfile(member) as src,target.open('wb') as dst:
                        while chunk:=src.read(1024*1024):dst.write(chunk)
                    found[name]=dict(sha256=digest(target),bytes=target.stat().st_size,shard=shard['path'])
            write(acquisition_path,dict(revision=revision,audio=found,complete=set(found)==wanted))
            print(dataset,Path(shard['path']).name,'audio',len(found),'/',len(wanted),flush=True)
        if set(found)!=wanted:raise ValueError(f'Missing official audio for {dataset}: {wanted-set(found)}')

def context_chunks(wave,chunk_size=64):
    """All physical-file history is consumed; only the final partial second is padded."""
    import librosa
    count=math.ceil(len(wave)/16000);p=CONTRACT['pcen'];zi=None
    wave=np.pad(wave,(0,count*16000-len(wave)))
    for start in range(0,count,chunk_size):
        stop=min(count,start+chunk_size);segments=wave[start*16000:stop*16000].reshape(-1,16000)
        mels=mel_spectrogram(segments,resolve({},'PCENStateful'))
        flat=mels.transpose(1,0,2).reshape(40,-1)
        carried,zi=librosa.pcen(flat*p['input_scale'],sr=16000,hop_length=512,gain=p['gain'],bias=p['bias'],
            power=p['power'],time_constant=p['time_constant'],eps=p['eps'],max_size=p['max_size'],zi=zi,return_zf=True)
        features=dict(PCENStateful=carried.reshape(40,len(segments),32).transpose(1,2,0).astype(np.float32),
            LogMel=extract(segments,resolve({},'LogMel')),MFCC=extract(segments,resolve({},'MFCC')))
        yield start,features

def prepare(dataset):
    import librosa
    manifest_path=STUDY/'public_manifests'/('SSW_support_calibration.json' if dataset=='SSW_support' else f'{dataset}.json')
    manifest=read(manifest_path);clips=manifest['clips'];target=DEST/dataset
    if target.exists():
        checked=read(target/'validation_summary.json')
        if checked['manifest_sha256']!=digest(manifest_path):raise ValueError('Prepared public manifest changed')
        print(dataset,'already prepared',flush=True);return
    DEST.mkdir(parents=True,exist_ok=True)
    # Frozen source fingerprints are compared without reading or changing training data.
    source=read(ROOT/'src/dataset_processing/output/BirdSet_focal8_v1/manifest.json')
    training_pcm={r['pcm16_sha256'] for s in ('train','validation') for r in source[s]}
    training_files={r['source_sha256'] for s in ('train','validation') for r in source[s]}
    old_ssw=read(ROOT/'src/row_dataset/BirdSet_SSW_stateful_v1/acquisition.json')
    if dataset not in ('SSW_support','SSW'):training_files.update(r['sha256'] for r in old_ssw['audio'].values())
    other_public_pcm={}
    if DEST.exists():
        for summary in DEST.glob('*/validation_summary.json'):
            for r in read(summary)['original_audio']:other_public_pcm[r['pcm16_sha256']]=str(summary.parent)
    audio_root=ROOT/'src/row_dataset/BirdSet_SSW_stateful_v1/audio' if dataset=='SSW_support' else RAW/'audio'/dataset
    acquisition=read(ROOT/'src/row_dataset/BirdSet_SSW_stateful_v1/acquisition.json') if dataset=='SSW_support' else read(audio_root/'acquisition.json')
    jobs=defaultdict(list);indices=[];weights=[];cursor=0
    for i,clip in enumerate(clips):
        begin=clip['start_second'];duration=clip['valid_duration_seconds']
        if abs(begin-round(begin))>1e-6:raise ValueError('Non-integer original second alignment needs a new feature protocol')
        windows=math.ceil(duration-1e-6)
        for offset in range(windows):
            jobs[clip['original_recording_id']].append((int(round(begin))+offset,cursor))
            indices.append(i);weights.append(min(1.,duration-offset));cursor+=1
    groups=sorted({r['group_id'] for r in clips});group_map={g:i for i,g in enumerate(groups)}
    audio_proof=[];pcm_seen={}
    with tempfile.TemporaryDirectory(dir=DEST) as temporary, ExitStack() as mappings:
        staging=Path(temporary);arrays={}
        for kind in KINDS:
            arrays[kind]=np.lib.format.open_memmap(staging/f'{kind}.npy',mode='w+',dtype=np.float32,
                shape=(cursor,32,13 if kind=='MFCC' else 40))
            mappings.callback(arrays[kind]._mmap.close)
        for number,(recording,selections) in enumerate(sorted(jobs.items())):
            entry=acquisition['audio'][recording+'.ogg']
            path=ROOT/entry['relative_path'] if entry.get('relative_path') else audio_root/(recording+'.ogg')
            sha=digest(path)
            if sha!=acquisition['audio'][path.name]['sha256'] or sha in training_files:raise ValueError('Audio changed or overlaps focal source')
            wave,_=librosa.load(path,sr=16000,mono=True)
            fingerprint=hashlib.sha256(np.clip(np.rint(wave*32768),-32768,32767).astype('<i2').tobytes()).hexdigest()
            if fingerprint in training_pcm or fingerprint in pcm_seen or fingerprint in other_public_pcm:
                raise ValueError('Whole-recording PCM duplicate detected')
            pcm_seen[fingerprint]=recording
            rows=defaultdict(list)
            for second,index in selections:rows[second].append(index)
            if max(rows)>=math.ceil(len(wave)/16000):raise ValueError('Annotated clip exceeds original audio')
            for start,features in context_chunks(wave):
                for second in range(start,start+len(features['LogMel'])):
                    for index in rows.get(second,[]):
                        for kind in KINDS:arrays[kind][index]=features[kind][second-start]
            audio_proof.append(dict(recording_id=recording,source_sha256=sha,pcm16_sha256=fingerprint,
                seconds=len(wave)/16000,selected_windows=len(selections)))
            print(dataset,'features',number+1,'/',len(jobs),flush=True)
        for values in arrays.values():values.flush()
        del values;arrays.clear();mappings.close()
        np.save(staging/'clip_index.npy',np.asarray(indices,dtype=np.int32))
        np.save(staging/'window_weight.npy',np.asarray(weights,dtype=np.float32))
        np.save(staging/'group_index.npy',np.asarray([group_map[c['group_id']] for c in clips],dtype=np.int32))
        labels=np.zeros((len(clips),8),dtype=bool)
        for i,clip in enumerate(clips):labels[i,clip['target_labels']]=True
        np.save(staging/'target_multilabel.npy',labels)
        np.save(staging/'globally_singleton.npy',np.asarray([c['is_globally_singleton'] for c in clips],dtype=bool))
        files={p.name:digest(p) for p in staging.glob('*.npy')}
        write(staging/'validation_summary.json',dict(status='passed',dataset=dataset,clips=len(clips),windows=cursor,
            statistical_groups=groups,manifest_sha256=digest(manifest_path),original_audio=audio_proof,files=files,
            frontend_specs={k:resolve({},k) for k in KINDS},no_predictions_computed=True,
            duplicate_audit='exact full-file encoded and resampled PCM16 fingerprints versus source; not a guarantee against partial or near-duplicates',
            pcen_boundary='physical original audio file; no concatenation of POW segments',
            implementation_sha256=digest(Path(__file__))))
        staging.replace(target)
    print(dataset,'feature cache ready',len(clips),'clips',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('acquire','prepare'))
    parser.add_argument('--datasets',nargs='+',choices=('POW','HSN','SNE','SSW','SSW_support'),default=['POW','HSN','SNE'])
    args=parser.parse_args()
    if args.stage=='acquire':acquire(args.datasets)
    else:
        for dataset in args.datasets:prepare(dataset)
