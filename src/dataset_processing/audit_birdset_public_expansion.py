"""Acquire hash-checked official metadata and freeze candidate eight-target evaluation manifests."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import requests
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/experiments'))
from research_pipeline import read,write,digest
RAW=ROOT/'src/row_dataset/BirdSet_public_expansion_v3'
OUT=ROOT/'exports/pcen_multiseed_public_v3'
CONFIG=ROOT/'configs/experiments/pcen_multiseed_public_v3.json'
CODES=('rewbla','norcar','brncre','amecro','yelwar','amered','amegfi','amerob')

def original_clip(filepath):
    stem=Path(filepath).stem
    match=re.fullmatch(r'(.+)_(\d+)_(\d+)',stem)
    if not match:raise ValueError(f'Cannot establish original-recording grouping: {filepath}')
    start,end=int(match[2]),int(match[3])
    if end<start or end-start>5:raise ValueError(f'Unexpected segment boundary: {filepath}')
    return match[1],start,end

def resampling_group(dataset,recording,row):
    # POW's numbered segments are fragments of the same upstream recording.
    if dataset=='POW':
        parent=re.sub(r'_Segment_\d+$','',recording)
        return f'{dataset}:recording:{parent}'
    date=re.search(r'_(20\d{6})_',recording)
    if date and row.get('lat') is not None and row.get('long') is not None:
        return f"{dataset}:site_day:{row['lat']}:{row['long']}:{date[1]}"
    return f'{dataset}:recording:{recording}'

def metadata():
    config=read(CONFIG);revision=config['public_data']['revision']
    RAW.mkdir(parents=True,exist_ok=True);inventory={}
    for dataset in ('POW','HSN','SNE','SSW'):
        response=requests.get(f'https://huggingface.co/api/datasets/DBD-research-group/BirdSet/tree/{revision}/{dataset}',params={'limit':100},timeout=(20,60))
        response.raise_for_status();files=response.json()
        if not isinstance(files,list):raise ValueError('Unexpected official repository listing')
        wanted={f'{dataset}/{dataset}_metadata_test_5s.parquet',f'{dataset}/{dataset}_metadata_test.parquet'}
        found=set()
        for item in files:
            if item.get('path') not in wanted:continue
            expected=item.get('lfs',{}).get('oid')
            if not expected:raise ValueError('Missing official SHA-256 for metadata')
            target=RAW/Path(item['path']).name
            if not target.exists():
                url=f'https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{revision}/{item["path"]}?download=true'
                result=requests.get(url,timeout=(20,90));result.raise_for_status()
                temporary=target.with_suffix('.part');temporary.write_bytes(result.content)
                if digest(temporary)!=expected:raise ValueError('Official metadata checksum mismatch')
                temporary.replace(target)
            if digest(target)!=expected:raise ValueError('Local official metadata changed')
            found.add(item['path'])
        if found!=wanted:raise ValueError(f'Missing metadata for {dataset}: {wanted-found}')
        inventory[dataset]=files
        print(dataset,'metadata acquired',flush=True)
    write(RAW/'source_inventory.json',dict(repository='DBD-research-group/BirdSet',revision=revision,files=inventory))

def audit():
    inventory=read(RAW/'source_inventory.json');OUT.mkdir(parents=True,exist_ok=True)
    # Old support is development-only; do not leak it into the expanded SSW test.
    old=read(ROOT/'src/dataset_processing/output/PCEN_full_chain_v2/ssw/LogMel/support/manifest.json')
    support={original_clip(c['filepath'])[0] for c in old['clips']}
    oldtest=read(ROOT/'src/dataset_processing/output/PCEN_full_chain_v2/ssw/LogMel/test/manifest.json')
    prior_recordings={original_clip(c['filepath'])[0] for c in oldtest['clips']}
    summaries={};manifests=[]
    for dataset in ('POW','HSN','SNE','SSW'):
        path=RAW/f'{dataset}_metadata_test_5s.parquet';table=pq.read_table(path)
        rows=table.to_pylist();selected=[];calibration=[];counts=Counter();positive=Counter();groups=defaultdict(set)
        for index,row in enumerate(rows):
            labels=row.get('ebird_code_multilabel')
            if labels is None:raise ValueError(f'Unknown annotation status at {dataset} row {index}')
            if any(not isinstance(c,str) for c in labels):raise ValueError('Raw label codes require a verified taxonomy mapping')
            labels=sorted(set(labels));recording,start,end=original_clip(row['filepath'])
            # Official test_5s times are relative to the crop; filename encodes absolute offset.
            relative_start=float(row['start_time']) if row.get('start_time') is not None else 0.
            duration=float(row['end_time'])-relative_start if row.get('end_time') is not None else float(end-start)
            actual_start=float(start);actual_end=actual_start+duration
            if not 0<duration<=5.000001 or abs(relative_start)>1e-6 or abs(duration-(end-start))>=1:
                raise ValueError(f'Metadata and clip boundary disagree: {row["filepath"]}')
            targets=[i for i,c in enumerate(CODES) if c in labels]
            stratum='target_positive' if targets else 'non_target_birds' if labels else 'no_bird_annotation'
            singleton=len(labels)==1 and len(targets)==1
            item=dict(sample_id=f'{dataset}:{recording}:{start}',dataset=dataset,original_recording_id=recording,
                group_id=resampling_group(dataset,recording,row),filepath=row['filepath'],start_second=actual_start,end_second=actual_end,
                valid_duration_seconds=duration,tail_policy='pad final partial 1-second window only; duration-weighted clip probability',
                target_labels=targets,annotation_labels=labels,stratum=stratum,is_globally_singleton=singleton,
                source=row.get('source'),latitude=row.get('lat'),longitude=row.get('long'),local_time=str(row['local_time']) if row.get('local_time') is not None else None,
                metadata_row=index,annotation_status='official_public_annotation_not_project_manual_review')
            if dataset=='SSW' and recording in support:
                calibration.append(item);continue
            selected.append(item);counts[stratum]+=1;groups[recording].update(targets)
            if duration<5:counts['short_tail_clips']+=1
            if singleton:counts['globally_singleton_target']+=1
            for label in targets:positive[CODES[label]]+=1
        assert len({r['sample_id'] for r in selected})==len(selected)
        if dataset=='SSW':assert not ({r['original_recording_id'] for r in selected}&support)
        manifest=dict(dataset=dataset,metadata_sha256=digest(path),revision=inventory['revision'],
            role='expanded_development' if dataset=='SSW' else 'candidate_confirmation_not_yet_audio_verified',
            label_codes=list(CODES),clips=selected,annotation_policy='use official labels; zero-target annotations retained; not Other training')
        destination=OUT/'public_manifests'/f'{dataset}.json'
        if (OUT/'public_metadata_audit.json').exists() and destination.exists() and read(destination)!=manifest:
            raise ValueError('Frozen public manifest changed; use a new version')
        write(destination,manifest);manifests.append(dict(path=str(destination.relative_to(ROOT)),sha256=digest(destination)))
        summaries[dataset]=dict(total_official_clips=len(rows),evaluation_clips=len(selected),original_recordings=len(groups),
            statistical_resampling_groups=len({r['group_id'] for r in selected}),
            strata=dict(counts),positive_clips_by_target={c:positive[c] for c in CODES},
            supported_targets=[c for c in CODES if positive[c]],absent_targets=[c for c in CODES if not positive[c]],
            calibration_clips=len(calibration),audio_acquired=False,pcm_dedup_verified=False)
        if dataset=='SSW':
            write(OUT/'public_manifests/SSW_support_calibration.json',dict(dataset=dataset,role='threshold_calibration_only',clips=calibration,
                original_recordings=sorted(support),no_gradient_updates=True))
            summaries[dataset]['new_original_recordings_vs_previous_development']=len(set(groups)-prior_recordings)
        print(dataset,summaries[dataset],flush=True)
    shared=sorted(set.intersection(*(set(v['supported_targets']) for v in summaries.values())))
    write(OUT/'public_metadata_audit.json',dict(status='metadata_audited_audio_pending',datasets=summaries,
        common_supported_targets=shared,manifests=manifests,primary_domain_not_evaluated=True,
        warning='Metadata expansion is not audio acquisition, feature preparation or completed testing; candidate domains require audio and recording-overlap validation'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('metadata','audit'))
    args=parser.parse_args();metadata() if args.stage=='metadata' else audit()
