"""A no-audio majority baseline selected only from source training recordings."""
import csv
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile,dataset_dirs
OUT=ROOT/'exports/pcen_results_update_v2'

def metrics(y,prediction,supported_only=False):
    support=np.bincount(y,minlength=8)
    predicted=np.zeros(8,dtype=np.int64);predicted[prediction]=len(y)
    tp=np.zeros(8,dtype=np.int64);tp[prediction]=support[prediction]
    f1=np.divide(2*tp,support+predicted,out=np.zeros(8,dtype=float),where=(support+predicted)>0)
    return dict(samples=len(y),macro_f1=float(f1[support>0].mean() if supported_only else f1.mean()),
        accuracy=float(support[prediction]/len(y)),support=support.tolist())

def main():
    profile=load_profile();dirs=dataset_dirs('LogMel',profile);source=dirs['xeno']
    train_y=np.load(source/'train_label.npy');train_index=np.load(source/'train_recording_index.npy')
    _,first=np.unique(train_index,return_index=True);counts=np.bincount(train_y[first],minlength=8)
    prediction=int(np.argmax(counts))
    y=np.load(source/'validation_label.npy');idx=np.load(source/'validation_recording_index.npy')
    _,first=np.unique(idx,return_index=True);internal=metrics(y[first],prediction)
    db_manifest=read(dirs['db3v']/'manifest.json');groups={}
    for r in db_manifest:
        key=(int(r['region']),str(r['source_recording_id']))
        if key in groups:assert groups[key]==r['label']
        groups[key]=int(r['label'])
    db=metrics(np.array(list(groups.values()),dtype=np.int64),prediction)
    assert db['samples']==970 and internal['samples']==424
    labels=np.load(dirs['ssw']/'test_clip_multilabel.npy')
    manifest=read(dirs['ssw']/'manifest.json')
    singleton=np.asarray([r['is_globally_singleton'] for r in manifest['clips']],dtype=bool)
    assert labels.shape==(18265,8) and singleton.sum()==9626 and np.all(labels[singleton].sum(axis=1)==1)
    ssw=metrics(labels[singleton].argmax(axis=1),prediction,supported_only=True)
    prevalence=labels.sum(axis=0)
    result=dict(status='passed',method='source_recording_majority_constant',selected_class=profile['labels'][prediction],selected_class_index=prediction,
        selection='argmax source training recording count only; no external labels used for selection',
        training_recording_counts=counts.tolist(),source=internal,db3v=db,
        ssw_top1=float(labels[:,prediction].mean()),ssw_globally_singleton=ssw,
        ssw_uniform_random_expected_top1=float(labels.sum(axis=1).mean()/8),
        ssw_mean_positive_target_classes_per_clip=float(labels.sum(axis=1).mean()),
        external_positive_label_counts=prevalence.tolist(),
        data_sha256={str(p.relative_to(ROOT)):digest(p) for p in (source/'train_label.npy',source/'train_recording_index.npy',
            dirs['db3v']/'manifest.json',dirs['ssw']/'test_clip_multilabel.npy',dirs['ssw']/'manifest.json')},
        caveat='label-only constant diagnostic; no acoustic model, no target-test prior fitting; majority Top-1 is not a complete recognition metric')
    write(OUT/'prior_baseline.json',result)
    rows=[dict(label=label,source_training_recordings=int(counts[i]),source_validation_recordings=int(internal['support'][i]),
        db3v_source_recordings=int(db['support'][i]),ssw_positive_clips=int(prevalence[i]),
        ssw_singleton_clips=int(ssw['support'][i])) for i,label in enumerate(profile['labels'])]
    with (OUT/'class_distribution.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(dict(selected_class=result['selected_class'],ssw_top1=result['ssw_top1'],ssw_singleton_f1=ssw['macro_f1']))

if __name__=='__main__':main()
