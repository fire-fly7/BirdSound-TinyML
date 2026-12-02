"""Validate the materialized public extension without running any acoustic classifier."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/experiments'))
from research_pipeline import read,write,digest
OUT=ROOT/'exports/pcen_multiseed_public_v3'
CACHE=ROOT/'src/dataset_processing/output/BirdSet_public_v3'

def main():
    audit=read(OUT/'public_metadata_audit.json');results={};all_pcm=set()
    for dataset in ('POW','HSN','SNE','SSW_support'):
        folder=CACHE/dataset;summary=read(folder/'validation_summary.json')
        manifest_path=OUT/'public_manifests'/('SSW_support_calibration.json' if dataset=='SSW_support' else dataset+'.json')
        manifest=read(manifest_path);clips=manifest['clips']
        assert summary['status']=='passed' and summary['manifest_sha256']==digest(manifest_path)
        for filename,sha in summary['files'].items():assert digest(folder/filename)==sha
        labels=np.load(folder/'target_multilabel.npy');index=np.load(folder/'clip_index.npy')
        weights=np.load(folder/'window_weight.npy');groups=np.load(folder/'group_index.npy')
        assert labels.shape==(len(clips),8) and len(index)==len(weights)==summary['windows']
        assert np.isfinite(weights).all() and np.all((weights>0)&(weights<=1))
        lengths=np.bincount(index,weights=weights,minlength=len(clips))
        np.testing.assert_allclose(lengths,[c['valid_duration_seconds'] for c in clips],rtol=0,atol=1e-6)
        expected=np.zeros_like(labels)
        for i,c in enumerate(clips):expected[i,c['target_labels']]=True
        np.testing.assert_array_equal(labels,expected)
        assert len(np.unique(groups))==len(summary['statistical_groups'])
        for kind,bins in (('LogMel',40),('PCENStateful',40),('MFCC',13)):
            data=np.load(folder/(kind+'.npy'),mmap_mode='r')
            assert data.dtype==np.float32 and data.shape==(len(index),32,bins)
            for start in range(0,len(data),2048):assert np.isfinite(data[start:start+2048]).all()
        for record in summary['original_audio']:
            assert record['pcm16_sha256'] not in all_pcm
            all_pcm.add(record['pcm16_sha256'])
        results[dataset]=dict(status='ready',clips=len(clips),windows=len(index),physical_original_files=len(summary['original_audio']),
            statistical_groups=len(summary['statistical_groups']),positive_clips=int(labels.any(axis=1).sum()),
            negative_clips=int((~labels.any(axis=1)).sum()),supported_targets=np.flatnonzero(labels.any(axis=0)).tolist(),
            summary_sha256=digest(folder/'validation_summary.json'),predictions_opened=False)
    total=sum(results[d]['clips'] for d in ('POW','HSN','SNE'))
    assert total==40316
    assert not (OUT/'confirmation_opened.json').exists() and not list((OUT/'evaluation').rglob('metrics.json'))
    data=dict(status='passed',new_public_test_clips_ready=total,new_domain_original_audio_files=209,
        datasets=results,ssw_expanded_manifest_clips=audit['datasets']['SSW']['evaluation_clips'],
        ssw_expanded_full_feature_cache_ready=(CACHE/'SSW/validation_summary.json').exists(),
        ssw_expanded_note='full 195120-clip annotation manifest ready; additional original acquisition and full feature preparation are separate stages',
        new_domain_model_scores_opened=False,multiseed_training_started=False,
        independence_caveat='exact complete-file hashes checked, not a guarantee against partial or near-duplicate audio')
    write(OUT/'public_preparation_status.json',data);print(data)

if __name__=='__main__':main()
