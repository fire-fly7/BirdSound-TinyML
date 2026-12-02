"""Validate the complete cohort before atomically activating stateful PCEN defaults."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/experiments'));sys.path.insert(0,str(ROOT))
from research_pipeline import read,write,digest
from training_dataset_registry import load_profile
from feature_frontends import resolve
from shared.deployment_contract import CONTRACT
DATA=ROOT/'src/dataset_processing/output/PCEN_full_chain_v2'

def main():
    manifest=read(DATA/'manifest.json')
    for name,expected in manifest['files'].items():
        if digest(DATA/name)!=expected:raise ValueError(f'Cache changed: {name}')
    for feature in ('LogMel','PCEN','PCENStateful','MFCC'):
        bins=13 if feature=='MFCC' else 40
        for role in ('source','db3v','ssw'):
            folder=DATA/role/feature
            for path in folder.rglob('*_data.npy'):
                a=np.load(path,mmap_mode='r')
                if a.dtype!=np.float32 or a.shape[1:]!=(32,bins):raise ValueError(str(path))
                for start in range(0,len(a),2048):
                    if not np.isfinite(a[start:start+2048]).all():raise ValueError(str(path))
            for path in folder.rglob('*.npy'):
                if path.name.endswith('_data.npy'):continue
                ref=DATA/role/'LogMel'/path.relative_to(folder)
                if ref.exists():np.testing.assert_array_equal(np.load(path),np.load(ref),err_msg=str(path))
    summary=dict(status='passed',files_verified=len(manifest['files']),manifest_sha256=digest(DATA/'manifest.json'),
        features=['LogMel','PCENReset','PCENStateful','MFCC'],labels=CONTRACT['labels'],
        provenance='Inherited paired waveform/identity audit plus MFCC waveform checks; no model performance claim')
    write(DATA/'validation_summary.json',summary)
    def profile(mode):
        alias={'LogMel':'LogMel','PCEN':'PCENStateful' if mode=='recording_stateful' else 'PCEN','MFCC':'MFCC'}
        rel=lambda p:str(p.relative_to(ROOT)).replace(chr(92),'/')
        return dict(dataset_id='birdset_focal8_'+('pcen_stateful' if mode=='recording_stateful' else 'pcen_reset')+'_v2',
            labels=CONTRACT['labels'],manifest=rel(DATA/'manifest.json'),manifest_sha256=digest(DATA/'manifest.json'),
            feature_dirs={f:rel(DATA/'source'/a) for f,a in alias.items()},
            external_dirs={f:dict(db3v=rel(DATA/'db3v'/a),ssw=rel(DATA/'ssw'/a/'test')) for f,a in alias.items()},
            experiment_output='exports/fusion_stages_pcen_'+('stateful' if mode=='recording_stateful' else 'reset')+'_v2',
            pcen_mode=mode,pcen_context='source/SSW original recording; DB3V each physical 8-second file',
            frontend_specs={f:resolve({},a) for f,a in alias.items()},external_role='previously observed development evaluation')
    for mode,name in [('recording_stateful','pcen_stateful_v2'),('per_window_reset','pcen_reset_v2')]:
        value=profile(mode);path=ROOT/'configs/datasets'/f'{name}.json';write(path,value);load_profile(path)
    # Historical experiment configs remain available; v2 aliases PCEN to the recording-aware kind.
    for path in (ROOT/'configs/experiments').glob('*_v1.json'):
        value=read(path);features={f for r in value['recipes'].values() for f in r['features']}
        specs=value.setdefault('feature_specs',{})
        for f in features:
            if specs.get(f,{}).get('kind',f)=='PCEN':specs.setdefault(f,{})['kind']='PCENStateful'
        value['protocol_id']=value['protocol_id'].removesuffix('_v1')+'_pcen_stateful_v2'
        value['output']='exports/'+value['protocol_id']
        value['annotation_manifest']=value['output']+'/annotations.jsonl'
        value['source_manifest']=str((DATA/'source/LogMel/split_manifest.json').relative_to(ROOT)).replace(chr(92),'/')
        write(path.with_name(path.stem.removesuffix('_v1')+'_pcen_stateful_v2.json'),value)
    active=ROOT/'configs/datasets/active_training.json'
    backup=active.with_name('pre_pcen_v2_active.json')
    if not backup.exists():write(backup,read(active))
    write(active,profile('recording_stateful'))
    print(json.dumps(summary))

if __name__=='__main__':main()
