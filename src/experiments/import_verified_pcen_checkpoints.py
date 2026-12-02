"""Reuse full-budget weights only after proving source tensors, normalization and graph equivalence."""
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile,dataset_dirs
from frontend_runtime import contract,write_contract
from construct_model.DS_CNN_Model import create_model as single
from staged_fusion import create_model as fusion
from benchmark_active_training import transform

OLD=ROOT/'exports/birdset_focal8_v1_performance_v1'
FUSION=ROOT/'exports/fusion_stages_birdset8_v1'
STATE=ROOT/'exports/pcen_stateful_sync_v1'
STAGES=('input','block1','block2','embedding','decision')
hash_cache={}
def hashed(p):
    p=Path(p)
    if p not in hash_cache:hash_cache[p]=digest(p)
    return hash_cache[p]

def transfer(origin,destination,old_dirs,new_dirs,features,stage=None,pair=None):
    origin,destination=Path(origin),Path(destination)
    if destination.exists():raise ValueError(f'Destination exists: {destination}')
    info=read(origin/'training.json');assert hashed(origin/'model.h5')==info['model_sha256']
    proof={}
    for feature in set(features):
        base='LogMel' if feature=='DeltaLogMel' else feature
        for name in ('train_data.npy','validation_data.npy','train_label.npy','validation_label.npy',
                     'train_recording_index.npy','validation_recording_index.npy','train_sample_weight.npy','label_map.json'):
            a,b=old_dirs[base]/name,new_dirs[base]['xeno']/name
            assert hashed(a)==hashed(b),(feature,name)
            proof[f'{base}/{name}']=hashed(b)
    norm=info['normalization']
    if not isinstance(norm[0],list):norm=[norm]
    values=[]
    for feature,(m,s) in zip(features,norm,strict=True):
        base='LogMel' if feature=='DeltaLogMel' else feature
        raw=np.load(new_dirs[base]['xeno']/'train_data.npy',mmap_mode='r')
        raw=transform(raw,feature)
        actual=[float(raw.mean(dtype=np.float64)),float(raw.std(dtype=np.float64))]
        assert actual==[m,s],(feature,actual,[m,s])
        values.append(((raw[:4]-m)/s).astype(np.float32))
    x=values[0][...,None] if len(values)==1 else np.stack(values,axis=-1)
    tf.keras.backend.clear_session()
    old=tf.keras.models.load_model(origin/'model.h5',compile=False)
    expected=single(x.shape[1:],8) if stage is None else fusion(x.shape[1:],8,stage)
    expected.set_weights(old.get_weights())
    np.testing.assert_allclose(np.asarray(old(x,training=False)),np.asarray(expected(x,training=False)),rtol=1e-6,atol=1e-6)
    assert len(info['history']['loss'])<=30 and np.isfinite(info['history']['val_recording_macro_f1']).all()
    provenance=dict(origin=str(origin.relative_to(ROOT)),origin_training_sha256=hashed(origin/'training.json'),
        model_sha256=info['model_sha256'],source_array_sha256=proof,graph_check='current architecture with identical weights predicts identical normalized source probes',
        scope='checkpoint reuse only; all external scores and PTQ are recomputed',seed=42,epochs_limit=30)
    destination.mkdir(parents=True)
    for name in ('model.h5','best.keras'):
        if (origin/name).exists():shutil.copyfile(origin/name,destination/name)
    updated=dict(info,normalization=norm[0] if stage is None else norm,checkpoint_reuse=provenance)
    if stage is not None:updated.update(pair=pair,stage=stage,seed=42)
    write(destination/'training.json',updated)
    write_contract(destination/'model.h5',contract(new_dirs,features,norm))
    print(str(destination.relative_to(ROOT)),flush=True)
    return provenance

def main():
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    original=read(OLD/'protocol.json');assert original['seed']==42 and original['epochs']==30
    state=read(STATE/'training_protocol.json');assert state['seed']==42 and state['epochs']==30
    previous=read(FUSION/'protocol.json');assert previous['seed']==42 and previous['epochs']==30
    records=[]
    for mode,profile_name in [('stateful','active'),('reset','configs/datasets/pcen_reset_v2.json')]:
        profile=load_profile(profile_name);dirs={f:dataset_dirs(f,profile) for f in ('LogMel','PCEN','MFCC')}
        old_dirs={f:ROOT/original['profile']['feature_dirs'][f] for f in dirs}
        output=ROOT/'exports'/(profile['dataset_id']+'_performance_v1')
        kinds=('LogMel','PCEN','MFCC','DeltaLogMel') if mode=='stateful' else ('PCEN',)
        for kind in kinds:
            origin=OLD/'runs'/kind;source=dict(old_dirs)
            if kind=='PCEN' and mode=='stateful':
                origin=STATE/'runs/PCENStateful';source['PCEN']=ROOT/'src/dataset_processing/output/PCEN_stateful_external_v1/source/PCENStateful'
            records.append(transfer(origin,output/'runs'/kind,source,dirs,[kind]))
        pairs=('pcen','delta','duplicate') if mode=='stateful' else ('pcen',)
        for pair in pairs:
            for stage in STAGES:
                origin=FUSION/'runs'/f'{pair}_{stage}_42';source=dict(old_dirs)
                if pair=='pcen' and mode=='stateful':
                    if stage!='input':continue
                    origin=STATE/'runs/FusionStateful';source['PCEN']=ROOT/'src/dataset_processing/output/PCEN_stateful_external_v1/source/PCENStateful'
                features=['LogMel','PCEN' if pair=='pcen' else 'DeltaLogMel' if pair=='delta' else 'LogMel']
                records.append(transfer(origin,ROOT/profile['experiment_output']/'runs'/f'{pair}_{stage}_42',source,dirs,features,stage,pair))
    write(ROOT/'exports/pcen_results_update_v2/checkpoint_reuse.json',dict(status='verified',models=records,implementation_sha256=digest(Path(__file__))))

if __name__=='__main__':main()
