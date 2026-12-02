"""Measure the completed v2 matrix in one idle-host session with a common feature wrapper."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
import platform
from pathlib import Path
from time import perf_counter
from datetime import datetime
import numpy as np
import tensorflow as tf
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile,dataset_dirs
from benchmark_active_training import transform
from run_channel_fusion import Fp32Predictor
from int8_inference import FeatureInputSpec,StrictInt8Predictor

OUT=ROOT/'exports/pcen_results_update_v2'
def jobs():
    for mode,profile_path in [('stateful','active'),('reset','configs/datasets/pcen_reset_v2.json')]:
        profile=load_profile(profile_path)
        base=ROOT/'exports'/(profile['dataset_id']+'_performance_v1')
        fusion=ROOT/profile['experiment_output']
        for folder in (base,fusion):
            if (folder/'.run.lock').exists() or read(folder/'progress.json')['status']!='complete':
                raise ValueError(f'Complete all model jobs before timing: {folder}')
        for kind in read(base/'protocol.json')['features']:
            yield mode,profile,'single',kind,'single',base/'runs'/kind,base
        proto=read(fusion/'protocol.json')
        for pair in proto['pairs']:
            for stage in proto['stages']:
                yield mode,profile,'fusion',pair,stage,fusion/'runs'/f'{pair}_{stage}_42',fusion

def main():
    started_at=datetime.now().astimezone().isoformat()
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    all_jobs=list(jobs());rows=[]
    target=OUT/'host_latency.json'
    if target.exists():raise ValueError('Timing is immutable; choose a new version before repeating')
    for mode,profile,family,name,stage,folder,study in all_jobs:
        training=read(folder/'training.json')
        features=[name] if family=='single' else ['LogMel','PCEN' if name=='pcen' else 'DeltaLogMel' if name=='delta' else 'LogMel']
        norm=[training['normalization']] if family=='single' else training['normalization']
        raw=[np.load(dataset_dirs('LogMel' if f=='DeltaLogMel' else f,profile)['xeno']/'validation_data.npy',mmap_mode='r') for f in features]
        spec=FeatureInputSpec(name,tuple(raw[0].shape[1:]),channel_dimension=len(features),class_count=8)
        for precision in ('FP32','INT8'):
            report=read(folder/(precision+'.json'))
            assert report['model_sha256']==digest(folder/'model.h5')
            if precision=='INT8':
                assert report['int8']['tflite_sha256']==digest(folder/'model.int8.tflite')
                predictor=StrictInt8Predictor(folder/'model.int8.tflite',spec,batch_size=1,num_threads=4)
            else:predictor=Fp32Predictor(tf.keras.models.load_model(folder/'model.h5',compile=False),spec)
            def invoke(i):
                parts=[((transform(a[i:i+1],f)-m)/s).astype(np.float32) for a,f,(m,s) in zip(raw,features,norm)]
                values=parts[0] if len(parts)==1 else np.stack(parts,axis=-1)
                return predictor.predict(values)
            for i in range(50):invoke(i)
            times=[];rounds=[]
            for r in range(3):
                current=[]
                for k in range(200):
                    start=perf_counter();p,_=invoke((r*200+k)%len(raw[0]));current.append((perf_counter()-start)*1000)
                assert p.shape==(1,8) and np.isfinite(p).all()
                times.extend(current);rounds.append(float(np.median(current)))
            row=dict(mode=mode,family=family,name=name,stage=stage,precision=precision,
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),per_round_median_ms=rounds,
                model_sha256=report['model_sha256'],tflite_sha256=report['int8']['tflite_sha256'] if precision=='INT8' else None,
                protocol_sha256=digest(study/'protocol.json'))
            rows.append(row);print(row,flush=True)
        tf.keras.backend.clear_session()
    write(target,dict(status='complete',warmup=50,rounds=3,repeats_per_round=200,batch_size=1,
        fp32_threads=8,int8_threads=4,platform=platform.platform(),logical_cpus=os.cpu_count(),tensorflow=tf.__version__,
        processor=platform.processor(),started_at=started_at,completed_at=datetime.now().astimezone().isoformat(),
        implementation_sha256=digest(Path(__file__)),rows=rows,
        scope='common raw feature wrapper including normalization, packing, quantization/inference/dequantization; excludes acoustic frontend, audio IO and MCU'))

if __name__=='__main__':main()
