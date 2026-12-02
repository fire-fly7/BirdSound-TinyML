"""Open preregistered public test scores only after all model checkpoints are sealed."""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from multiseed_public_protocol import OUT,validate_frozen
from public_soundscape_metrics import evaluate,support_presence_threshold

CACHE=ROOT/'src/dataset_processing/output/BirdSet_public_v3'

def pool_windows(probabilities,clip_index,window_weight,clip_count):
    probabilities=np.asarray(probabilities,dtype=np.float64);index=np.asarray(clip_index)
    weights=np.asarray(window_weight,dtype=np.float64)
    if probabilities.shape!=(len(index),8) or len(weights)!=len(index) or np.any(weights<=0):raise ValueError('Invalid window pooling inputs')
    if len(index)==0 or index.min()<0 or index.max()>=clip_count:raise ValueError('Clip index outside manifest')
    sums=np.zeros((clip_count,8));np.add.at(sums,index,probabilities*weights[:,None])
    totals=np.bincount(index,weights=weights,minlength=clip_count)
    if np.any(totals<=0):raise ValueError('Clip without valid audio windows')
    return sums/totals[:,None]

def predict_clips(folder,dataset,precision):
    import tensorflow as tf
    from benchmark_active_training import transform
    from run_channel_fusion import Fp32Predictor
    from int8_inference import FeatureInputSpec,StrictInt8Predictor
    runtime=read(folder/'model.frontend.json');channels=runtime['channels'];norm=runtime['normalization']
    data=CACHE/dataset;summary=read(data/'validation_summary.json')
    if summary['status']!='passed':raise ValueError('Public cache is not validated')
    arrays=[]
    for feature in channels:
        kind='LogMel' if feature=='DeltaLogMel' else 'PCENStateful' if feature=='PCEN' else feature
        arrays.append(np.load(data/(kind+'.npy'),mmap_mode='r'))
    spec=FeatureInputSpec('public_frozen',tuple(arrays[0].shape[1:]),channel_dimension=len(channels),class_count=8)
    predictor=StrictInt8Predictor(folder/'model.int8.tflite',spec,batch_size=128,num_threads=4) if precision=='INT8' else Fp32Predictor(tf.keras.models.load_model(folder/'model.h5',compile=False),spec)
    index=np.load(data/'clip_index.npy');weights=np.load(data/'window_weight.npy')
    sums=np.zeros((summary['clips'],8),dtype=np.float64)
    for start in range(0,len(index),512):
        parts=[((transform(a[start:start+512],kind)-m)/s).astype(np.float32) for a,kind,(m,s) in zip(arrays,channels,norm)]
        packed=parts[0] if len(parts)==1 else np.stack(parts,axis=-1)
        probabilities,_=predictor.predict(packed)
        np.add.at(sums,index[start:start+512],probabilities.astype(np.float64)*weights[start:start+512,None])
    totals=np.bincount(index,weights=weights,minlength=summary['clips'])
    if np.any(totals<=0):raise ValueError('Unrepresented public clip')
    tf.keras.backend.clear_session()
    return sums/totals[:,None]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',nargs='+',choices=('POW','HSN','SNE','SSW'),default=['POW','HSN','SNE'])
    parser.add_argument('--seeds',nargs='+',type=int)
    args=parser.parse_args();frozen=validate_frozen();sealed=read(OUT/'sealed_checkpoints.json')
    config=frozen['protocol'];expected=len(config['seeds'])*len(config['methods'])
    if sealed['status']!='sealed' or len(sealed['models'])!=expected or sealed['protocol_sha256']!=digest(OUT/'frozen_protocol.json'):
        raise ValueError('Complete and seal all preregistered checkpoints before opening confirmation scores')
    selected=set(args.seeds or config['seeds'])
    if not selected<=set(config['seeds']):raise ValueError('Unregistered seeds')
    for model in sealed['models']:
        folder=ROOT/model['directory']
        if digest(folder/'model.h5')!=model['model_sha256'] or digest(folder/'model.int8.tflite')!=model['tflite_sha256'] or digest(folder/'model.frontend.json')!=model['runtime_sha256']:
            raise ValueError('Sealed checkpoint changed')
    for dataset in ('SSW_support',*args.datasets):
        summary=read(CACHE/dataset/'validation_summary.json')
        for name,sha in summary['files'].items():
            if digest(CACHE/dataset/name)!=sha:raise ValueError('Frozen public feature arrays changed')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    if not (OUT/'confirmation_opened.json').exists():
        write(OUT/'confirmation_opened.json',dict(opened_at=datetime.now().astimezone().isoformat(),
            protocol_sha256=digest(OUT/'frozen_protocol.json'),sealed_checkpoints_sha256=digest(OUT/'sealed_checkpoints.json')))
    for model in sealed['models']:
        if model['seed'] not in selected:continue
        folder=ROOT/model['directory']
        for precision in config['precisions']:
            calibration_dest=OUT/'thresholds'/f"seed_{model['seed']}"/model['method']/precision
            calibration_dest.mkdir(parents=True,exist_ok=True)
            if (calibration_dest/'threshold.json').exists():threshold=read(calibration_dest/'threshold.json')
            else:
                support=predict_clips(folder,'SSW_support',precision)
                labels=np.load(CACHE/'SSW_support/target_multilabel.npy')
                threshold=support_presence_threshold(labels,support)
                threshold.update(model_sha256=model['model_sha256'],precision=precision,tflite_sha256=model['tflite_sha256'],
                    protocol_sha256=digest(OUT/'frozen_protocol.json'),support_cache_sha256=digest(CACHE/'SSW_support/validation_summary.json'))
                write(calibration_dest/'threshold.json',threshold)
                np.save(calibration_dest/'clip_probabilities.npy',support)
            if threshold['model_sha256']!=model['model_sha256'] or threshold['precision']!=precision or threshold['protocol_sha256']!=digest(OUT/'frozen_protocol.json'):
                raise ValueError('Threshold belongs to another model or protocol')
            for dataset in args.datasets:
                destination=OUT/'evaluation'/dataset/f"seed_{model['seed']}"/model['method']/precision
                if (destination/'metrics.json').exists():
                    cached=read(destination/'metrics.json')
                    if cached['model_sha256']!=model['model_sha256'] or cached['probabilities_sha256']!=digest(destination/'clip_probabilities.npy'):
                        raise ValueError('Cached public evaluation changed')
                    continue
                destination.mkdir(parents=True,exist_ok=True)
                summary=read(CACHE/dataset/'validation_summary.json')
                manifest=read(OUT/'public_manifests'/f'{dataset}.json')
                if summary['manifest_sha256']!=digest(OUT/'public_manifests'/f'{dataset}.json'):raise ValueError('Evaluation order changed')
                probabilities=predict_clips(folder,dataset,precision)
                labels=np.load(CACHE/dataset/'target_multilabel.npy')
                result=evaluate(labels,probabilities,np.load(CACHE/dataset/'globally_singleton.npy'),
                    threshold=threshold['threshold'],strata=[c['stratum'] for c in manifest['clips']])
                np.save(destination/'clip_probabilities.npy',probabilities)
                write(destination/'metrics.json',dict(dataset=dataset,seed=model['seed'],method=model['method'],precision=precision,
                    metrics=result,model_sha256=model['model_sha256'],tflite_sha256=model['tflite_sha256'],
                    protocol_sha256=digest(OUT/'frozen_protocol.json'),cache_summary_sha256=digest(CACHE/dataset/'validation_summary.json'),
                    probabilities_sha256=digest(destination/'clip_probabilities.npy'),threshold=threshold,
                    scope='eight-class outputs with support-calibrated rejection; not ninth-class training'))
                print(dataset,model['seed'],model['method'],precision,result['supported_macro_ap'],flush=True)

if __name__=='__main__':main()
