"""Restore omitted public caches/predictions without replacing historical hashes."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src/experiments'),str(ROOT/'src/dataset_processing')]
from research_pipeline import read,digest

def caches(datasets):
    import prepare_public_soundscapes_v3 as preparation
    destination=preparation.DEST
    for name in datasets:
        folder=destination/name;expected=read(folder/'validation_summary.json')
        if all((folder/file).exists() and digest(folder/file)==sha for file,sha in expected['files'].items()):
            print(name,'existing cache matches');continue
        with tempfile.TemporaryDirectory() as temporary:
            preparation.DEST=Path(temporary)
            try:preparation.prepare(name)
            finally:preparation.DEST=destination
            rebuilt=Path(temporary)/name
            for file,sha in expected['files'].items():
                if digest(rebuilt/file)!=sha:
                    raise ValueError(f'{name}/{file} differs across environments; original provenance kept unchanged')
            # Only validated data are installed; historical summary remains byte-identical.
            for file in expected['files']:
                target=folder/file
                if target.exists():raise ValueError(f'Partial cache exists: {target}; retain it separately before retrying')
            for file in expected['files']:shutil.copyfile(rebuilt/file,folder/file)
        print(name,'cache restored with original data hashes')

def predictions(seeds):
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from multiseed_public_protocol import validate_frozen,OUT
    from evaluate_public_soundscapes_v3 import predict_clips
    validate_frozen();sealed=read(OUT/'sealed_checkpoints.json')
    for model in sealed['models']:
        if seeds and model['seed'] not in seeds:continue
        folder=ROOT/model['directory'].replace(chr(92),'/')
        if digest(folder/'model.h5')!=model['model_sha256'] or digest(folder/'model.int8.tflite')!=model['tflite_sha256']:
            raise ValueError('Sealed model changed')
        for precision in ('FP32','INT8'):
            for dataset in ('POW','HSN','SNE'):
                path=OUT/'evaluation'/dataset/f"seed_{model['seed']}"/model['method']/precision
                expected=read(path/'metrics.json')['probabilities_sha256'];target=path/'clip_probabilities.npy'
                if target.exists():
                    if digest(target)!=expected:raise ValueError('Existing prediction hash mismatch')
                    continue
                values=predict_clips(folder,dataset,precision);temporary=path/'clip_probabilities.recomputed.npy'
                np.save(temporary,values)
                if digest(temporary)!=expected:
                    raise ValueError(f'Recomputed predictions differ: {temporary}; retained separately, historical metrics unchanged')
                temporary.replace(target);print(dataset,model['seed'],model['method'],precision,'restored',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['caches','predictions'])
    parser.add_argument('--datasets',nargs='+',default=['POW','HSN','SNE','SSW_support'],choices=['POW','HSN','SNE','SSW_support'])
    parser.add_argument('--seeds',nargs='+',type=int)
    args=parser.parse_args();caches(args.datasets) if args.stage=='caches' else predictions(args.seeds)
