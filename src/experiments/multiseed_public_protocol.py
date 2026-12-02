"""Plan, freeze, train and seal the preregistered public-domain replication without opening test scores."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import platform
from importlib.metadata import version
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile,feature_dir

CONFIG=ROOT/'configs/experiments/pcen_multiseed_public_v3.json'
OUT=ROOT/'exports/pcen_multiseed_public_v3'

def commands(config):
    jobs=[]
    for seed in config['fresh_replication_seeds']:
        folder=OUT/'runs'/f'seed_{seed}'
        common=['--dataset-profile',config['source_profile'],'--seed',str(seed),'--epochs',str(config['epochs'])]
        jobs.extend([
            dict(seed=seed,study='singles',arguments=['benchmark_active_training.py',*common,'--output',str(folder/'singles')]),
            dict(seed=seed,study='pcen',arguments=['run_fusion_stages_8class.py',*common,'--pairs','pcen','--stages','input','embedding','decision','--external','--output',str(folder/'pcen')]),
            dict(seed=seed,study='capacity',arguments=['run_fusion_stages_8class.py',*common,'--pairs','duplicate','--stages','embedding','--external','--output',str(folder/'capacity')])])
    return jobs

def checkpoint_folder(method,seed,config):
    if seed==42:
        profile=load_profile(config['source_profile'])
        if method['family']=='single':return ROOT/'exports'/(profile['dataset_id']+'_performance_v1')/'runs'/method['feature']
        return ROOT/profile['experiment_output']/'runs'/f"{method['pair']}_{method['stage']}_42"
    folder=OUT/'runs'/f'seed_{seed}'
    if method['family']=='single':return folder/'singles/runs'/method['feature']
    study='capacity' if method['pair']=='duplicate' else 'pcen'
    return folder/study/'runs'/f"{method['pair']}_{method['stage']}_{seed}"

def plan():
    config=read(CONFIG);audit=read(OUT/'public_metadata_audit.json')
    profile=load_profile(config['source_profile']);assert profile['pcen_mode']=='recording_stateful'
    jobs=commands(config)
    value=dict(protocol=config,commands=jobs,total_models=len(config['seeds'])*len(config['methods']),
        reusable_seed42_models=len(config['methods']),fresh_training_models=len(config['fresh_replication_seeds'])*len(config['methods']),
        precision_model_artifacts=len(config['seeds'])*len(config['methods'])*len(config['precisions']),
        dataset_audit_sha256=digest(OUT/'public_metadata_audit.json'),coverage=audit['datasets'],
        source_profile_sha256=digest(ROOT/config['source_profile']),training_started=False,
        new_domain_scores_opened=False,source_validation_is_not_an_independent_local_test=True)
    write(OUT/'execution_plan.json',value)
    print(dict(models=value['total_models'],fresh_models=value['fresh_training_models'],commands=len(jobs)))

def freeze():
    config=read(CONFIG);profile=load_profile(config['source_profile'])
    if (OUT/'confirmation_opened.json').exists() or list((OUT/'evaluation').rglob('metrics.json')):
        raise ValueError('New-domain model scores were already opened; this cannot be a blind preregistration')
    cache=ROOT/'src/dataset_processing/output/BirdSet_public_v3'
    verified={}
    for name in ('POW','HSN','SNE','SSW_support'):
        path=cache/name/'validation_summary.json';summary=read(path)
        if summary['status']!='passed' or not summary['no_predictions_computed']:raise ValueError('Public preparation not complete')
        for filename,sha in summary['files'].items():
            if digest(path.parent/filename)!=sha:raise ValueError(f'Public cache changed: {name}/{filename}')
        verified[name]=digest(path)
    inputs={}
    for feature in ('LogMel','PCEN','MFCC'):
        folder=feature_dir(feature,profile)
        for path in folder.glob('*.npy'):inputs[str(path.relative_to(ROOT))]=digest(path)
    sources=('benchmark_active_training.py','run_fusion_stages_8class.py','staged_fusion.py','frontend_runtime.py',
        'int8_inference.py','pcen_stateful.py','feature_frontends.py','multiseed_public_protocol.py',
        'public_soundscape_metrics.py','paired_seed_statistics.py','evaluate_public_soundscapes_v3.py','report_public_multiseed_v3.py')
    frozen=dict(protocol=config,config_sha256=digest(CONFIG),source_profile=profile,source_inputs=inputs,
        public_cache_summaries=verified,public_metadata_audit_sha256=digest(OUT/'public_metadata_audit.json'),
        implementation_sha256={n:digest(Path(__file__).with_name(n)) for n in sources},
        frozen_at=datetime.now().astimezone().isoformat(),new_domain_scores_opened=False)
    driver=ROOT/'src/dataset_processing/prepare_public_soundscapes_v3.py'
    frozen['data_preparation_driver_sha256']=digest(driver)
    frozen['initial_feature_driver_archive']=read(ROOT/'src/row_dataset/BirdSet_public_expansion_v3/code_snapshot/manifest.json')
    dependencies=['src/experiments/construct_model/DS_CNN_Model.py','src/experiments/Tranin.py',
        'src/experiments/run_channel_fusion.py','src/experiments/run_meeting_20261028.py',
        'src/experiments/evaluate_int8_experiments.py','src/experiments/evaluate_db3v.py',
        'src/experiments/training_dataset_registry.py','src/experiments/preflight_dimensions.py',
        'shared/deployment_contract.py','shared/deployment_contract.json']
    frozen['support_implementation_sha256']={name:digest(ROOT/name) for name in dependencies}
    frozen['runtime_libraries']={name:version(name) for name in ('numpy','scipy','librosa','tensorflow','keras','pyarrow','soundfile','soxr','scikit-learn')}
    frozen['python_version']=platform.python_version()
    frozen['registration_history']={p.name:digest(p) for p in (OUT/'registration_drafts').glob('*.json')}
    path=OUT/'frozen_protocol.json'
    if path.exists():raise ValueError('Already preregistered; do not overwrite the frozen protocol')
    write(path,frozen);plan();print('Protocol frozen before new-domain model evaluation')

def validate_frozen():
    frozen=read(OUT/'frozen_protocol.json')
    if frozen['config_sha256']!=digest(CONFIG):raise ValueError('Preregistered protocol changed')
    for name,sha in frozen['implementation_sha256'].items():
        if digest(Path(__file__).with_name(name))!=sha:raise ValueError(f'Preregistered implementation changed: {name}')
    if digest(OUT/'public_metadata_audit.json')!=frozen['public_metadata_audit_sha256']:raise ValueError('Public metadata audit changed')
    if digest(ROOT/'src/dataset_processing/prepare_public_soundscapes_v3.py')!=frozen['data_preparation_driver_sha256']:
        raise ValueError('Registered public-data preparation code changed')
    for name,sha in frozen['support_implementation_sha256'].items():
        if digest(ROOT/name)!=sha:raise ValueError(f'Indirect training/inference dependency changed: {name}')
    if platform.python_version()!=frozen['python_version']:raise ValueError('Registered Python version changed')
    if any(version(name)!=expected for name,expected in frozen['runtime_libraries'].items()):raise ValueError('Registered library version changed')
    return frozen

def train(seeds):
    frozen=validate_frozen();config=frozen['protocol']
    for name,sha in frozen['source_inputs'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Preregistered source tensors changed')
    selected=config['fresh_replication_seeds'] if not seeds else seeds
    if not set(selected)<=set(config['fresh_replication_seeds']):raise ValueError('Only preregistered fresh seeds may be trained')
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for job in commands(config):
        if job['seed'] not in selected:continue
        write(OUT/'training_progress.json',dict(status='training',seed=job['seed'],study=job['study']))
        with (logs/f"{job['seed']}_{job['study']}.log").open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,str(Path(__file__).parent/job['arguments'][0]),*job['arguments'][1:]],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f"Training failed: {job['seed']} {job['study']}")
    write(OUT/'training_progress.json',dict(status='selected_seeds_complete',seeds=selected))

def seal():
    frozen=validate_frozen();config=frozen['protocol'];models=[]
    for seed in config['seeds']:
        for method in config['methods']:
            folder=checkpoint_folder(method,seed,config);training=read(folder/'training.json')
            study=folder.parent.parent;protocol=read(study/'protocol.json')
            if protocol['seed']!=seed or protocol['epochs']!=config['epochs'] or read(study/'progress.json')['status']!='complete':
                raise ValueError('Incomplete or non-preregistered training budget')
            if (study/'.run.lock').exists():raise ValueError('Training/evaluation is still running')
            profile=load_profile(config['source_profile'])
            for feature in ('LogMel','PCEN','MFCC'):
                hashes=(protocol.get('dataset_sha256',{}).get(feature,{}).get('xeno',{}) if method['family']=='single'
                    else {name:values[feature] for name,values in protocol['dataset_sha256']['xeno'].items()} if feature in ('LogMel','PCEN') else {})
                for name,sha in hashes.items():
                    if name.endswith('.npy') and frozen['source_inputs'][str((feature_dir(feature,profile)/name).relative_to(ROOT))]!=sha:
                        raise ValueError('Model trained on a different source cohort')
            if digest(folder/'model.h5')!=training['model_sha256']:raise ValueError('Checkpoint changed')
            quant=read(folder/'INT8.json')['int8']
            if not quant['strict_int8'] or digest(folder/'model.int8.tflite')!=quant['tflite_sha256']:raise ValueError('Strict INT8 checkpoint incomplete')
            runtime=read(folder/'model.frontend.json')
            if method['id'].startswith('pcen') and 'PCENStateful' not in [s['kind'] for s in runtime['feature_specs']]:raise ValueError('Wrong PCEN state policy')
            models.append(dict(seed=seed,method=method['id'],directory=str(folder.relative_to(ROOT)),
                model_sha256=training['model_sha256'],tflite_sha256=quant['tflite_sha256'],runtime_sha256=digest(folder/'model.frontend.json')))
    path=OUT/'sealed_checkpoints.json'
    if path.exists():raise ValueError('Do not overwrite sealed checkpoints')
    write(path,dict(status='sealed',models=models,protocol_sha256=digest(OUT/'frozen_protocol.json'),
        sealed_at=datetime.now().astimezone().isoformat(),new_domain_scores_opened=False))
    print(dict(sealed_models=len(models),new_domain_evaluation_allowed=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('plan','freeze','train','seal'))
    parser.add_argument('--seeds',nargs='+',type=int)
    args=parser.parse_args()
    if args.stage=='plan':plan()
    elif args.stage=='freeze':freeze()
    elif args.stage=='train':train(args.seeds)
    else:seal()
