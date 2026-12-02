"""Audit v2 engineering evidence without interpreting smoke accuracy as research results."""
import csv
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile,dataset_dirs
from frontend_runtime import load_contract

def main():
    profile=load_profile();assert profile['pcen_mode']=='recording_stateful'
    output=ROOT/'exports/pcen_full_chain_update_v2';output.mkdir(parents=True,exist_ok=True)
    checks={}
    data=ROOT/'src/dataset_processing/output/PCEN_full_chain_v2'
    checks['data']=read(data/'validation_summary.json');assert checks['data']['status']=='passed'
    assert checks['data']['manifest_sha256']==digest(data/'manifest.json')
    # Every newly copied frontend from the already audited cohort must retain its bytes.
    base=ROOT/'src/dataset_processing/output/PCEN_stateful_external_v1'
    unchanged=0
    for name,expected in read(data/'manifest.json')['files'].items():
        if (base/name).exists():
            assert digest(base/name)==expected, name
            unchanged+=1
    checks['unchanged_synchronized_cache_files']=unchanged
    tests=read(ROOT/'outputs/pcen_chain_test_modules/summary.json');assert tests['status']=='passed'
    total=0
    for module in tests['modules']:
        log=(ROOT/'outputs/pcen_chain_test_modules'/(Path(module['module']).stem+'.log')).read_text(encoding='utf-8',errors='replace')
        count=re.search(r'Ran (\d+) tests? in',log);assert count and '\nOK' in log
        total+=int(count.group(1))
    checks['regression']=dict(modules=len(tests['modules']),tests=total,status='passed',execution='isolated process per module')
    models=[]
    for family,folder,expected in [('single','pcen_full_chain_v2_smoke_single',1),('stages','pcen_full_chain_v2_smoke_stages',5)]:
        study=ROOT/'exports'/folder;protocol=read(study/'protocol.json')
        assert protocol['epochs']==1
        reports=list((study/'runs').glob('*/INT8.json'));assert len(reports)==expected
        for path in reports:
            report=read(path);model=path.parent/'model.h5';runtime=load_contract(model)
            assert runtime and 'PCENStateful' in [s['kind'] for s in runtime['feature_specs']]
            assert report['int8']['strict_int8'] and report['int8']['frontend_runtime']==runtime
            assert digest(path.parent/'model.int8.tflite')==report['int8']['tflite_sha256']
            assert report['protocol_sha256']==digest(study/'protocol.json')
            training=read(path.parent/'training.json')
            assert runtime['normalization']==([training['normalization']] if family=='single' else training['normalization'])
            models.append(dict(family=family,model=str(model.relative_to(ROOT)),tflite_sha256=report['int8']['tflite_sha256']))
    checks['strict_int8_smoke_models']=models
    dynamic=ROOT/'exports/pcen_full_chain_v2_smoke_dynamic'
    protocol=read(dynamic/'protocol.json');assert protocol['dataset_profile']['dataset_id']==profile['dataset_id']
    reports=list((dynamic/'runs').glob('*/results.json'));assert len(reports)==15
    for path in reports:
        report=read(path)
        assert report['protocol_sha256']==digest(dynamic/'protocol.json')
        assert report['model_sha256']==digest(path.parent/'model.keras')
    checks['dynamic_fp32_smoke_models']=len(reports)
    preflights={}
    for config,sub,key in [('birdsound9_dimensions_pcen_stateful_v2','dimension_preflight','recipes'),
                           ('birdsound9_fusion_stages_pcen_stateful_v2','preflight','results')]:
        folder=ROOT/'exports'/config/sub;summary=read(folder/'summary.json')
        assert not summary['scientific_training_completed']
        assert summary['config_sha256']==digest(ROOT/'configs/experiments'/(config+'.json'))
        assert all(r['strict_int8'] for r in summary[key])
        preflights[config]=len(summary[key])
    checks['nine_output_synthetic_preflights']=preflights
    metadata=read(ROOT/'exports/pcen_full_chain_v2_smoke_single/runs/PCEN/INT8.json')['int8']
    meta=output/'export_guard_metadata.json';write(meta,metadata)
    model=ROOT/'exports/pcen_full_chain_v2_smoke_single/runs/PCEN/model.int8.tflite'
    guards=[]
    for tool,option in [('generate_deployment.py','--model'),('generate_model_bundle.py','--tflite')]:
        dest=output/(Path(tool).stem+'_must_not_export')
        result=subprocess.run([sys.executable,str(ROOT/'tools'/tool),option,str(model),'--metadata',str(meta),'--output-dir',str(dest)],
            cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=result.stdout.decode('utf-8',errors='replace')
        assert result.returncode!=0 and 'API v2' in log and not dest.exists(),log
        (output/(tool+'.log')).write_text(log,encoding='utf-8')
        guards.append(dict(tool=tool,incompatible_firmware_export_rejected=True,no_output_written=True))
    checks['deployment_guards']=guards
    sources=[*list((ROOT/'src/experiments').glob('*.py')),
             *list((ROOT/'src/dataset_processing').glob('*pcen*.py')),
             ROOT/'src/dataset_processing/prepare_full_chain_profile.py',ROOT/'tools/generate_deployment.py',ROOT/'tools/generate_model_bundle.py']
    checks['implementation_sha256']={str(p.relative_to(ROOT)):digest(p) for p in sources}
    checks.update(status='passed',scope='experiment-chain update and engineering validation only',
        full_budget_matrix_retrained=False,real_nine_class_training=False,firmware_or_board_validated=False)
    write(output/'validation_summary.json',checks)
    print(dict(status='passed',regression=checks['regression'],strict_int8_smoke_models=len(models),
        dynamic_models=len(reports),synthetic_preflights=preflights,output=str(output)))

if __name__=='__main__':main()
