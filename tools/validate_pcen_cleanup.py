"""Check archived reset parity, canonical stateful routing and immutable evidence after cleanup."""
import hashlib
import json
import os
import re
from pathlib import Path
import stat
import sys
import types
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src/experiments'))
from feature_frontends import resolve,extract,extract_recording
from training_dataset_registry import load_profile,dataset_dirs
OUT=ROOT/'archives/pcen_reset_cleanup_20261116'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    result=read(OUT/'completed.json');assert result['status']=='passed'
    plan=read(OUT/'plan.json');snapshot=read(OUT/'snapshot_manifest.json')
    assert digest(OUT/'before_cleanup.zip')==snapshot['zip_sha256']
    with zipfile.ZipFile(OUT/'before_cleanup.zip') as bundle:
        assert bundle.testzip() is None
        for path,sha in snapshot['files'].items():assert hashlib.sha256(bundle.read(path)).hexdigest()==sha
        old=types.ModuleType('archived_frontends')
        exec(compile(bundle.read('src/experiments/feature_frontends.py'),'archived_frontends.py','exec'),old.__dict__)
    wave=np.random.default_rng(42).normal(0,.02,(4,16000)).astype(np.float32);wave[0]=0
    for kind in ('LogMel','MFCC','PCEN'):
        for bands in ((16,40,80) if kind=='PCEN' else (40,)):
            config={'feature_specs':{kind:dict(kind=kind,mel_bands=bands)}}
            spec=resolve(config,kind);assert spec==old.resolve(config,kind)
            np.testing.assert_array_equal(extract(wave,spec),old.extract(wave,spec))
    spec=resolve({},'PCENStateful');assert spec==old.resolve({},'PCENStateful')
    np.testing.assert_array_equal(extract_recording(wave.reshape(-1),spec,[0,2,3]),
        old.extract_recording(wave.reshape(-1),spec,[0,2,3]))
    for group in plan['groups']:
        keeper=ROOT/group['keeper'];assert digest(keeper)==group['sha256']
        assert not keeper.stat().st_mode&stat.S_IWRITE
        for path in group['replacements']:assert os.path.samefile(ROOT/path,keeper)
    for path,sha in plan['protected_results'].items():assert digest(ROOT/path)==sha,path
    results=read(ROOT/'exports/pcen_results_update_v2/validation_summary.json')
    for path,sha in results['source_report_sha256'].items():assert digest(ROOT/path)==sha,path
    profile=load_profile();assert profile['pcen_mode']=='recording_stateful'
    assert all('PCENStateful' in str(p) for p in dataset_dirs('PCEN',profile).values())
    checks=dict(status='passed',reset_outputs='bit-exact against verified pre-cleanup source snapshot',
        stateful_outputs='bit-exact',current_profile='recording_stateful',
        deduplicated_files=result['deduplicated_files'],all_shared_caches_read_only=True,
        protected_result_files=len(plan['protected_results']),estimated_reclaimed_bytes=result['estimated_reclaimed_bytes'])
    checks['formal_evaluations_unchanged']=len(results['source_report_sha256'])
    tests=read(ROOT/'outputs/pcen_chain_test_modules/summary.json');assert tests['status']=='passed'
    count=0
    for module in tests['modules']:
        log=(ROOT/'outputs/pcen_chain_test_modules'/(Path(module['module']).stem+'.log')).read_text(encoding='utf-8',errors='replace')
        match=re.search(r'Ran (\d+) tests? in',log);assert match and '\nOK' in log
        count+=int(match.group(1))
    cli=read(ROOT/'outputs/legacy_pcen_cli_checks.json');assert cli['status']=='passed'
    checks.update(regression_tests_passed=count,cli_protection_checks_passed=len(cli['checks']))
    (OUT/'validation_summary.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(checks)

if __name__=='__main__':main()
