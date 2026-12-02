"""Inventory and reversibly deduplicate reset-PCEN caches without invalidating result paths."""
import argparse
from collections import defaultdict,Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'src/dataset_processing/output'
OUT=ROOT/'archives/pcen_reset_cleanup_20261116'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def safe(p):
    resolved=p.resolve(strict=True)
    if not resolved.is_relative_to(ROOT) or not resolved.is_file() or p.is_symlink():
        raise ValueError(f'Not a regular workspace file: {p}')
    return resolved
def legacy_cache(p):
    parts=p.relative_to(DATA).parts
    return 'PCEN' in parts or parts[0].startswith(('PCEN_dataset_','PCEN_DB3V_external_','PCEN_BirdSet_external_'))
def rank(p):
    s=p.as_posix()
    return (0 if '/PCEN_full_chain_v2/' in s else 1 if '/PCEN_stateful_external_v1/' in s else 2,len(s),s)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():raise ValueError('Cleanup version already planned; inspect its manifest before repeating')
    files=[ROOT/p for p in ['src/experiments/training_dataset_registry.py','src/experiments/feature_frontends.py',
        'src/dataset_processing/data_sugment_PCEN.py','src/dataset_processing/data_sugment_MFCC.py',
        'src/dataset_processing/sync_pcen_stateful_external.py','src/experiments/test_birdset_migration.py']]
    files+=list((ROOT/'configs/experiments').glob('*_v1.json'))
    files+=list((ROOT/'configs/datasets').glob('*.json'))
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    bundle=OUT/'before_cleanup.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for name,expected in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==expected
    write(OUT/'snapshot_manifest.json',dict(files=hashes,zip_sha256=digest(bundle),status='verified'))
    sizes=defaultdict(list);inventory=[]
    for p in DATA.rglob('*.npy'):
        if legacy_cache(p):
            safe(p);s=p.stat();sizes[s.st_size].append(p)
            inventory.append(dict(path=str(p.relative_to(ROOT)),bytes=s.st_size))
    groups=[];saving=0
    for size,paths in sizes.items():
        if len(paths)<2:continue
        by_hash=defaultdict(list)
        for p in paths:by_hash[digest(p)].append(p)
        for sha,items in by_hash.items():
            if len(items)<2:continue
            items.sort(key=rank);keeper=items[0];ks=keeper.stat()
            replacements=[p for p in items[1:] if not os.path.samefile(p,keeper)]
            if not replacements:continue
            inodes=Counter((p.stat().st_dev,p.stat().st_ino) for p in items)
            estimated=0
            for identity in set((p.stat().st_dev,p.stat().st_ino) for p in replacements):
                p=next(p for p in replacements if (p.stat().st_dev,p.stat().st_ino)==identity)
                if p.stat().st_nlink<=inodes[identity]:estimated+=size
            saving+=estimated
            groups.append(dict(keeper=str(keeper.relative_to(ROOT)),sha256=sha,bytes=size,
                replacements=[str(p.relative_to(ROOT)) for p in replacements],estimated_reclaimed_bytes=estimated))
    protected={}
    for base in ('exports/pcen_results_update_v2','paper/evidence/pcen_results_v2'):
        for p in (ROOT/base).rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    write(OUT/'plan.json',dict(status='planned',scope='only byte-identical reset-PCEN .npy files',
        legacy_files=inventory,groups=groups,estimated_reclaimed_bytes=saving,protected_results=protected,
        recovery='Copy the verified keeper to an unlinked destination to restore an independent original file; all data bytes remain available'))
    print(dict(groups=len(groups),duplicate_files=sum(len(g['replacements']) for g in groups),estimated_reclaimed_bytes=saving),flush=True)

def apply():
    plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    if (OUT/'completed.json').exists():raise ValueError('Cleanup already completed')
    if list((ROOT/'exports').rglob('.run.lock')):raise ValueError('Stop experimental runs before cache deduplication')
    journal=[];free_before=shutil.disk_usage(ROOT).free
    for group in plan['groups']:
        keeper=safe(ROOT/group['keeper']);expected=group['sha256']
        if digest(keeper)!=expected:raise ValueError(f'Keeper changed: {keeper}')
        for name in group['replacements']:
            p=safe(ROOT/name)
            if os.path.samefile(p,keeper):continue
            if digest(p)!=expected or p.stat().st_dev!=keeper.stat().st_dev:raise ValueError(f'Cache changed or different volume: {p}')
            original_mode=p.stat().st_mode
            # Unlink only this verified duplicate, never directories or unique data.
            os.chmod(p,stat.S_IREAD|stat.S_IWRITE)
            p.unlink()
            try:os.link(keeper,p)
            except Exception:
                shutil.copyfile(keeper,p);os.chmod(p,original_mode);raise
            assert os.path.samefile(p,keeper) and digest(p)==expected
            journal.append(dict(path=name,keeper=group['keeper'],sha256=expected,original_mode=original_mode))
            write(OUT/'journal.json',journal)
        # Immutable published caches must not be overwritten through any shared alias.
        os.chmod(keeper,stat.S_IREAD)
    for name,expected in plan['protected_results'].items():assert digest(ROOT/name)==expected,name
    result=dict(status='passed',deduplicated_files=len(journal),groups=len(plan['groups']),
        estimated_reclaimed_bytes=plan['estimated_reclaimed_bytes'],observed_free_space_change=shutil.disk_usage(ROOT).free-free_before,
        protected_result_files=len(plan['protected_results']),paths_and_contents_preserved=True,
        protection='Shared cache files are read-only; regenerate into a new versioned directory')
    write(OUT/'completed.json',result);print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('plan','apply'))
    args=parser.parse_args();prepare() if args.stage=='plan' else apply()
