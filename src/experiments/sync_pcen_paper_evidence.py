"""Copy verified v2 result artifacts into the paper workspace without rewriting historical evidence."""
from pathlib import Path
import shutil
from research_pipeline import ROOT,read,write,digest

def main():
    source=ROOT/'exports/pcen_results_update_v2';target=ROOT/'paper/evidence/pcen_results_v2'
    audit=read(source/'validation_summary.json')
    assert audit['status']=='passed' and audit['evaluations']==50 and not audit['engineering_smoke_included']
    for name,expected in audit['csv_sha256'].items():assert digest(source/name)==expected
    target.mkdir(parents=True,exist_ok=True)
    files=['RESULTS.md','benchmark.csv','per_class_benchmark.csv','paired_reset_stateful_differences.csv',
        'fusion_vs_baselines.csv','quantization_differences.csv','validation_summary.json','host_latency.json','checkpoint_reuse.json',
        'prior_baseline.json','class_distribution.csv']
    hashes={}
    for name in files:
        if (target/name).exists() and digest(target/name)!=digest(source/name):
            raise ValueError(f'Paper evidence exists with different content; create a new version: {name}')
        shutil.copyfile(source/name,target/name)
        hashes[name]=digest(target/name)
    write(target/'evidence_manifest.json',dict(status='verified_copy',source=str(source.relative_to(ROOT)),files=hashes,
        scope='eight classes, seed 42, external development evaluations; not nine-class or MCU evidence',
        primary_results_sha256=digest(source/'validation_summary.json')))
    print(dict(output=str(target),files=len(files)))

if __name__=='__main__':main()
