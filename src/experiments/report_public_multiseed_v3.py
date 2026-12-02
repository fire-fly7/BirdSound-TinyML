"""Report preregistered paired effects; incomplete seed matrices cannot become confirmation results."""
import csv
import argparse
import numpy as np
from research_pipeline import ROOT,read,write,digest
from multiseed_public_protocol import OUT,validate_frozen
from paired_seed_statistics import exact_seed_sign_flip,holm_adjust,paired_seed_group_bootstrap

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bootstrap-repetitions',type=int,default=None)
    args=parser.parse_args();frozen=validate_frozen();config=frozen['protocol']
    registered=config['statistics']['paired_cluster_bootstrap_repetitions']
    if args.bootstrap_repetitions is not None and args.bootstrap_repetitions!=registered:
        raise ValueError('Confirmation report must use the preregistered bootstrap repetition count')
    data={};evidence={};summary=[]
    keys=('supported_macro_ap','positive_top1_hit','presence_auroc','presence_auprc')
    for domain in ('POW','HSN','SNE'):
        for method in config['methods']:
            for precision in config['precisions']:
                values=[]
                for seed in config['seeds']:
                    path=OUT/'evaluation'/domain/f'seed_{seed}'/method['id']/precision/'metrics.json'
                    result=read(path)
                    if result['protocol_sha256']!=digest(OUT/'frozen_protocol.json'):raise ValueError('Mixed evaluation protocols')
                    if result['probabilities_sha256']!=digest(path.parent/'clip_probabilities.npy'):raise ValueError('Prediction array changed')
                    evidence[str(path.relative_to(ROOT))]=digest(path)
                    data[domain,method['id'],precision,seed]=result
                    values.append(result['metrics'])
                row=dict(dataset=domain,method=method['id'],precision=precision,seeds=len(values))
                for key in keys:
                    series=np.asarray([v[key] for v in values],dtype=float)
                    row[key+'_mean']=float(series.mean());row[key+'_std']=float(series.std(ddof=1))
                summary.append(row)
    comparisons=[];domain='POW';precision=config['evaluation']['primary_precision']
    seeds=config['fresh_replication_seeds'];feature_cache=ROOT/'src/dataset_processing/output/BirdSet_public_v3'/domain
    labels=np.load(feature_cache/'target_multilabel.npy');groups=np.load(feature_cache/'group_index.npy')
    manifest=read(OUT/'public_manifests/POW.json')
    classes=[manifest['label_codes'].index(c) for c in config['evaluation']['primary_supported_codes']]
    for baseline in ('logmel','pcen'):
        differences=[data[domain,'pcen_embedding',precision,s]['metrics']['supported_macro_ap']-
            data[domain,baseline,precision,s]['metrics']['supported_macro_ap'] for s in seeds]
        arrays=[]
        for name in ('pcen_embedding',baseline):
            arrays.append(np.stack([np.load(OUT/'evaluation'/domain/f'seed_{s}'/name/precision/'clip_probabilities.npy') for s in seeds]))
        test=exact_seed_sign_flip(differences)
        interval=paired_seed_group_bootstrap(labels,arrays[0],arrays[1],groups,classes,
            repetitions=registered,seed=config['statistics']['bootstrap_seed'])
        comparisons.append(dict(dataset=domain,precision=precision,method='pcen_embedding',baseline=baseline,
            fresh_seeds=seeds,individual_paired_differences=differences,seed_test=test,paired_seed_group_interval=interval))
    adjusted=holm_adjust([c['seed_test']['two_sided_exact_p'] for c in comparisons])
    for result,p in zip(comparisons,adjusted):result['holm_adjusted_seed_p']=p
    with (OUT/'multiseed_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    write(OUT/'paired_confirmation_statistics.json',dict(comparisons=comparisons,
        caveat='Seed test is conditional on fixed public data; small numbers of recording/site-day groups and rare positives limit population inference'))
    write(OUT/'confirmation_report_audit.json',dict(status='complete',evaluation_reports=len(evidence),
        protocol_sha256=digest(OUT/'frozen_protocol.json'),source_reports=evidence,
        no_claim_of_universal_fusion_superiority=True))
    print(dict(status='complete',evaluations=len(evidence),primary_paired_comparisons=len(comparisons)))

if __name__=='__main__':main()
