"""Paired effects with explicit seed and recording-cluster units; never count windows as replicates."""
from itertools import product
import numpy as np
from sklearn.metrics import average_precision_score

def exact_seed_sign_flip(differences):
    delta=np.asarray(differences,dtype=np.float64)
    if delta.ndim!=1 or not len(delta) or not np.isfinite(delta).all():raise ValueError('Finite paired seed differences required')
    if len(delta)>20:raise ValueError('Exact enumeration too large; preregister a Monte Carlo alternative')
    observed=abs(float(delta.mean()));count=0
    for signs in product((-1.,1.),repeat=len(delta)):
        count+=abs(float((delta*np.asarray(signs)).mean()))>=observed-1e-14
    return dict(mean_difference=float(delta.mean()),sample_std=float(delta.std(ddof=1)) if len(delta)>1 else None,
        paired_seeds=len(delta),two_sided_exact_p=float(count/(2**len(delta))),
        minimum_nonzero_two_sided_p=2/(2**len(delta)),scope='training-randomness evidence conditional on the fixed evaluation corpus')

def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid p-values')
    order=np.argsort(p);adjusted=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])
    result=np.empty_like(p);result[order]=np.minimum(adjusted,1.)
    return result.tolist()

def ranked_ap_template(labels,scores):
    order=np.argsort(-np.asarray(scores),kind='stable')
    ordered=np.asarray(scores)[order]
    ends=np.r_[np.flatnonzero(np.diff(ordered)),len(order)-1]
    return order,np.asarray(labels,dtype=bool)[order],ends

def ranked_weighted_ap(template,weights):
    order,truth,ends=template
    weight=np.asarray(weights,dtype=float)[order]
    tp=np.cumsum(weight*truth);total=np.cumsum(weight)
    if not len(tp) or tp[-1]==0:return 0.
    precision=np.divide(tp[ends],total[ends],out=np.zeros(len(ends)),where=total[ends]>0)
    increments=np.diff(np.r_[0.,tp[ends]])
    return float(np.dot(increments,precision)/tp[-1])

def paired_seed_group_bootstrap(labels,probs_a,probs_b,group_index,supported_classes,*,repetitions=10000,seed=99173):
    labels=np.asarray(labels,dtype=bool);a=np.asarray(probs_a,dtype=float);b=np.asarray(probs_b,dtype=float)
    group_index=np.asarray(group_index);classes=list(supported_classes)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=labels.shape or len(group_index)!=len(labels):raise ValueError('Unaligned seed/clip/group arrays')
    if not classes or repetitions<1 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid bootstrap inputs')
    groups,inverse=np.unique(group_index,return_inverse=True);rng=np.random.default_rng(seed)
    templates_a=[[ranked_ap_template(labels[:,c],a[s,:,c]) for c in classes] for s in range(len(a))]
    templates_b=[[ranked_ap_template(labels[:,c],b[s,:,c]) for c in classes] for s in range(len(a))]
    def difference(s,weights):
        return float(np.mean([ranked_weighted_ap(t,weights) for t in templates_a[s]])-
            np.mean([ranked_weighted_ap(t,weights) for t in templates_b[s]]))
    differences=[];missing=0
    for _ in range(repetitions):
        selected_seeds=rng.integers(0,len(a),len(a))
        counts=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))
        weights=counts[inverse]
        missing+=any(np.sum(labels[:,c]*weights)==0 for c in classes)
        seed_counts=np.bincount(selected_seeds,minlength=len(a))
        differences.append(sum(seed_counts[s]*difference(s,weights) for s in np.flatnonzero(seed_counts))/len(a))
    return dict(lower=float(np.quantile(differences,.025)),upper=float(np.quantile(differences,.975)),
        confidence=.95,repetitions=repetitions,seed=seed,statistical_groups=len(groups),training_seeds=len(a),
        bootstrap_draws_missing_a_positive_class=missing,
        policy='paired seed and group resampling; fixed class set; zero AP for a bootstrap class with zero weighted positives',
        caveat='few recording/site-day groups and rare targets limit generalization; intervals do not create new independent sites')
