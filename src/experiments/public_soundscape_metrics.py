"""Frozen metrics for partial target coverage, multi-label soundscapes and annotation negatives."""
import numpy as np
from sklearn.metrics import average_precision_score,f1_score,roc_auc_score,confusion_matrix

def validate(labels,probabilities):
    labels=np.asarray(labels,dtype=bool);probabilities=np.asarray(probabilities,dtype=np.float64)
    if labels.ndim!=2 or labels.shape[1]!=8 or probabilities.shape!=labels.shape:
        raise ValueError('Expected aligned N x 8 labels and class probabilities')
    if not np.isfinite(probabilities).all() or np.any(probabilities<0) or np.any(probabilities>1.000001):
        raise ValueError('Invalid class probabilities')
    return labels,probabilities

def support_presence_threshold(labels,probabilities):
    labels,probabilities=validate(labels,probabilities)
    selected=probabilities.max(axis=1)[labels.any(axis=1)]
    if not len(selected):raise ValueError('No target-positive support clips for threshold calibration')
    return dict(threshold=float(np.quantile(selected,.05,method='lower')),positive_support_clips=len(selected),
        support_presence_recall=float(np.mean(selected>=np.quantile(selected,.05,method='lower'))),
        rule='support lower 5th percentile of maximum eight-class probability; reject strictly below threshold',
        class_recall_guaranteed=False)

def singleton_metrics(labels,probabilities,mask):
    if not np.any(mask):return dict(samples=0,macro_f1=None,supported_classes=[])
    truth=labels[mask].argmax(axis=1);pred=probabilities[mask].argmax(axis=1)
    supported=np.flatnonzero(np.bincount(truth,minlength=8)>0)
    return dict(samples=int(mask.sum()),macro_f1=float(f1_score(truth,pred,labels=supported,average='macro',zero_division=0)),
        supported_classes=supported.tolist(),confusion_matrix=confusion_matrix(truth,pred,labels=np.arange(8)).tolist())

def evaluate(labels,probabilities,globally_singleton,*,threshold=None,strata=None):
    labels,probabilities=validate(labels,probabilities)
    present=labels.any(axis=1);support=labels.sum(axis=0)
    classes=np.flatnonzero(support>0)
    ap={str(c):float(average_precision_score(labels[:,c],probabilities[:,c])) for c in classes}
    global_mask=np.asarray(globally_singleton,dtype=bool)
    if global_mask.shape!=(len(labels),) or np.any(global_mask&(labels.sum(axis=1)!=1)):
        raise ValueError('Globally-singleton mask contradicts target annotations')
    maximum=probabilities.max(axis=1);prediction=probabilities.argmax(axis=1)
    result=dict(samples=len(labels),positive_samples=int(present.sum()),negative_samples=int((~present).sum()),
        supported_classes=classes.tolist(),absent_classes=np.flatnonzero(support==0).tolist(),positive_clips_by_class=support.tolist(),
        supported_macro_ap=float(np.mean(list(ap.values()))) if ap else None,per_class_ap=ap,
        positive_top1_hit=float(np.mean(labels[np.flatnonzero(present),prediction[present]])) if present.any() else None,
        target_singleton=singleton_metrics(labels,probabilities,labels.sum(axis=1)==1),
        globally_singleton=singleton_metrics(labels,probabilities,global_mask),
        presence_auroc=float(roc_auc_score(present,maximum)) if present.any() and (~present).any() else None,
        presence_auprc=float(average_precision_score(present,maximum)) if present.any() else None)
    if threshold is not None:
        accepted=maximum>=float(threshold)
        operating=dict(threshold=float(threshold),test_presence_recall=float(accepted[present].mean()) if present.any() else None,
            test_false_positive_rate=float(accepted[~present].mean()) if (~present).any() else None,
            threshold_was_not_selected_on_test=True)
        if strata is not None:
            strata=np.asarray(strata)
            if len(strata)!=len(labels):raise ValueError('Strata order differs from predictions')
            operating['negative_strata']={}
            for name in ('non_target_birds','no_bird_annotation'):
                mask=(strata==name)&~present
                operating['negative_strata'][name]=dict(samples=int(mask.sum()),false_positive_rate=float(accepted[mask].mean()) if mask.any() else None)
        result['support_fixed_operating_point']=operating
    return result
