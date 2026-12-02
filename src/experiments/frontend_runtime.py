"""Bind feature state and fitted input normalization to each new model."""
import hashlib
import json
from pathlib import Path
import numpy as np
from feature_frontends import resolve

def contract(dirs, channels, normalization=None):
    specs=[]
    for feature in channels:
        base="LogMel" if feature=="DeltaLogMel" else feature
        folder=Path(dirs[base]["xeno"])
        # The new profile explicitly selects a versioned, recording-aware cache.
        manifest_path=folder/'split_manifest.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
        stateful=folder.name=='PCENStateful' or str(manifest.get('feature_type','')).casefold()=='pcenstateful'
        kind="PCENStateful" if feature=="PCEN" and stateful else feature
        specs.append(resolve({},kind))
    norm=normalization if normalization is not None else [[0.,1.] for _ in channels]
    if len(norm)!=len(channels) or not np.isfinite(norm).all() or any(s<=0 for _,s in norm):
        raise ValueError("One finite training normalization is required per channel")
    return dict(revision=2,channels=list(channels),feature_specs=specs,normalization=norm,
        normalization_scope="external to model; fitted on training only or explicit identity",
        calibration_domain="model_input",pcen_boundary="source/SSW original recording; DB3V physical 8-second file",
        stft_policy="legacy window-local 32 frames; carry PCEN IIR state only",
        firmware_status="requires frontend API v2 implementation and hardware validation" if any(s['kind']=='PCENStateful' for s in specs) else "legacy frontend semantics")

def write_contract(model_path, runtime):
    model_path=Path(model_path)
    runtime=dict(runtime,model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())
    path=model_path.with_suffix('.frontend.json')
    path.write_text(json.dumps(runtime,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return runtime

def load_contract(model_path):
    path=Path(model_path).with_suffix('.frontend.json')
    if not path.exists():return None
    value=json.loads(path.read_text(encoding='utf-8'))
    if value['model_sha256']!=hashlib.sha256(Path(model_path).read_bytes()).hexdigest():
        raise ValueError('Frontend contract belongs to a different checkpoint')
    return value
