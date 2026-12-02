"""Validate prepared BirdSet arrays and a real DS-CNN forward pass before activation."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/experiments"))
from Tranin import load_data,validate_data
from construct_model.DS_CNN_Model import create_model
from research_pipeline import read,write,digest

def main():
    folder=ROOT/"src/dataset_processing/output/BirdSet_focal8_v1"
    manifest=read(folder/"manifest.json")
    for name,expected in manifest["files"].items():
        assert digest(folder/name)==expected,name
    results={}
    for feature in ("LogMel","PCEN","MFCC"):
        data=load_data(folder/feature);validate_data(*data)
        x,y,w,xv,yv,idx,mapping=data
        totals=np.bincount(y,weights=w,minlength=8)
        assert np.allclose(totals,totals[0],rtol=1e-5)
        source_idx=np.load(folder/feature/"train_recording_index.npy")
        source_totals=np.bincount(source_idx,weights=w)
        for label in range(8):
            class_sources=np.unique(source_idx[y==label])
            assert np.allclose(source_totals[class_sources],source_totals[class_sources[0]],rtol=1e-5)
        model=create_model((*x.shape[1:],1),8)
        prediction=model(x[:4,...,None],training=False).numpy()
        assert prediction.shape==(4,8) and np.isfinite(prediction).all()
        assert np.allclose(prediction.sum(axis=1),1,atol=1e-5)
        results[feature]={"train_shape":list(x.shape),"validation_shape":list(xv.shape),
            "class_weight_totals":totals.tolist(),"forward_pass":"passed"}
    from run_channel_fusion import dataset_dirs,audit_inputs
    dirs={f:dataset_dirs(f) for f in ("LogMel","PCEN")}
    for f in dirs:dirs[f]["xeno"]=folder/f
    audit_inputs(dirs,manifest["classes"])
    result={"dataset_id":manifest["dataset_id"],"manifest_sha256":digest(folder/"manifest.json"),
        "status":"passed","features":results,"paired_external_input_audit":"passed",
        "performance_benchmark":"not run"}
    write(ROOT/"outputs/birdset_focal_validation.json",result)
    print(json.dumps(result))

if __name__=="__main__":main()
