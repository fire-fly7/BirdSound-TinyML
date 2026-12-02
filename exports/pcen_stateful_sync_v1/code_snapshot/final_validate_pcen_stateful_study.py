"""Final paired-study evidence and stateful model input contracts."""
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from int8_inference import FeatureInputSpec,StrictInt8Predictor
from compare_pcen_stateful import DATA,STUDY,FEATURES,OLD,FUSION

def main():
    if (STUDY/".train.lock").exists() or (STUDY/".evaluate.lock").exists():raise ValueError("Experiment still running")
    summary=read(STUDY/"evidence_summary.json");sync=read(DATA/"validation_summary.json")
    training=read(STUDY/"training_protocol.json");evaluation=read(STUDY/"evaluation_protocol.json")
    if summary["status"]!="complete" or summary["completed"]!=10:raise ValueError("Incomplete evaluation")
    if evaluation["synchronization_sha256"]!=digest(DATA/"validation_summary.json"):raise ValueError("Synchronization identity changed")
    if evaluation["training_protocol_sha256"]!=digest(STUDY/"training_protocol.json"):raise ValueError("Training identity changed")
    for name,sha in sync["files"].items():
        if digest(DATA/name)!=sha:raise ValueError("Synchronized data changed: "+name)
    for name,sha in training["source_hashes"].items():
        if digest(DATA/name)!=sha:raise ValueError("Source data changed: "+name)
    for name,sha in summary["source_report_sha256"].items():
        if digest(ROOT/name)!=sha:raise ValueError("Result changed: "+name)
    checks=[];contracts=[]
    controls={"LogMelReset":OLD/"runs/LogMel","PCENReset":OLD/"runs/PCEN","FusionReset":FUSION/"runs/pcen_input_42"}
    for name in ("LogMelReset","PCENReset","FusionReset","PCENStateful","FusionStateful"):
        folder=STUDY/"evaluation"/name;fp=read(folder/"FP32.json");q=read(folder/"INT8.json")
        source=Path(fp["model_folder"]);info=read(source/"training.json")
        if digest(source/"model.h5")!=evaluation["model_sha256"][name]:raise ValueError("Checkpoint changed")
        expected=max(info["history"]["val_recording_macro_f1"])
        difference=abs(expected-fp["source"]["recording_level"]["macro_f1"])
        if difference>1e-8:raise ValueError("Best source checkpoint not reproduced")
        target=folder/"model.int8.tflite" if name in FEATURES else source/"model.int8.tflite"
        if digest(target)!=q["int8"]["tflite_sha256"]:raise ValueError("INT8 changed")
        channels=2 if "Fusion" in name else 1
        predictor=StrictInt8Predictor(target,FeatureInputSpec(name,(32,40),channel_dimension=channels,class_count=8),batch_size=1,num_threads=1)
        if not predictor.interface["strict_int8"]:raise ValueError("Hybrid graph")
        for r in (fp,q):
            if r["source"]["recording_level"]["samples"]!=424:raise ValueError("Changed source validation unit")
            if r["db3v"]["pooled"]["source_recording_level"]["samples"]!=970:raise ValueError("Changed DB3V evaluation unit")
            if r["ssw"]["globally_singleton_clip_level"]["samples"]!=sync["ssw_test_identity"]["globally_singleton_clips"]:
                raise ValueError("Changed SSW singleton partition")
        if name in controls:
            old=read(controls[name]/"FP32.json")
            old_source=old["source"] if "source" in old else old["xeno"]
            if abs(old_source["recording_level"]["macro_f1"]-fp["source"]["recording_level"]["macro_f1"])>1e-8:
                raise ValueError("Historical source control no longer reproduced")
        else:
            spec=read(DATA/"source_provenance.json")["feature_specs"]
            contracts.append(dict(model=name,features=FEATURES[name],feature_specs={f:spec[f] for f in FEATURES[name]},
                float_input_shape=[1,32,40,channels],normalization=info["normalization"],
                pcen_state_scope="same original recording; reset on recording change or unknown gap",
                override_base_contract_fields={"pcen.reset":"recording_scoped_continuous_history"},
                model_sha256=info["model_sha256"],tflite_path=str(target.relative_to(ROOT)),tflite_sha256=q["int8"]["tflite_sha256"],
                integer_input_interface=q["int8"]["input"],firmware_validation="not performed"))
        checks.append(dict(model=name,best_checkpoint_macro_f1_difference=difference,strict_int8=True,
            model_sha256=fp["model_sha256"],tflite_sha256=q["int8"]["tflite_sha256"]))
    write(STUDY/"input_contracts.json",dict(labels=sync["labels"],models=contracts))
    write(STUDY/"validation_summary.json",dict(status="passed",evaluations=10,models=5,newly_trained_models=2,
        synchronized_data_hashes_rechecked=True,canonical_test_partition_unchanged=True,models_verified=checks,
        evaluation_protocol_sha256=digest(STUDY/"evaluation_protocol.json"),report_sha256=digest(ROOT/"docs/PCEN_STATEFUL_PERFORMANCE.md")))
    print("Validated 10 reports, 5 integer models, unchanged canonical samples and source checkpoints")

if __name__=="__main__":main()
