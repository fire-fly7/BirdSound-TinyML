"""Close fusion evidence: frozen arrays, checkpoints, INT8 graphs, exports and timing."""
import csv
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from run_channel_fusion import dataset_dirs,audit_inputs
from int8_inference import FeatureInputSpec,StrictInt8Predictor

def main():
    folder=ROOT/"exports/fusion_stages_birdset8_v1"
    baseline=ROOT/"exports/birdset_focal8_v1_performance_v1"
    if (folder/".run.lock").exists():raise ValueError("Training still running")
    progress=read(folder/"progress.json");summary=read(folder/"evidence_summary.json")
    if progress["status"]!="complete" or summary["status"]!="complete" or summary["completed"]!=30:
        raise ValueError("Incomplete fusion evaluation")
    protocol=read(folder/"protocol.json")
    dirs={f:dataset_dirs(f) for f in ("LogMel","PCEN")}
    for f,path in protocol["training_directories"].items():dirs[f]["xeno"]=Path(path)
    if audit_inputs(dirs,protocol["labels"])!=protocol["dataset_sha256"]:raise ValueError("Dataset changed during experiment")
    for name,expected in protocol["source_implementation_sha256"].items():
        if digest(Path(__file__).with_name(name))!=expected:raise ValueError("Training implementation changed")
    norms={f:read(baseline/"runs"/f/"training.json")["normalization"] for f in ("LogMel","PCEN","DeltaLogMel")}
    spec=FeatureInputSpec("fusion_stages",(32,40),channel_dimension=2,class_count=8)
    checks=[]
    for pair in protocol["pairs"]:
        expected=[norms["LogMel"],norms[{"pcen":"PCEN","delta":"DeltaLogMel","duplicate":"LogMel"}[pair]]]
        for stage in protocol["stages"]:
            dest=folder/"runs"/f"{pair}_{stage}_{protocol['seed']}"
            training=read(dest/"training.json");fp=read(dest/"FP32.json");q=read(dest/"INT8.json")
            np.testing.assert_allclose(training["normalization"],expected,rtol=1e-12,atol=1e-12)
            model_sha=digest(dest/"model.h5")
            if any(r["model_sha256"]!=model_sha or r["protocol_sha256"]!=digest(folder/"protocol.json") for r in (fp,q)):
                raise ValueError("Model/report identity mismatch")
            best=max(training["history"]["val_recording_macro_f1"])
            error=abs(best-fp["xeno"]["recording_level"]["macro_f1"])
            if error>1e-8:raise ValueError("Restored model differs from best source checkpoint")
            if digest(dest/"model.int8.tflite")!=q["int8"]["tflite_sha256"]:raise ValueError("INT8 model changed")
            predictor=StrictInt8Predictor(dest/"model.int8.tflite",spec,batch_size=1,num_threads=1)
            if not predictor.interface["strict_int8"]:raise ValueError("Non-integer graph")
            timing=read(dest/"host_latency.json")
            if timing["identity"]["model_sha256"]!=model_sha or timing["identity"]["protocol_sha256"]!=digest(folder/"protocol.json"):
                raise ValueError("Timing changed")
            for precision in ("FP32","INT8"):
                values=timing["timings"][precision]
                if not (np.isfinite(list(values.values())).all() and 0<values["median_ms"]<=values["p95_ms"]):
                    raise ValueError("Invalid timing")
            checks.append(dict(pair=pair,stage=stage,best_checkpoint_f1_difference=error,strict_int8=True,
                model_sha256=model_sha,tflite_sha256=q["int8"]["tflite_sha256"]))
    with (folder/"benchmark_with_baselines.csv").open(encoding="utf-8",newline="") as stream:rows=list(csv.DictReader(stream))
    with (folder/"per_class_benchmark.csv").open(encoding="utf-8",newline="") as stream:classes=list(csv.DictReader(stream))
    if len(rows)!=38 or len(classes)!=912:raise ValueError("Export coverage mismatch")
    if {r["training_dataset_id"] for r in rows+classes}!={protocol["training_dataset_id"]}:raise ValueError("Mixed training versions")
    spotcheck=read(folder/"feature_cache_spotcheck.json")
    if spotcheck["status"]!="passed" or len(spotcheck["rows"])!=24:raise ValueError("Source cache spot check incomplete")
    diagnostic=read(folder/"input_quantization_diagnostics.json")
    if diagnostic["status"]!="complete" or diagnostic["rows"]!=180:raise ValueError("Input quantization diagnostic incomplete")
    contracts=read(folder/"fusion_input_contracts.json")
    if len(contracts["models"])!=15:raise ValueError("Missing input contracts")
    write(folder/"validation_summary.json",dict(status="passed",fusion_reports=30,baseline_reports=8,
        strict_int8_graphs_revalidated=15,benchmark_rows=len(rows),per_class_rows=len(classes),
        dataset_hashes_revalidated=True,normalization_matches_baselines=True,timed_models=15,models=checks,
        source_cache_spot_checks=24,input_quantization_diagnostic_rows=180,
        protocol_sha256=digest(folder/"protocol.json"),report_sha256=digest(ROOT/"docs/BIRDSET_FUSION_RESULTS.md")))
    print("Validated 30 fusion reports, 15 INT8 graphs, 38 benchmark rows, 912 class rows")

if __name__=="__main__":main()
