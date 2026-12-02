"""Evaluate existing zero-shot models on the audited common DB3V test.

No fitting, calibration, model conversion or policy selection is performed.
Existing reports are never overwritten. Resumable reports require matching
model and dataset hashes, runtime, and protocol identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf
from evaluate_db3v import (classification_metrics, load_region,
                          recording_probabilities, source_recording_probabilities)
from int8_inference import FeatureInputSpec, StrictInt8Predictor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/dataset_processing/output"
EXP = ROOT / "src/experiments"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(item: dict) -> tuple:
    # Feature manifests spell separators / leading src differently.
    name = str(item["path"]).replace("\\", "/").split("/")[-1]
    return int(item["region"]), str(item["source_recording_id"]), name, int(item["label"]), int(item["slices"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", nargs="+", choices=["MFCC", "LogMel", "PCEN"], default=["LogMel", "MFCC", "PCEN"])
    parser.add_argument("--output-dir", type=Path, default=EXP / "Standardized_8class_v1/baselines")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--chain-id", help="Re-evaluate one existing, preselected DB3V adaptation chain instead of a zero-shot model")
    args = parser.parse_args()
    selected = None
    if args.chain_id:
        with (EXP / "DB3V_strict_INT8_quantization_8class/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            matches = [r for r in csv.DictReader(stream) if r["chain_id"] == args.chain_id]
        if len(matches) != 1:
            parser.error("chain-id must name exactly one existing preselected DB3V chain")
        selected = matches[0]
        args.features = [selected["feature"]]
    if args.batch_size < 1 or args.bootstrap < 100:
        parser.error("batch size must be positive; bootstrap must be >=100")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    manifests = {}
    for feature in ("MFCC", "LogMel", "PCEN"):
        folder = DATA / f"{feature}_DB3V_external_split_20shot_8class"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        support = json.loads((folder / "support_manifest.json").read_text(encoding="utf-8"))
        keys = [identity(x) for x in manifest]
        sources = {x[1] for x in keys}
        support_sources = {str(x["source_recording_id"]) for x in support}
        assert len(keys) == len(set(keys)) == 7660
        assert len(sources) == 970 and not sources.intersection(support_sources)
        if manifests:
            assert keys == next(iter(manifests.values()))
        manifests[feature] = keys
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for feature in args.features:
        folder = DATA / f"{feature}_DB3V_external_split_20shot_8class"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        label_map = json.loads((folder / "label_map.json").read_text(encoding="utf-8"))
        sidecar = EXP / f"Feature_comparison_8class/{feature}/DS_CNN_Model.labels.json"
        assert json.loads(sidecar.read_text(encoding="utf-8")) == label_map
        names = [name for name, _ in sorted(label_map.items(), key=lambda x: x[1])]
        spec = FeatureInputSpec.for_feature(feature)
        identity_sha = hashlib.sha256(json.dumps(manifests[feature], separators=(",", ":")).encode()).hexdigest()
        data_hashes = {p.name: sha(p) for p in [folder / "manifest.json", folder / "label_map.json", folder / "support_manifest.json", *[folder / f"region_{r}_{kind}.npy" for r in (1, 2, 3) for kind in ("data", "label")]]}
        for precision in ("FP32", "INT8"):
            path = (EXP / f"Feature_comparison_8class/{feature}/DS_CNN_Model.h5" if precision == "FP32" else
                    EXP / f"ZeroShot_strict_INT8_quantization_8class/models/zero_shot_{feature.lower()}/DS_CNN_Model.int8.tflite")
            if selected:
                path = (EXP / f"DB3V_fewshot_ablation_multiseed_8class/{feature}/{selected['requested_shots']}shot/{selected['policy']}/seed_{selected['seed']}/DS_CNN_Model.h5" if precision == "FP32" else
                        EXP / f"DB3V_strict_INT8_quantization_8class/models/{args.chain_id}/DS_CNN_Model.int8.tflite")
            provenance = {"protocol_id": "standardized_8class_v1", "scope": "db3v_common_source_grouped_20shot_heldout",
                          "feature": feature, "precision": precision, "model_path": path.relative_to(ROOT).as_posix(),
                          "model_sha256": sha(path), "sample_identity_sha256": identity_sha,
                          "dataset_hashes": data_hashes, "tensorflow_version": tf.__version__, "batch_size": args.batch_size,
                          "bootstrap_replicates": args.bootstrap, "bootstrap_seed": 20261023,
                          "runtime": "Keras CPU training=False" if precision == "FP32" else "TFLite CPU default kernels (not board BUILTIN_REF parity)"}
            if selected:
                provenance["adaptation"] = {k: selected[k] for k in ("chain_id", "requested_shots", "policy", "seed")}
            out = args.output_dir / f"{args.chain_id or feature}_{precision}.json"
            if out.exists():
                cached = json.loads(out.read_text(encoding="utf-8"))
                if cached["provenance"] != provenance:
                    raise ValueError(f"Existing result provenance differs: {out}; use a new output directory")
                if not out.with_suffix(".source_predictions.csv").exists():
                    raise ValueError(f"Incomplete cached result (missing predictions): {out}")
                print(f"Reusing verified {feature} {precision}", flush=True)
                continue
            print(f"Running {feature} {precision} on 61,280 windows", flush=True)
            model = tf.keras.models.load_model(path, compile=False) if precision == "FP32" else StrictInt8Predictor(path, spec, batch_size=args.batch_size, num_threads=4)
            all_y, all_p, all_ids, regions = [], [], [], {}
            for region in (1, 2, 3):
                x, y = load_region(folder, region, 8, spec.feature_shape)
                if precision == "FP32":
                    probs = np.concatenate([np.asarray(model(np.asarray(x[i:i+args.batch_size])[..., None], training=False)) for i in range(0, len(x), args.batch_size)])
                else:
                    probs, _ = model.predict(x)
                cy, cp = recording_probabilities(y, probs)
                sy, sp, ids = source_recording_probabilities(cy, cp, [m for m in manifest if int(m["region"]) == region])
                regions[str(region)] = {"windows": len(y), "blocks": len(cy), "source_recordings": len(sy), "metrics": classification_metrics(sy, sp, names)}
                all_y.extend(sy.tolist()); all_p.extend(sp.tolist()); all_ids.extend(ids)
                print(f"  region {region}: {len(sy)} independent sources", flush=True)
            y, p = np.asarray(all_y), np.asarray(all_p)
            assert len(y) == len(set(all_ids)) == 970
            metrics = classification_metrics(y, p, names)
            pred = p.argmax(axis=1)
            rng = np.random.default_rng(20261023)
            strata = [np.flatnonzero(y == k) for k in range(8)]
            assert all(len(s) for s in strata)
            f1s = []
            for _ in range(args.bootstrap):
                idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
                cm = np.bincount(y[idx] * 8 + pred[idx], minlength=64).reshape(8, 8)
                den = cm.sum(axis=0) + cm.sum(axis=1)
                f1s.append(float(np.divide(2 * np.diag(cm), den, out=np.zeros(8), where=den != 0).mean()))
            report = {"provenance": provenance, "evaluation_only_no_training": True, "status": "completed_desktop_inference",
                      "sample_counts": {"source_recordings": 970, "blocks_8s": 7660, "windows_1s": 61280},
                      "regions": regions, "source_recording_metrics": metrics,
                      "macro_f1_source_stratified_bootstrap_ci95": np.quantile(f1s, [.025, .975]).tolist(),
                      "ci_scope": "Conditional on fixed model and this test; source-level class-stratified resampling. Not seed/support/region uncertainty."}
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            with out.with_suffix(".source_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source_id", "label", *[f"p{k}" for k in range(8)]])
                writer.writerows([[sid, int(label), *score] for sid, label, score in zip(all_ids, y, p.tolist())])
            print(f"Completed {feature} {precision}: F1={metrics['macro_f1']:.6f}", flush=True)
            del model
            tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
