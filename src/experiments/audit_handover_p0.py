"""Record the verified eight-class research state without training or changing datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from birdset_test_protocol import validate_all_features

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/dataset_processing/output"
FEATURES = ("MFCC", "LogMel", "PCEN")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def model_signature(path):
    with h5py.File(path, "r") as model:
        configuration = json.loads(model.attrs["model_config"])
    layers = configuration["config"]["layers"]
    output = layers[-1]
    if output["class_name"] != "Dense":
        raise ValueError(f"Inspect nested model output manually: {path}")
    return dict(path=relative(path), bytes=path.stat().st_size,
                output_units=output["config"]["units"], activation=output["config"]["activation"])


def xeno_audit(feature, label_map):
    directory = DATA / f"{feature}_dataset_A_8class"
    manifest = load(directory / "split_manifest.json")
    if load(directory / "label_map.json") != label_map:
        raise ValueError(f"Label order differs: {directory}")
    partitions = {}
    for split in ("train", "validation"):
        items = manifest[split]
        labels, index = [np.load(directory / f"{split}_{suffix}.npy")
                         for suffix in ("label", "recording_index")]
        data = np.load(directory / f"{split}_data.npy", mmap_mode="r")
        expected = (32, 13 if feature == "MFCC" else 40)
        if (data.shape[1:] != expected or len(data) != len(labels) or len(data) != len(index)
                or sorted(set(index)) != list(range(len(items)))):
            raise ValueError(f"Feature and recording indices differ: {directory}, {split}")
        for i, item in enumerate(items):
            mask = index == i
            if (int(mask.sum()) != item["retained_slices"]
                    or not np.all(labels[mask] == item["label"])
                    or label_map[item["species"]] != item["label"]):
                raise ValueError(f"Recording label/count mismatch: {directory}, {split}, {i}")
        partitions[split] = dict(recordings=len(items), windows=len(data),
                                 feature_shape=list(expected),
                                 class_recordings=dict(Counter(item["species"] for item in items)))
    train_ids = {item["recording_id"] for item in manifest["train"]}
    val_ids = {item["recording_id"] for item in manifest["validation"]}
    train_sessions = {item["session_key"] for item in manifest["train"]}
    val_sessions = {item["session_key"] for item in manifest["validation"]}
    if train_ids & val_ids or train_sessions & val_sessions:
        raise ValueError(f"Source/session leakage in {feature}")
    if (len(train_ids), len(val_ids)) != (1920, 480):
        raise ValueError(f"Unexpected recording counts in {feature}")
    partitions["checks"] = dict(recording_id_overlap=0, session_overlap=0)
    return partitions, manifest, {relative(p): sha(p) for p in sorted(directory.iterdir())
                                  if p.suffix in (".json", ".npy")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-incomplete", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and ((output / "audit.json").exists() or not args.resume_incomplete):
        raise ValueError("Use a new directory for a new audit snapshot")
    output.mkdir(parents=True, exist_ok=args.resume_incomplete)
    contract_file = ROOT / "shared/deployment_contract.json"
    contract = load(contract_file)
    labels = contract["labels"]
    if len(labels) != 8 or len(set(labels)) != 8:
        raise ValueError("Expected the existing eight-class contract")
    label_map = dict(zip(labels, range(8)))
    xeno, fingerprints, reference = {}, {}, None
    for feature in FEATURES:
        audit, manifest, hashes = xeno_audit(feature, label_map)
        xeno[feature] = audit
        fingerprints.update(hashes)
        identity = {part: manifest[part] for part in ("train", "validation")}
        if reference is not None and identity != reference:
            raise ValueError("Xeno cross-feature recording/window identities differ")
        reference = identity

    db3v_file = output / "db3v_split_audit.json"
    subprocess.run([__import__("sys").executable, str(ROOT / "src/experiments/audit_db3v_source_split.py"),
                    "--output", str(db3v_file)], check=True, stdout=subprocess.DEVNULL)
    bird = validate_all_features(DATA)
    (output / "ssw_split_audit.json").write_text(json.dumps(bird, indent=2), encoding="utf-8")
    model_files = [p for root in (ROOT / "src/experiments", ROOT / "exports")
                   for p in root.rglob("*.h5")]
    signatures = [model_signature(p) for p in sorted(model_files)]
    if any(m["output_units"] != 8 or m["activation"] not in ("softmax", "sigmoid") for m in signatures):
        raise ValueError("Some saved model outputs differ from the current contract")
    with (output / "model_outputs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(signatures[0]))
        writer.writeheader()
        writer.writerows(signatures)

    paths = [
        ROOT / "exports/meeting_20261028_cnn_s42/results.csv",
        ROOT / "exports/meeting_20261028_mlp_bn_s42/results.csv",
        ROOT / "exports/meeting_20261028_mlp_diagnostic/results.csv",
        ROOT / "exports/channel_fusion_8class_v1/results.csv",
        ROOT / "exports/pcen_temporal_fusion_v1/results.csv",
        ROOT / "exports/external_baselines_8class_v1/tdnn_bn/results.csv",
    ]
    runs = []
    for p in paths:
        with p.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                folder = p.parent / f"LogMel_{row['arm']}_{row['seed']}"
                if (folder / "model.h5").is_file():
                    row["checkpoint_sha256"] = sha(folder / "model.h5")
                runs.append(dict(source=relative(p), **row))
    for p in paths:
        fingerprints[relative(p)] = sha(p)
    code = [ROOT / "shared/deployment_contract.py",
            ROOT / "src/experiments/construct_model/DS_CNN_Model.py",
            ROOT / "src/experiments/int8_inference.py",
            ROOT / "src/experiments/evaluate_int8_experiments.py",
            ROOT / "src/experiments/evaluate_birdset_ssw.py",
            ROOT / "src/experiments/evaluate_db3v.py",
            ROOT / "src/experiments/run_meeting_20261028.py",
            ROOT / "src/experiments/run_channel_fusion.py",
            ROOT / "src/experiments/run_temporal_pcen.py",
            ROOT / "src/experiments/run_tdnn_baseline.py",
            ROOT / "src/experiments/evaluate_birdset_xcl_baseline.py", Path(__file__)]
    fingerprints.update({relative(p): sha(p) for p in code})
    report = dict(snapshot_date="2026-11-13", repository=dict(path=str(ROOT), branch=git("branch", "--show-current"),
                  head=git("rev-parse", "HEAD"), remotes=git("remote", "-v"),
                  status=git("status", "--short")),
                  labels=label_map, models=dict(inspected=len(signatures), output_units=[8],
                  activations=dict(Counter(m["activation"] for m in signatures))),
                  xeno=xeno, db3v=load(db3v_file), ssw=bird["sample_specification"], results=runs,
                  other_candidate_status=load(ROOT / "exports/meeting_20261028_shift/other_preflight.json"),
                  source_fingerprints=fingerprints, deployment_contract_sha256=sha(contract_file),
                  firmware_repository="not present among sibling directories; remote checkout not verified")
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(models_inspected=len(signatures), xeno=xeno["LogMel"],
                          db3v_checks=report["db3v"]["checks"], ssw=report["ssw"]), ensure_ascii=True))


if __name__ == "__main__":
    main()
