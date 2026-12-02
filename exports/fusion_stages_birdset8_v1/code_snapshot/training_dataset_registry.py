"""Resolve the active training cohort; historical data remain explicitly addressable."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shared.deployment_contract import CONTRACT
ACTIVE_PATH=ROOT/"configs/datasets/active_training.json"


def legacy_profile():
    return dict(dataset_id="xeno8_legacy",labels=CONTRACT["labels"],
        feature_dirs={f:f"src/dataset_processing/output/{f}_dataset_A_8class" for f in ("LogMel","PCEN","MFCC")},
        experiment_output="exports/fusion_stages_8class_v1")


def load_profile(value=None):
    if value is not None and str(value)=="legacy":
        profile=legacy_profile()
    else:
        path=ACTIVE_PATH if value is None or str(value)=="active" else Path(value)
        if not path.is_absolute():path=ROOT/path
        if not path.exists():
            if value is None:profile=legacy_profile()
            else:raise FileNotFoundError(f"Training profile missing: {path}")
        else:profile=json.loads(path.read_text(encoding="utf-8"))
    if profile["labels"]!=CONTRACT["labels"] or set(profile["feature_dirs"])!={"LogMel","PCEN","MFCC"}:
        raise ValueError("Training profile must preserve the eight-class label order and declared frontends")
    if profile.get("manifest"):
        path=ROOT/profile["manifest"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=profile["manifest_sha256"]:
            raise ValueError("Active training manifest changed")
    return profile


def feature_dir(feature,profile=None):
    profile=load_profile() if profile is None else profile
    path=Path(profile["feature_dirs"][feature])
    return path if path.is_absolute() else ROOT/path
