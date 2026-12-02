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
            raise FileNotFoundError(f"Training profile missing: {path}; use an explicit legacy profile only for historical replay")
        else:profile=json.loads(path.read_text(encoding="utf-8"))
    if profile["labels"]!=CONTRACT["labels"] or set(profile["feature_dirs"])!={"LogMel","PCEN","MFCC"}:
        raise ValueError("Training profile must preserve the eight-class label order and declared frontends")
    if profile.get("manifest"):
        path=ROOT/profile["manifest"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=profile["manifest_sha256"]:
            raise ValueError("Active training manifest changed")
    if profile.get("pcen_mode")=="recording_stateful":
        if Path(profile["feature_dirs"]["PCEN"]).name!="PCENStateful":
            raise ValueError("Stateful PCEN profile points at a reset cache")
        for role in ("db3v","ssw"):
            if "PCENStateful" not in Path(profile["external_dirs"]["PCEN"][role]).parts:
                raise ValueError("Stateful PCEN external cache mismatch")
    return profile


def feature_dir(feature,profile=None):
    profile=load_profile() if profile is None else profile
    path=Path(profile["feature_dirs"][feature])
    return path if path.is_absolute() else ROOT/path


def dataset_dirs(feature, profile=None):
    """Resolve source and external data as one versioned experimental cohort."""
    profile = load_profile() if profile is None else (load_profile(profile) if not isinstance(profile, dict) else profile)
    data = ROOT / "src/dataset_processing/output"
    if profile.get("external_dirs"):
        external = profile["external_dirs"][feature]
        return {"xeno": feature_dir(feature, profile),
                **{key: ROOT / external[key] for key in ("db3v", "ssw")}}
    from birdset_test_protocol import canonical_dataset_dir
    return dict(xeno=feature_dir(feature, profile),
                db3v=data/f"{feature}_DB3V_external_split_20shot_8class",
                ssw=canonical_dataset_dir(data,feature))


def frontend_runtime(profile=None):
    """Metadata only; normalization belongs to the fitted model, never this profile."""
    profile = load_profile() if profile is None else profile
    return dict(dataset_id=profile["dataset_id"],
                pcen_mode=profile.get("pcen_mode", "per_window_reset"),
                pcen_context=profile.get("pcen_context", "reset each 1-second window"))
