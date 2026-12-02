"""Versioned nine-class experiment pipeline. No stage starts training implicitly."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys
import tempfile

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.deployment_contract import CONTRACT, CONTRACT_SHA256, FEATURE_SHAPES
from feature_frontends import resolve as resolve_feature, resolved as resolved_features, extract as extract_features


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def project_path(value):
    path = Path(value.replace(chr(92), "/"))
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path):
    config = read(path)
    if (config["labels"] != [*CONTRACT["labels"], "Other"]
            or config["task"] != "single_label_softmax"):
        raise ValueError("Nine-class task requires the eight original target labels followed by Other")
    if config["selection"] != "validation_source_recording_macro_f1":
        raise ValueError("Only source validation recording Macro-F1 selects checkpoints")
    if (min(config[k] for k in ("epochs", "batch_size", "patience", "calibration_windows")) < 1
            or not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"])):
        raise ValueError("Positive budgets and unique seeds are required")
    for recipe in config["recipes"].values():
        if recipe["architecture"] not in ("ds_cnn", "cnn", "mlp_bn", "staged_fusion"):
            raise ValueError("Unsupported model recipe")
        specifications = [resolve_feature(config, f) for f in recipe["features"]]
        shapes = {tuple(s["shape"]) for s in specifications}
        if not recipe["features"] or len(shapes) != 1:
            raise ValueError("Fused features must have matching shapes")
        if any(s["kind"] == "MFCC" for s in specifications) and any(s["kind"] != "MFCC" for s in specifications):
            raise ValueError("Cepstral and Mel axes cannot share pixel-wise input fusion")
        if recipe["architecture"] == "staged_fusion":
            if len(specifications) != 2 or recipe.get("fusion_stage") not in ("input", "block1", "block2", "embedding", "decision"):
                raise ValueError("Declare two feature channels and a valid fusion stage")
    return config


def initialize(config):
    """Import existing target source groups and leave Other candidates for human annotation."""
    destination = project_path(config["annotation_manifest"])
    if destination.exists():
        raise ValueError(f"Annotation file already exists: {destination}")
    source = read(project_path(config["source_manifest"]))
    test_ids = set()
    if config.get("source_validation_test_split", False):
        from sklearn.model_selection import StratifiedGroupKFold
        validation = source["validation"]
        splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
        _, test_indices = next(splitter.split(np.zeros(len(validation)),
            [r["label"] for r in validation], [r["session_key"] for r in validation]))
        test_ids = {str(validation[i]["recording_id"]) for i in test_indices}
    rows = []
    for split in ("train", "validation"):
        for item in source[split]:
            rows.append(dict(sample_id=f"XC{item['recording_id']}",
                             path=item["path"].replace(chr(92), "/"), source="Xeno-canto",
                             recording_id=str(item["recording_id"]), session_id=item["session_key"],
                             split="test" if str(item["recording_id"]) in test_ids else split, label=item["species"],
                             slice_indices=item["selected_slice_indices"],
                             annotation="source_focal_label", source_annotation=item.get("annotation","source_focal_label"),verified_absent_targets=[],
                             reviewed_slice_indices=[], reviewer=""))
    candidates = ROOT / "exports/meeting_20261028_shift/other_preflight.json"
    if candidates.exists():
        for entry in read(candidates)["candidates"]:
            for path in sorted((ROOT / "src/row_dataset/row_bird_dataset_A" / entry["species"]).glob("*.wav")):
                rows.append(dict(sample_id=f"candidate_{path.stem}", path=str(path.relative_to(ROOT)),
                                 source="Xeno-canto", recording_id=path.stem.removeprefix("XC"),
                                 session_id="", split="unassigned", label="Other", slice_indices=[],
                                 annotation="pending", verified_absent_targets=[],
                                 reviewed_slice_indices=[], reviewer=""))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return dict(annotation_file=str(destination), imported_records=len(rows),
                other_candidates=sum(r["label"] == "Other" for r in rows))


def audit(config):
    path = project_path(config["annotation_manifest"])
    if not path.exists():
        return dict(ready=False, errors=["Annotation manifest missing; run init first"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors, groups, identities, audio_hashes, counts = [], {}, set(), {}, {}
    used_windows = set()
    targets = set(config["labels"][:-1])
    for row in rows:
        previous_errors = len(errors)
        identity = row.get("sample_id", "")
        if not identity or identity in identities:
            errors.append(f"Duplicate or empty sample_id: {identity}")
        identities.add(identity)
        split = row.get("split")
        label = row.get("label")
        if split not in ("train", "validation", "test") or label not in config["labels"]:
            errors.append(f"{identity}: assign a valid split and class")
            continue
        selected = row.get("slice_indices", [])
        if (not selected or any(type(i) is not int or i < 0 for i in selected)
                or len(set(selected)) != len(selected)):
            errors.append(f"{identity}: select distinct nonnegative one-second window indices")
            continue
        for name in ("recording_id", "session_id", "source"):
            if not row.get(name):
                errors.append(f"{identity}: missing {name}")
        if label == "Other" and (
            row.get("annotation") != "verified_target_absence"
            or set(row.get("verified_absent_targets", [])) != targets
            or set(row.get("reviewed_slice_indices", [])) != set(selected)
            or not row.get("reviewer", "").strip()
        ):
            errors.append(f"{identity}: Other requires review of all selected windows for all eight targets")
        if label == "Other" and config.get("require_review_evidence", False):
            evidence = row.get("review_evidence", {})
            evidence_path = project_path(evidence.get("path", ""))
            if not evidence_path.is_file() or digest(evidence_path) != evidence.get("sha256"):
                errors.append(f"{identity}: missing or changed Other review evidence")
        if label != "Other" and row.get("annotation") not in ("source_focal_label", "reviewed_target"):
            errors.append(f"{identity}: target annotation missing")
        audio = project_path(row["path"])
        if not audio.is_file():
            errors.append(f"{identity}: audio missing")
            continue
        fingerprint = digest(audio)
        if label == "Other" and config.get("require_review_evidence", False):
            problem = review_evidence_problem(row, config, fingerprint)
            if problem:
                errors.append(f"{identity}: {problem}")
        for second in selected:
            window = (fingerprint, second)
            if window in used_windows:
                errors.append(f"{identity}: duplicate audio window")
            used_windows.add(window)
        audio_hashes[str(audio)] = fingerprint
        for key in (f"recording:{row.get('source')}:{row.get('recording_id')}",
                    f"session:{row.get('session_id')}", f"audio:{fingerprint}"):
            if key in groups and groups[key] != split:
                errors.append(f"{identity}: cross-split source/session/audio duplicate")
            groups[key] = split
        if len(errors) == previous_errors:
            counts.setdefault(split, {}).setdefault(label, dict(windows=0, recordings=0))
            counts[split][label]["windows"] += len(selected)
            counts[split][label]["recordings"] += 1
    for split in config.get("required_splits", ("train", "validation")):
        missing = set(config["labels"]) - set(counts.get(split, {}))
        if missing:
            errors.append(f"{split}: classes without verified usable windows: {sorted(missing)}")
    warnings = []
    for split, labels in counts.items():
        n = labels.get("Other", {}).get("recordings", 0)
        if 0 < n < 10:
            warnings.append(f"{split}: only {n} verified Other recordings; readiness is not evidence of sufficient coverage")
    return dict(ready=not errors, errors=errors, warnings=warnings, counts=counts, records=len(rows),
                manifest_sha256=digest(path), audio_sha256=audio_hashes)


def review_evidence_problem(row, config, audio_sha):
    try:
        evidence = row["review_evidence"]
        decisions_path = project_path(evidence["path"])
        pack_path = project_path(evidence["pack"])
        if digest(decisions_path) != evidence["sha256"] or digest(pack_path) != evidence["pack_sha256"]:
            return "review evidence changed"
        decisions, pack = read(decisions_path), read(pack_path)
        if (decisions["pack_sha256"] != evidence["pack_sha256"]
                or decisions["reviewer"] != row["reviewer"] or not decisions["reviewed_at"]
                or pack["labels"] != config["labels"][:-1]):
            return "review identity does not match annotation"
        approved = {d["window_id"]: d for d in decisions["decisions"]}
        windows = [w for w in pack["windows"] if project_path(w["path"]) == project_path(row["path"])
                   and w["second"] in row["slice_indices"]]
        if len(windows) != len(row["slice_indices"]):
            return "selected windows are not covered by the review pack"
        for window in windows:
            decision = approved[window["window_id"]]
            if (decision["decision"] != "absent"
                    or set(decision["verified_absent_targets"]) != set(config["labels"][:-1])
                    or window["original_sha256"] != audio_sha
                    or window["session_id"] != row["session_id"]
                    or window["proposed_split"] != row["split"]):
                return "human decisions do not verify the selected Other windows"
            for field in ("clip", "context"):
                if digest(pack_path.parent / window[field]) != window[field+"_sha256"]:
                    return "reviewed listening audio changed"
    except (OSError, ValueError, KeyError, TypeError):
        return "invalid human-review evidence"
    return None


def require_ready(config):
    result = audit(config)
    write(project_path(config["output"]) / "readiness.json", result)
    if not result["ready"]:
        raise ValueError(f"Data not ready: {len(result['errors'])} annotation/split issues; see readiness.json")
    return result


def prepare(config):
    import librosa
    readiness = require_ready(config)
    output = project_path(config["output"]) / "dataset"
    if output.exists():
        raise ValueError("Prepared dataset already exists; use a new protocol version")
    rows = [json.loads(line) for line in project_path(config["annotation_manifest"]).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    features = sorted({f for recipe in config["recipes"].values() for f in recipe["features"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed extraction leaves no apparently completed dataset directory.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)
        sample_manifest = {}
        for split in ("train", "validation", "test"):
            selected = [r for r in rows if r["split"] == split]
            if not selected:
                continue
            windows, labels, indices, samples = [], [], [], []
            stateful={f:[] for f in features if resolve_feature(config,f)["kind"]=="PCENStateful"}
            for index, row in enumerate(selected):
                waveform, _ = librosa.load(project_path(row["path"]), sr=16000, mono=True)
                if stateful:
                    from feature_frontends import extract_recording
                    for feature in stateful:
                        stateful[feature].append(extract_recording(waveform,resolve_feature(config,feature),
                            row["slice_indices"],recording_id=str(row["recording_id"])))
                for second in row["slice_indices"]:
                    clip = waveform[second * 16000:(second + 1) * 16000]
                    if len(clip) != 16000:
                        raise ValueError(f"{row['sample_id']}: window {second} exceeds full seconds")
                    windows.append(clip)
                    labels.append(config["labels"].index(row["label"]))
                    indices.append(index)
                    samples.append(dict(sample_id=row["sample_id"], second=second,
                                        recording_id=row["recording_id"], source=row["source"],
                                        session_id=row["session_id"], label=labels[-1],
                                        annotation=row["annotation"]))
            pcm = np.stack(windows)
            for feature in features:
                blocks = stateful[feature] if feature in stateful else [extract_features(pcm[i:i + 128], resolve_feature(config, feature))
                          for i in range(0, len(pcm), 128)]
                np.save(staging / f"{split}_{feature}.npy", np.concatenate(blocks))
            np.save(staging / f"{split}_label.npy", np.array(labels, dtype=np.int64))
            np.save(staging / f"{split}_recording_index.npy", np.array(indices, dtype=np.int64))
            counts = np.bincount(indices)
            weights = len(indices) / (len(counts) * counts[np.asarray(indices)])
            np.save(staging / f"{split}_weight.npy", weights.astype(np.float32))
            sample_manifest[split] = samples
        manifest = dict(protocol_id=config["protocol_id"], labels=config["labels"], config=config,
                        feature_specs=resolved_features(config),
                        frontend_implementation_sha256=digest(Path(__file__).with_name("feature_frontends.py")),
                        frontend_dependency_sha256={"pcen_stateful.py":digest(Path(__file__).with_name("pcen_stateful.py"))},
                        readiness=readiness, frontend_sha256=CONTRACT_SHA256, samples=sample_manifest,
                        files={p.name: digest(p) for p in staging.glob("*.npy")})
        write(staging / "manifest.json", manifest)
        os.replace(staging, output)
    return dict(dataset=str(output), windows={k: len(v) for k, v in sample_manifest.items()})


def dataset(config):
    directory = project_path(config["output"]) / "dataset"
    manifest = read(directory / "manifest.json")
    if (manifest["config"] != config or manifest["frontend_sha256"] != CONTRACT_SHA256
            or manifest.get("feature_specs") != resolved_features(config)
            or manifest["readiness"]["manifest_sha256"] != digest(project_path(config["annotation_manifest"]))):
        raise ValueError("Prepared data/config/annotations changed; create a new protocol version")
    for path, expected in manifest["files"].items():
        if digest(directory / path) != expected:
            raise ValueError(f"Prepared array changed: {path}")
    return directory, manifest


def features(directory, split, recipe, normalization=None):
    arrays = [np.load(directory / f"{split}_{f}.npy", mmap_mode="r") for f in recipe["features"]]
    if normalization is None:
        normalization = [[float(np.mean(a, dtype=np.float64)), float(np.std(a, dtype=np.float64))]
                         if recipe["standardize"] else [0.0, 1.0] for a in arrays]
    if any(not np.isfinite(m) or not np.isfinite(s) or s <= 0 for m, s in normalization):
        raise ValueError("Nonpositive/nonfinite training feature standard deviation")
    values = [(a - m) / s for a, (m, s) in zip(arrays, normalization, strict=True)]
    return np.stack(values, axis=-1).astype(np.float32), normalization


def make_model(recipe, shape, classes):
    import tensorflow as tf
    from construct_model.DS_CNN_Model import create_model
    layers = tf.keras.layers
    if recipe["architecture"] == "staged_fusion":
        from staged_fusion import create_model as staged_model
        return staged_model(shape, classes, recipe["fusion_stage"])
    if recipe["architecture"] == "mlp_bn":
        return tf.keras.Sequential([layers.Input(shape), layers.Flatten(),
            layers.Dense(128, use_bias=False), layers.BatchNormalization(), layers.ReLU(),
            layers.Dropout(0.5), layers.Dense(classes, activation="softmax")])
    model = create_model(shape, classes)
    if recipe["architecture"] == "ds_cnn":
        return model

    def replace(layer):
        if isinstance(layer, layers.SeparableConv2D):
            return layers.Conv2D(layer.filters, layer.kernel_size, padding=layer.padding,
                                 activation=layer.activation)
        return type(layer).from_config(layer.get_config())

    return tf.keras.models.clone_model(model, clone_function=replace)


def predictions(model, x):
    return np.concatenate([np.asarray(model(x[i:i + 128], training=False))
                           for i in range(0, len(x), 128)])


def recording_metrics(labels, probabilities, index, names):
    from evaluate_db3v import classification_metrics
    from evaluate_int8_experiments import aggregate_recordings
    y, p = aggregate_recordings(labels, probabilities, index)
    result = classification_metrics(y, p, names)
    truth_other, predicted_other = y == len(names) - 1, p.argmax(axis=1) == len(names) - 1
    result.update(other_sources=int(truth_other.sum()), target_sources=int((~truth_other).sum()),
                  target_macro_f1=mean(result["per_class"][name]["f1"] for name in names[:-1]),
                  other_false_target_rate=float(np.mean(~predicted_other[truth_other])) if truth_other.any() else None,
                  target_rejected_as_other_rate=float(np.mean(predicted_other[~truth_other])) if (~truth_other).any() else None)
    return result


def jobs(config, recipe_name, seed):
    if recipe_name is not None and recipe_name not in config["recipes"]:
        raise ValueError("Unknown recipe")
    if seed is not None and seed not in config["seeds"]:
        raise ValueError("Undeclared seed")
    return [(name, recipe, s) for name, recipe in config["recipes"].items()
            if recipe_name is None or recipe_name == name for s in config["seeds"]
            if seed is None or seed == s]


def train(config, recipe_name, seed):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    directory, manifest = dataset(config)
    for name, recipe, seed in jobs(config, recipe_name, seed):
        dest = project_path(config["output"]) / "runs" / name / f"seed_{seed}"
        if (dest / "training.json").exists():
            verify_training(config, directory, dest, recipe, seed)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        x, normalization = features(directory, "train", recipe)
        xv, _ = features(directory, "validation", recipe, normalization)
        y, weights, yv, index = [np.load(directory / f"{file}.npy") for file in (
            "train_label", "train_weight", "validation_label", "validation_recording_index")]
        if config.get("class_balance", False):
            train_index = np.load(directory / "train_recording_index.npy")
            recording_labels = np.array([y[train_index == i][0] for i in np.unique(train_index)])
            class_counts = np.bincount(recording_labels, minlength=len(config["labels"]))
            if not np.all(class_counts):
                raise ValueError("Cannot balance missing classes")
            weights = weights * len(recording_labels)/(len(config["labels"])*class_counts[y])
        model = make_model(recipe, x.shape[1:], len(config["labels"]))

        class RecordingScore(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs["val_recording_macro_f1"] = recording_metrics(
                    yv, predictions(model, xv), index, config["labels"])["macro_f1"]

        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        data = tf.data.Dataset.from_tensor_slices((x, y, weights))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        data = data.shuffle(len(x), seed=seed).batch(config["batch_size"]).with_options(options)
        history = model.fit(data, epochs=config["epochs"], verbose=2, callbacks=[
            RecordingScore(), tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1",
                mode="max", patience=config["patience"], restore_best_weights=True)])
        model.save(dest / "model.h5", include_optimizer=False)
        from frontend_runtime import write_contract
        write_contract(dest/"model.h5",dict(revision=2,channels=recipe['features'],
            feature_specs=[resolve_feature(config,f) for f in recipe['features']],normalization=normalization,
            calibration_domain='model_input',firmware_status='requires frontend API v2 for stateful PCEN'))
        write(dest / "training.json", dict(protocol_id=config["protocol_id"], labels=config["labels"],
              dataset_manifest_sha256=digest(directory / "manifest.json"), recipe=recipe, seed=seed,
              normalization=normalization, parameters=model.count_params(), history=history.history,
              class_training_weight_totals={label:float(weights[y == i].sum()) for i, label in enumerate(config["labels"])},
              model_sha256=digest(dest / "model.h5"), implementation_sha256=digest(Path(__file__))))
    return dict(stage="train", completed=True)


def verify_training(config, directory, dest, recipe, seed):
    training = read(dest / "training.json")
    if (training["model_sha256"] != digest(dest / "model.h5")
            or training["dataset_manifest_sha256"] != digest(directory / "manifest.json")
            or training["recipe"] != recipe or training["seed"] != seed
            or training["labels"] != config["labels"]
            or training["protocol_id"] != config["protocol_id"]):
        raise ValueError("Model, recipe or dataset identity changed after training")
    return training


def evaluate(config, recipe_name, seed):
    import tensorflow as tf
    from int8_inference import FeatureInputSpec, StrictInt8Predictor, convert_strict_int8
    directory, manifest = dataset(config)
    for name, recipe, seed in jobs(config, recipe_name, seed):
        dest = project_path(config["output"]) / "runs" / name / f"seed_{seed}"
        training = verify_training(config, directory, dest, recipe, seed)
        x, _ = features(directory, "train", recipe, training["normalization"])
        shape = x.shape[1:]
        spec = FeatureInputSpec(name, shape[:2], channel_dimension=shape[2], class_count=len(config["labels"]))
        calibration = dest / "calibration.npy"
        selected = np.linspace(0, len(x) - 1, min(len(x), config["calibration_windows"]), dtype=np.int64)
        np.save(calibration, x[selected, ..., 0] if shape[2] == 1 else x[selected])
        for precision in ("FP32", "INT8"):
            report = dest / f"{precision}.json"
            if report.exists():
                saved = read(report)
                if saved["model_sha256"] != training["model_sha256"]:
                    raise ValueError("Evaluation belongs to a different model")
                if precision == "INT8" and saved["int8"]["tflite_sha256"] != digest(dest / "model.int8.tflite"):
                    raise ValueError("INT8 model changed after evaluation")
                continue
            int8 = None
            if precision == "FP32":
                model = tf.keras.models.load_model(dest / "model.h5", compile=False)
            else:
                try:
                    pending = dest / "model.pending.tflite"
                    int8 = convert_strict_int8(dest / "model.h5", pending, spec, [calibration],
                                              representative_samples=len(selected))
                    predictor = StrictInt8Predictor(pending, spec)
                    os.replace(pending, dest / "model.int8.tflite")
                    int8["tflite_path"] = str(dest / "model.int8.tflite")
                    int8["tflite_sha256"] = digest(dest / "model.int8.tflite")
                    int8["normalization"] = training["normalization"]
                    write(dest / "deployment_manifest.json", dict(
                        status="exported_not_board_validated", protocol_id=config["protocol_id"],
                        labels=config["labels"], input_shape=list(shape), normalization=training["normalization"],
                        frontend_sha256=CONTRACT_SHA256, model_sha256=int8["tflite_sha256"],
                        feature_specs={f: resolve_feature(config, f) for f in recipe["features"]},
                        strict_int8=int8))
                except (ValueError, RuntimeError, tf.errors.OpError) as exc:
                    write(dest / "INT8_failure.json", dict(error=str(exc), status="failed_strict_validation"))
                    continue
            results = {}
            for split in manifest["samples"]:
                if split == "train":
                    continue
                value, _ = features(directory, split, recipe, training["normalization"])
                p = predictions(model, value) if precision == "FP32" else predictor.predict(
                    value[..., 0] if shape[2] == 1 else value)[0]
                np.save(dest / f"{split}_{precision}_scores.npy", p)
                results[split] = recording_metrics(np.load(directory / f"{split}_label.npy"), p,
                    np.load(directory / f"{split}_recording_index.npy"), config["labels"])
                # Report each frozen external source separately; never select checkpoints here.
                if split == "test":
                    samples = manifest["samples"][split]
                    indices = np.load(directory / f"{split}_recording_index.npy")
                    labels = np.load(directory / f"{split}_label.npy")
                    for source in sorted({s["source"] for s in samples}):
                        mask = np.array([s["source"] == source for s in samples])
                        _, compact = np.unique(indices[mask], return_inverse=True)
                        results[f"test:{source}"] = recording_metrics(labels[mask], p[mask], compact, config["labels"])
            write(report, dict(protocol_id=config["protocol_id"], recipe=name, seed=seed,
                  precision=precision, model_sha256=training["model_sha256"], labels=config["labels"],
                  normalization=training["normalization"], calibration_indices=selected.tolist(),
                  external_role=config["external_role"],
                  test_role=config.get("test_role", "unspecified"),
                  dataset_manifest_sha256=digest(directory / "manifest.json"),
                  feature_specs={f: resolve_feature(config, f) for f in recipe["features"]},
                  int8=int8, splits=results))
    return dict(stage="evaluate", completed=True)


def report(config):
    rows = []
    for path in sorted((project_path(config["output"]) / "runs").glob("*/*/[FI]*.json")):
        if path.name not in ("FP32.json", "INT8.json"):
            continue
        payload = read(path)
        for split, metric in payload["splits"].items():
            rows.append(dict(recipe=payload["recipe"], seed=payload["seed"], precision=payload["precision"],
                split=split, classes=len(payload["labels"]), source_recordings=metric["samples"],
                macro_f1=metric["macro_f1"], target_macro_f1=metric["target_macro_f1"],
                accuracy=metric["accuracy"], balanced_accuracy=metric["balanced_accuracy"],
                other_precision=metric["per_class"]["Other"]["precision"] if metric["other_sources"] else None,
                other_recall=metric["per_class"]["Other"]["recall"] if metric["other_sources"] else None,
                other_f1=metric["per_class"]["Other"]["f1"] if metric["other_sources"] else None,
                other_false_target_rate=metric["other_false_target_rate"],
                target_rejected_as_other_rate=metric["target_rejected_as_other_rate"],
                model_sha256=payload["model_sha256"], report=str(path.resolve())))
            row = rows[-1]
            recipe = config["recipes"][payload["recipe"]]
            specifications = [resolve_feature(config, f) for f in recipe["features"]]
            training = read(path.parent / "training.json")
            row.update(feature_names="+".join(recipe["features"]),
                feature_kind="+".join(s["kind"] for s in specifications),
                time_frames=specifications[0]["shape"][0], feature_dimension=specifications[0]["shape"][1],
                channels=len(specifications), parameters=training["parameters"],
                int8_bytes=payload["int8"]["tflite_bytes"] if payload["int8"] else None)
    output = project_path(config["output"])
    summaries = []
    for key in sorted({(r["recipe"], r["precision"], r["split"]) for r in rows}):
        group = [r for r in rows if (r["recipe"], r["precision"], r["split"]) == key]
        values = [r["macro_f1"] for r in group]
        summaries.append(dict(recipe=key[0], precision=key[1], split=key[2],
            seeds=[r["seed"] for r in group], complete=len(group) == len(config["seeds"]),
            macro_f1_mean=mean(values), macro_f1_sample_std=stdev(values) if len(values) > 1 else None))
    write(output / "summary.json", summaries)
    if rows:
        with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write(output / "coverage.json", dict(protocol_id=config["protocol_id"], evaluation_rows=len(rows),
          expected_jobs=[dict(recipe=name, seed=s, training=(output / "runs" / name / f"seed_{s}" /
              "training.json").is_file(),
              fp32=(output / "runs" / name / f"seed_{s}" / "FP32.json").is_file(),
              int8=(output / "runs" / name / f"seed_{s}" / "INT8.json").is_file())
              for name, _, s in jobs(config, None, None)]))
    return dict(rows=len(rows), stage="report")


def plan(config):
    output = project_path(config["output"])
    rows = []
    for name, recipe in config["recipes"].items():
        specs = [resolve_feature(config, f) for f in recipe["features"]]
        rows.append(dict(recipe=name, architecture=recipe["architecture"],
            features=recipe["features"], input_shape=[*specs[0]["shape"], len(specs)],
            standardize=recipe["standardize"], classes=9, seeds=config["seeds"],
            feature_specs=specs))
    write(output / "experiment_plan.json", dict(protocol_id=config["protocol_id"], recipes=rows,
        jobs=len(rows)*len(config["seeds"]), stage_order=["audit", "prepare", "train", "evaluate", "report"]))
    return dict(recipes=len(rows), jobs=len(rows)*len(config["seeds"]), plan=str(output / "experiment_plan.json"))


def run(config, recipe_name, seed):
    require_ready(config)
    if (project_path(config["output"]) / "dataset").exists():
        dataset(config)
    else:
        prepare(config)
    train(config, recipe_name, seed)
    evaluate(config, recipe_name, seed)
    return report(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "plan", "audit", "prepare", "train", "evaluate", "report", "run"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/birdsound9_pcen_stateful_v2.json")
    parser.add_argument("--recipe")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    output = project_path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".pipeline.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError("Another pipeline stage is active; inspect .pipeline.lock before retrying")
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    try:
        if args.stage == "init":
            result = initialize(config)
        elif args.stage == "audit":
            result = audit(config)
            write(output / "readiness.json", result)
        elif args.stage in ("train", "evaluate", "run"):
            result = globals()[args.stage](config, args.recipe, args.seed)
        else:
            result = globals()[args.stage](config)
    finally:
        lock.unlink()
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if args.stage == "audit" and not result["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
