"""Bounded eight-class source-development pilot; no external or nine-class claims."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import tensorflow as tf
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_pipeline import digest, read, write, recording_metrics
from construct_model.DS_CNN_Model import create_model
from shared.deployment_contract import CONTRACT, CONTRACT_SHA256

DATA = ROOT / "src/dataset_processing/output"
FEATURES = ("LogMel", "PCEN", "MFCC", "DeltaLogMel", "MedianLogMel")
PAIRS = ("PCEN", "MFCC", "DeltaLogMel", "MedianLogMel", "LogMelDuplicate")


@tf.keras.utils.register_keras_serializable(package="BirdFusion")
class FeatureGate(tf.keras.layers.Layer):
    def __init__(self, mode="dynamic", **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.projection = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros")

    def call(self, context):
        value = context if self.mode == "dynamic" else tf.zeros_like(context)
        logits = self.projection(value)
        if self.mode == "uniform":
            logits = logits * 0
        return tf.nn.softmax(logits, axis=-1)

    def get_config(self):
        return dict(super().get_config(), mode=self.mode)


@tf.keras.utils.register_keras_serializable(package="BirdFusion")
class WeightedConcat(tf.keras.layers.Layer):
    def call(self, inputs):
        left, right, gates = inputs
        return tf.concat((left * gates[:, :1], right * gates[:, 1:]), axis=-1)


def make_models(width, mode, bn_momentum=.99):
    inputs = [tf.keras.Input((32, w, 1), name=f"feature_{i}") for i, w in enumerate((40, width))]
    embeddings = []
    for i, (value, w) in enumerate(zip(inputs, (40, width))):
        base = create_model((32, w, 1), 8)
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.momentum = bn_momentum
        # Stop at GAP, before classifier; independent encoders align unlike feature axes.
        encoder = tf.keras.Model(base.inputs, base.layers[-4].output, name=f"encoder_{i}")
        embeddings.append(encoder(value))
    context = tf.keras.layers.Concatenate()(embeddings)
    gates = FeatureGate(mode, name="feature_gate")(context)
    combined = WeightedConcat()([*embeddings, gates])
    value = tf.keras.Input((256,))
    hidden = tf.keras.layers.Dense(128, activation="relu")(value)
    hidden = tf.keras.layers.Dropout(.5)(hidden)
    head = tf.keras.Model(value, tf.keras.layers.Dense(8, activation="softmax")(hidden), name="head")
    output = head(combined)
    return tf.keras.Model(inputs, output), tf.keras.Model(inputs, [output, gates, *embeddings]), head


def derived(logmel):
    # Axis 1 is time. Symmetric width-five derivative and full-window median are noncausal.
    delta = savgol_filter(logmel, 5, 2, deriv=1, axis=1, mode="nearest")
    median = logmel - np.median(logmel, axis=1, keepdims=True)
    return dict(DeltaLogMel=delta.astype(np.float32), MedianLogMel=median.astype(np.float32))


def select(labels, index, records_per_class, windows_per_recording, seed):
    rng, chosen = np.random.default_rng(seed), []
    for label in range(8):
        sources = np.unique(index[labels == label])
        if len(sources) < records_per_class:
            raise ValueError("Insufficient source recordings for declared pilot")
        for source in sorted(rng.choice(sources, records_per_class, replace=False)):
            positions = np.flatnonzero(index == source)
            chosen.extend(positions[:windows_per_recording])
    selected = np.array(sorted(chosen), dtype=np.int64)
    _, compact = np.unique(index[selected], return_inverse=True)
    return selected, compact


def prepare(output, train_count, val_count, windows, seed, epochs, pairs=PAIRS, bn_momentum=.99, dataset_profile=None):
    from training_dataset_registry import load_profile,feature_dir
    profile=load_profile(dataset_profile)
    destination = output / "dataset"
    if destination.exists():
        raise ValueError("Pilot dataset exists; use its frozen protocol or a new output directory")
    original = feature_dir("LogMel",profile)
    manifest = read(original / "split_manifest.json")
    hashes, selected_meta = {}, {}
    for feature in ("LogMel", "PCEN", "MFCC"):
        directory = feature_dir(feature,profile)
        other = read(directory / "split_manifest.json")
        for split in ("train", "validation"):
            if other[split] != manifest[split]:
                raise ValueError(f"Unaligned source/window identities for {feature}")
        hashes[str((directory / "split_manifest.json").relative_to(ROOT))] = digest(directory / "split_manifest.json")
    train_sessions = {r["session_key"] for r in manifest["train"]}
    val_sessions = {r["session_key"] for r in manifest["validation"]}
    if train_sessions & val_sessions:
        raise ValueError("Source session leakage")
    destination.mkdir(parents=True)
    normalization = {}
    for split, prefix, count in (("train", "train", train_count), ("validation", "validation", val_count)):
        y = np.load(original / f"{prefix}_label.npy")
        idx = np.load(original / f"{prefix}_recording_index.npy")
        selected, compact = select(y, idx, count, windows, seed)
        arrays = {}
        for feature in ("LogMel", "PCEN", "MFCC"):
            directory = feature_dir(feature,profile)
            for kind, expected in (("label", y), ("recording_index", idx)):
                np.testing.assert_array_equal(np.load(directory / f"{prefix}_{kind}.npy"), expected)
            path = directory / f"{prefix}_data.npy"
            hashes[str(path.relative_to(ROOT))] = digest(path)
            arrays[feature] = np.asarray(np.load(path, mmap_mode="r")[selected])
        arrays.update(derived(arrays["LogMel"]))
        for feature, value in arrays.items():
            if split == "train":
                normalization[feature] = [float(value.mean(dtype=np.float64)), float(value.std(dtype=np.float64))]
            m, s = normalization[feature]
            if not np.isfinite(value).all() or not np.isfinite(s) or s <= 0:
                raise ValueError("Invalid feature statistics")
            np.save(destination / f"{split}_{feature}.npy", ((value-m)/s).astype(np.float32)[..., None])
        np.save(destination / f"{split}_label.npy", y[selected])
        np.save(destination / f"{split}_index.npy", compact)
        selected_meta[split] = dict(array_indices=selected.tolist(), original_recording_indices=idx[selected].tolist(),
                                    windows=len(selected), recordings=int(compact.max()+1))
    protocol = dict(dataset_profile=profile,status="exploratory_eight_class_source_subset_not_nine_class",
        labels=CONTRACT["labels"], seed=seed, epochs=epochs, features=list(FEATURES), pairs=list(pairs),
        bn_momentum=bn_momentum, patience=min(8, max(3, epochs//3)),
        normalization=normalization, selection=selected_meta, source_sha256=hashes,
        frontend_sha256=CONTRACT_SHA256, implementation_sha256=digest(Path(__file__)),
        prepared_sha256={p.name: digest(p) for p in destination.glob("*.npy")},
        gate_modes=["uniform", "global", "dynamic"], external_evaluated=False,
        caveats=["Pilot budget cannot establish final ranking", "Embedding fusion changes backbone budget",
                 "MFCC axis is cepstral: no raw pixel-wise mixing with Mel", "All new results are FP32 only"])
    write(output / "protocol.json", protocol)
    (output / "implementation_snapshot.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    return protocol


def encode(probe, left, right):
    blocks = [probe([left[i:i+64], right[i:i+64]], training=False) for i in range(0, len(left), 64)]
    return [np.concatenate([np.asarray(b[j]) for b in blocks]) for j in range(4)]


def predict_head(head, h1, h2, gates):
    return np.asarray(head(np.concatenate((h1*gates[:, :1], h2*gates[:, 1:]), axis=-1), training=False))


def shuffle_recording_gates(gates, index, rng):
    groups = np.unique(index)
    means = np.stack([gates[index == group].mean(axis=0) for group in groups])
    return means[rng.permutation(len(groups))][index]


def analyze(probe, head, left, right, train_left, train_right, y, index):
    p, gates, h1, h2 = encode(probe, left, right)
    names = CONTRACT["labels"]
    # Eight-class metric helper only: no Other rates from the nine-class helper.
    def score(prob):
        result = recording_metrics(y, prob, index, names)
        for key in ("other_sources", "target_sources", "other_false_target_rate", "target_rejected_as_other_rate", "target_macro_f1"):
            result.pop(key)
        return result
    results = dict(clean=score(p))
    train_gates = encode(probe, train_left, train_right)[1].mean(axis=0)
    for label, replacement in (("uniform", np.full_like(gates, .5)),
                               ("train_mean", np.broadcast_to(train_gates, gates.shape)),
                               ("left_only", np.tile([1., 0.], (len(gates), 1))),
                               ("right_only", np.tile([0., 1.], (len(gates), 1)))):
        results[label] = score(predict_head(head, h1, h2, replacement))
    rng = np.random.default_rng(20261113)
    # Shuffle cluster-average gates, and separately control the removal of within-record variation.
    mean_record = np.stack([gates[index == i].mean(axis=0) for i in np.unique(index)])[index]
    results["recording_mean"] = score(predict_head(head, h1, h2, mean_record))
    shuffled = [score(predict_head(head, h1, h2, shuffle_recording_gates(gates, index, rng)))["macro_f1"]
                for _ in range(20)]
    perturbations = {}
    for side in (0, 1):
        for strength in (.5, 1.0):
            arrays = [left.copy(), right.copy()]
            arrays[side] += rng.normal(0, strength, arrays[side].shape).astype(np.float32)
            changed, new_gates, a, b = encode(probe, *arrays)
            perturbations[f"feature_noise_{side}_{strength}"] = dict(
                live=score(changed), clean_gates_frozen=score(predict_head(head, a, b, gates)),
                branch_weight_change=float((new_gates[:, side]-gates[:, side]).mean()))
    return dict(metrics=results, gate_mean=gates.mean(axis=0).tolist(), gate_std=gates.std(axis=0).tolist(),
        gate_entropy=float(np.mean(-np.sum(gates*np.log(np.maximum(gates, 1e-8)), axis=1))),
        shuffled_macro_f1=shuffled, perturbations=perturbations,
        interpretation="Feature-space perturbations are not waveform noise or causal explanations",
        scores=p, gates=gates)


def run(output):
    protocol = read(output / "protocol.json")
    if protocol["implementation_sha256"] != digest(Path(__file__)):
        raise ValueError("Implementation changed; prepare a new pilot protocol")
    directory = output / "dataset"
    for name, expected in protocol["prepared_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError("Prepared pilot data changed")
    seed, epochs = protocol["seed"], protocol["epochs"]
    arrays = {split: {f: np.load(directory / f"{split}_{f}.npy") for f in FEATURES}
              for split in ("train", "validation")}
    y = {s: np.load(directory / f"{s}_label.npy") for s in arrays}
    index = {s: np.load(directory / f"{s}_index.npy") for s in arrays}
    rows = []
    for feature in protocol["pairs"]:
        right = "LogMel" if feature == "LogMelDuplicate" else feature
        for mode in ("uniform", "global", "dynamic"):
            dest = output / "runs" / f"LogMel_{feature}_{mode}"
            report = dest / "results.json"
            if report.exists():
                payload = read(report)
                if payload["model_sha256"] != digest(dest / "model.keras"):
                    raise ValueError("Pilot checkpoint changed")
            else:
                dest.mkdir(parents=True, exist_ok=True)
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model, probe, head = make_models(arrays["train"][right].shape[2], mode, protocol.get("bn_momentum", .99))
                model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
                xl, xr = arrays["train"]["LogMel"], arrays["train"][right]
                vl, vr = arrays["validation"]["LogMel"], arrays["validation"][right]
                weights = 1 / np.bincount(index["train"])[index["train"]]
                weights *= len(weights) / weights.sum()
                data = tf.data.Dataset.from_tensor_slices(((xl, xr), y["train"], weights.astype(np.float32)))
                options = tf.data.Options()
                options.threading.private_threadpool_size = 2
                data = data.shuffle(len(xl), seed=seed).batch(32).with_options(options)
                class Validation(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, epoch, logs=None):
                        p = encode(probe, vl, vr)[0]
                        logs["val_recording_macro_f1"] = recording_metrics(y["validation"], p, index["validation"], CONTRACT["labels"])["macro_f1"]
                start = perf_counter()
                history = model.fit(data, epochs=epochs, verbose=2, callbacks=[Validation(),
                    tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1", mode="max",
                                                     patience=protocol.get("patience", 3), restore_best_weights=True)])
                training_seconds = perf_counter()-start
                result = analyze(probe, head, vl, vr, xl, xr, y["validation"], index["validation"])
                for key in ("scores", "gates"):
                    np.save(dest / f"validation_{key}.npy", result.pop(key))
                model.save(dest / "model.keras")
                payload = dict(feature=feature, mode=mode, precision="FP32", seed=seed,
                    parameters=model.count_params(), model_sha256=digest(dest / "model.keras"),
                    protocol_sha256=digest(output / "protocol.json"), training_seconds=training_seconds,
                    history=history.history, **result)
                write(report, payload)
            rows.append(dict(feature=feature, mode=mode, parameters=payload["parameters"],
                validation_macro_f1=payload["metrics"]["clean"]["macro_f1"],
                train_mean_gate_macro_f1=payload["metrics"]["train_mean"]["macro_f1"],
                recording_mean_gate_macro_f1=payload["metrics"]["recording_mean"]["macro_f1"],
                shuffled_gate_macro_f1_mean=float(np.mean(payload["shuffled_macro_f1"])),
                gate_std_left=payload["gate_std"][0], gate_entropy=payload["gate_entropy"]))
            with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile", default=None)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-recordings", type=int, default=12)
    parser.add_argument("--validation-recordings", type=int, default=6)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    parser.add_argument("--bn-momentum", type=float, default=.99)
    args = parser.parse_args()
    if min(args.epochs, args.train_recordings, args.validation_recordings, args.windows) < 1:
        raise ValueError("Pilot budgets must be positive")
    if not 0 <= args.bn_momentum < 1 or len(set(args.pairs)) != len(args.pairs):
        raise ValueError("Invalid BN momentum or duplicate pair")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    from training_dataset_registry import load_profile
    profile=load_profile(args.dataset_profile)
    output = (args.output or ROOT/"exports"/(profile["dataset_id"]+"_dynamic_fusion")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".run.lock"
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    try:
        if args.stage == "prepare":
            result = prepare(output, args.train_recordings, args.validation_recordings, args.windows,
                             args.seed, args.epochs, args.pairs, args.bn_momentum,args.dataset_profile)
            print(json.dumps({k: {f: v[f] for f in ("recordings", "windows")} for k, v in result["selection"].items()}))
        else:
            run(output)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
