"""Paired source-only DS-CNN input fusion with FP32 and strict INT8 evaluation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from run_meeting_20261028 import (
    DATA, ROOT, FeatureInputSpec, StrictInt8Predictor, aggregate_recordings,
    canonical_dataset_dir, classification_metrics, convert_strict_int8, ds_cnn,
    evaluate_birdset, evaluate_db3v, evaluate_xeno, np, sha, tf, write_json,
)
from birdset_test_protocol import audit_dataset
from evaluate_int8_experiments import add_inference_stats, load_json

ARMS = {
    "logmel": ("LogMel",),
    "pcen": ("PCEN",),
    "logmel_duplicate": ("LogMel", "LogMel"),
    "logmel_pcen": ("LogMel", "PCEN"),
}
METRICS = ("xeno_macro_f1", "db3v_macro_f1", "ssw_top1", "ssw_singleton_macro_f1")
FILES = {
    "xeno": ("train_data.npy", "validation_data.npy", "train_label.npy",
             "validation_label.npy", "train_recording_index.npy",
             "validation_recording_index.npy", "train_sample_weight.npy",
             "split_manifest.json"),
    "db3v": (*(f"region_{r}_{kind}.npy" for r in (1, 2, 3) for kind in ("data", "label")),
             "manifest.json", "split_manifest.json"),
    "ssw": ("test_data.npy", "test_clip_index.npy", "test_clip_multilabel.npy", "manifest.json"),
}


def dataset_dirs(feature, profile=None):
    from training_dataset_registry import dataset_dirs as resolve_dirs
    return resolve_dirs(feature, profile)


def sample_metadata(value):
    if isinstance(value, list):
        return [sample_metadata(item) for item in value]
    result = {key: item for key, item in value.items() if key != "feature_type"}
    if "path" in result:
        result["path"] = result["path"].replace(chr(92), "/").removeprefix("src/")
    return result


def audit_inputs(dirs, labels):
    hashes = {}
    for dataset, names in FILES.items():
        left, right = (dirs[feature][dataset] for feature in ("LogMel", "PCEN"))
        hashes[dataset] = {}
        for directory in (left, right):
            if load_json(directory / "label_map.json") != dict(zip(labels, range(len(labels)))):
                raise ValueError(f"Incorrect class order: {directory}")
        for name in (*names, "label_map.json"):
            a, b = left / name, right / name
            if name.endswith("_data.npy"):
                x, y = (np.load(path, mmap_mode="r") for path in (a, b))
                spec = FeatureInputSpec.for_feature("LogMel")
                spec.validate_array(x, a)
                spec.validate_array(y, b)
                if x.shape != y.shape or not len(x) or not (np.isfinite(x).all() and np.isfinite(y).all()):
                    raise ValueError(f"Invalid paired feature arrays: {a}, {b}")
            elif name.endswith(".json"):
                if sample_metadata(load_json(a)) != sample_metadata(load_json(b)):
                    raise ValueError(f"Different manifest or sample order: {a}, {b}")
            else:
                np.testing.assert_array_equal(np.load(a), np.load(b), err_msg=name)
            hashes[dataset][name] = {"LogMel": sha(a), "PCEN": sha(b)}
    bird = [audit_dataset(dirs[f]["ssw"]) for f in ("LogMel", "PCEN")]
    if bird[0]["sample_identity_sha256"] != bird[1]["sample_identity_sha256"]:
        raise ValueError("BirdSet identities differ")
    return hashes


def channels_for(dirs, dataset, name, channels):
    return [np.load(dirs[feature][dataset] / name, mmap_mode="r") for feature in channels]


def combine(arrays):
    return arrays[0] if len(arrays) == 1 else np.stack(arrays, axis=-1)


class Fp32Predictor:
    def __init__(self, model, spec):
        self.model = model
        self.spec = spec

    def predict(self, features):
        start = perf_counter()
        inputs = features.reshape(-1, *self.spec.tensor_shape)
        scores = np.concatenate([
            np.asarray(self.model(inputs[i:i + 128], training=False))
            for i in range(0, len(features), 128)
        ])
        return scores, dict(samples=len(features), values=int(features.size), clipped_low=0,
                            clipped_high=0, inference_seconds=perf_counter() - start)


class PairedPredictor:
    """Feed aligned features in bounded batches while reusing the existing dataset metrics."""

    def __init__(self, predictor, dirs, dataset, channels):
        self.predictor = predictor
        self.dirs = dirs
        self.dataset = dataset
        self.channels = channels
        self.quantization = {}

    def predict(self, reference):
        name = Path(reference.filename).name
        arrays = channels_for(self.dirs, self.dataset, name, self.channels)
        scores, stats = [], []
        channel_stats = [
            dict(feature=feature, values=0, clipped_low=0, clipped_high=0,
                 squared_error=0.0, squared_signal=0.0)
            for feature in self.channels
        ]
        for start in range(0, len(reference), 1024):
            stop = start + 1024
            chunks = [array[start:stop] for array in arrays]
            prediction, timing = self.predictor.predict(combine(chunks))
            scores.append(prediction)
            stats.append(timing)
            if isinstance(self.predictor, StrictInt8Predictor):
                scale = np.float32(self.predictor.input_scale)
                zero = self.predictor.input_zero_point
                for values, summary in zip(chunks, channel_stats, strict=True):
                    codes = np.rint(values / scale) + zero
                    errors = (np.clip(codes, -128, 127) - zero) * scale - values
                    summary["values"] += values.size
                    summary["clipped_low"] += int(np.count_nonzero(codes < -128))
                    summary["clipped_high"] += int(np.count_nonzero(codes > 127))
                    summary["squared_error"] += float(np.sum(errors ** 2, dtype=np.float64))
                    summary["squared_signal"] += float(np.sum(values ** 2, dtype=np.float64))
        if isinstance(self.predictor, StrictInt8Predictor):
            self.quantization[name] = channel_stats
        return np.concatenate(scores), add_inference_stats(stats)


def train(dest, dirs, channels, spec, labels, seed, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    xeno = dirs["LogMel"]["xeno"]
    x, xv = (combine(channels_for(dirs, "xeno", name, channels))
             for name in ("train_data.npy", "validation_data.npy"))
    y, weights, yv, index = [np.load(xeno / name) for name in (
        "train_label.npy", "train_sample_weight.npy", "validation_label.npy",
        "validation_recording_index.npy")]
    model = ds_cnn(spec.tensor_shape, len(labels))
    predictor = Fp32Predictor(model, spec)

    class RecordingScore(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            probabilities, _ = predictor.predict(xv)
            targets, scores = aggregate_recordings(yv, probabilities, index)
            logs["val_recording_macro_f1"] = classification_metrics(targets, scores, labels)["macro_f1"]

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    dataset = tf.data.Dataset.from_tensor_slices((x.reshape(-1, *spec.tensor_shape), y, weights))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    dataset = dataset.shuffle(len(x), seed=seed).batch(32).with_options(options)
    history = model.fit(dataset, epochs=epochs, verbose=2, callbacks=[
        RecordingScore(), tf.keras.callbacks.EarlyStopping(
            monitor="val_recording_macro_f1", mode="max", patience=8, restore_best_weights=True),
    ])
    checkpoint = dest / "model.h5"
    model.save(checkpoint)
    write_json(dest / "training.json", dict(parameters=model.count_params(), history=history.history,
                                           fp32_sha256=sha(checkpoint)))


def evaluate(dest, dirs, channels, spec, labels, arm, seed, precision):
    training = load_json(dest / "training.json")
    checkpoint = dest / "model.h5"
    if training["fp32_sha256"] != sha(checkpoint):
        raise ValueError(f"Checkpoint changed: {checkpoint}")
    metadata = None
    if precision == "INT8":
        from frontend_runtime import contract,write_contract
        write_contract(checkpoint,contract(dirs,channels))
        train_file = dirs[channels[0]]["xeno"] / "train_data.npy"
        if len(channels) > 1:
            arrays = channels_for(dirs, "xeno", "train_data.npy", channels)
            indices = np.linspace(0, len(arrays[0]) - 1, 256, dtype=np.int64)
            train_file = dest.parent / f"{arm}_calibration.npy"
            if not train_file.exists():
                np.save(train_file, combine([array[indices] for array in arrays]))
        tflite = dest / "model.int8.tflite"
        metadata = convert_strict_int8(checkpoint, tflite, spec, [train_file])
        metadata["tflite_sha256"] = sha(tflite)
        predictor = StrictInt8Predictor(tflite, spec)
    else:
        predictor = Fp32Predictor(tf.keras.models.load_model(checkpoint, compile=False), spec)
    wrappers = {key: PairedPredictor(predictor, dirs, key, channels) for key in FILES}
    source = dirs["LogMel"]
    xeno = evaluate_xeno(wrappers["xeno"], source["xeno"], labels)
    db = evaluate_db3v(wrappers["db3v"], source["db3v"], labels, (32, 40))
    ssw = evaluate_birdset(wrappers["ssw"], source["ssw"], labels)
    if db["pooled"]["source_recordings"] != 970 or db["pooled"]["recordings"] != 7660:
        raise ValueError("Unexpected DB3V common partition")
    row = dict(arm=arm, seed=seed, precision=precision, parameters=training["parameters"],
               network_macs=1_282_848 + (len(channels) - 1) * 328_320,
               int8_bytes=metadata["tflite_bytes"] if metadata else None,
               xeno_macro_f1=xeno["recording_level"]["macro_f1"],
               db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],
               ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
               ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"])
    write_json(dest / f"{precision}.json", dict(summary=row, xeno=xeno, db3v=db, ssw=ssw,
               input_quantization={k: p.quantization for k, p in wrappers.items()}, int8=metadata,
               fp32_sha256=training["fp32_sha256"]))
    print(row, flush=True)
    return row


def summarize(output, rows):
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keyed = {(r["arm"], r["seed"], r["precision"]): r for r in rows}
    groups, deltas = [], []
    for arm in ARMS:
        for precision in ("FP32", "INT8"):
            group = [r for r in rows if r["arm"] == arm and r["precision"] == precision]
            if not group:
                continue
            groups.append(dict(arm=arm, precision=precision, seeds=len(group), metrics={
                m: dict(mean=mean(r[m] for r in group),
                        sd=stdev(r[m] for r in group) if len(group) > 1 else None) for m in METRICS
            }))
            reference = keyed.get((arm, group[0]["seed"], "FP32"))
            for baseline, base_precision in (
                [(b, precision) for b in ARMS if b != arm] if arm == "logmel_pcen" else []
            ) + ([(arm, "FP32")] if precision == "INT8" and reference else []):
                pairs = [(r, keyed[baseline, r["seed"], base_precision]) for r in group
                         if (baseline, r["seed"], base_precision) in keyed]
                if pairs:
                    values = {m: [100 * (r[m] - b[m]) for r, b in pairs] for m in METRICS}
                    deltas.append(dict(arm=arm, precision=precision, baseline=baseline,
                                       baseline_precision=base_precision,
                                       seeds=[r["seed"] for r, _ in pairs], metrics_pp={
                                           m: dict(mean=mean(v), sd=stdev(v) if len(v) > 1 else None)
                                           for m, v in values.items()
                                       }))
    write_json(output / "summary.json", dict(groups=groups, paired_deltas=deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, help="Process only this member of the declared seed set")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Positive epochs/threads and unique seeds required")
    if args.seed is not None and args.seed not in args.seeds:
        parser.error("--seed must be in --seeds")
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    labels = load_json(ROOT / "shared/deployment_contract.json")["labels"]
    dirs = {feature: dataset_dirs(feature, args.dataset_profile) for feature in ("LogMel", "PCEN")}
    print("Checking paired input identities and hashing source artifacts", flush=True)
    protocol = dict(protocol="channel_fusion_8class_v1", arms=ARMS, seeds=args.seeds,
                    dataset_profile=__import__('training_dataset_registry').load_profile(args.dataset_profile),
                    epochs=args.epochs, labels=labels, tensorflow=tf.__version__,
                    batch=32, patience=8, selection="Xeno recording macro-F1",
                    calibration="256 evenly spaced Xeno training windows only",
                    external="DB3V and SSW common query only; no adaptation",
                    data=audit_inputs(dirs, labels),
                    scripts={name: sha(Path(__file__).with_name(name)) for name in (
                        Path(__file__).name, "int8_inference.py", "evaluate_int8_experiments.py",
                        "evaluate_db3v.py", "birdset_test_protocol.py")},
                    backbone_sha256=sha(Path(__file__).parent / "construct_model/DS_CNN_Model.py"))
    protocol = {**protocol, "arms": {arm: list(channels) for arm, channels in ARMS.items()}}
    path = output / "protocol.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Protocol or inputs changed; use a fresh output directory")
    if not path.exists():
        write_json(path, protocol)

    for seed in args.seeds if args.seed is None else [args.seed]:
        for arm, channels in ARMS.items():
            spec = FeatureInputSpec(arm, (32, 40), channel_dimension=len(channels))
            dest = output / f"{arm}_{seed}"
            dest.mkdir(exist_ok=True)
            if not (dest / "training.json").exists():
                print(f"Training {arm}, seed {seed}", flush=True)
                train(dest, dirs, channels, spec, labels, seed, args.epochs)
            for precision in ("FP32", "INT8"):
                if not (dest / f"{precision}.json").exists():
                    print(f"Evaluating {arm}, seed {seed}, {precision}", flush=True)
                    evaluate(dest, dirs, channels, spec, labels, arm, seed, precision)
        rows = [load_json(p)["summary"] for s in args.seeds for arm in ARMS
                for precision in ("FP32", "INT8")
                if (p := output / f"{arm}_{s}" / f"{precision}.json").exists()]
        summarize(output, rows)


if __name__ == "__main__":
    main()
