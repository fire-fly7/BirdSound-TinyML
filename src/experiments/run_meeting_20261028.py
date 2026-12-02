"""Source-only architecture and style-mixing comparison requested on 2026-10-28."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf

from birdset_test_protocol import canonical_dataset_dir
from construct_model.DS_CNN_Model import create_model as ds_cnn
from evaluate_db3v import classification_metrics
from evaluate_int8_experiments import (
    aggregate_recordings, evaluate_birdset, evaluate_db3v, evaluate_xeno,
)
from int8_inference import FeatureInputSpec, StrictInt8Predictor, convert_strict_int8

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/dataset_processing/output"
ARMS = ("mlp_bn", "cnn", "ds_cnn", "ds_cnn_style")
FEATURES = ("LogMel", "MFCC", "PCEN")
L = tf.keras.layers


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class StyleMix(L.Layer):
    """Random within-source feature-statistic mixing; excluded from inference."""

    def call(self, inputs, training=False):
        if not training:
            return inputs

        def mix():
            mean, var = tf.nn.moments(inputs, axes=[1, 2], keepdims=True)
            mean = tf.stop_gradient(mean)
            std = tf.stop_gradient(tf.sqrt(var + 1e-6))
            shape = [tf.shape(inputs)[0], 1, 1, 1]
            u, v = tf.random.gamma(shape, 0.1), tf.random.gamma(shape, 0.1)
            weight = u / (u + v)
            order = tf.random.shuffle(tf.range(shape[0]))
            return ((inputs - mean) / std *
                    (weight * std + (1 - weight) * tf.gather(std, order))
                    + weight * mean + (1 - weight) * tf.gather(mean, order))

        return tf.cond(tf.random.uniform(()) < 0.5, mix, lambda: inputs)


def make_models(arm, shape):
    if arm == "mlp_bn":
        inference = tf.keras.Sequential([
            L.Input(shape), L.Flatten(), L.Dense(128, use_bias=False),
            L.BatchNormalization(), L.ReLU(), L.Dropout(0.5),
            L.Dense(8, activation="softmax"),
        ], name="MLP_BN")
    elif arm == "mlp":
        inference = tf.keras.Sequential([
            L.Input(shape), L.Flatten(), L.Dense(128, activation="relu"),
            L.Dropout(0.5), L.Dense(8, activation="softmax"),
        ], name="MLP")
    elif arm == "cnn":
        base = ds_cnn(shape, 8)

        def dense_conv(layer):
            if isinstance(layer, L.SeparableConv2D):
                return L.Conv2D(layer.filters, layer.kernel_size, padding=layer.padding,
                                activation=layer.activation, name=f"dense_{layer.name}")
            return type(layer).from_config(layer.get_config())

        inference = tf.keras.models.clone_model(base, clone_function=dense_conv)
    else:
        inference = ds_cnn(shape, 8)
    if arm != "ds_cnn_style":
        return inference, inference
    inputs = tf.keras.Input(shape)
    x = inputs
    for index, layer in enumerate(inference.layers):
        x = layer(x)
        if index == 2:
            x = StyleMix(name="source_style_mix")(x)
    return tf.keras.Model(inputs, x), inference


class FpPredictor:
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        from time import perf_counter
        start = perf_counter()
        scores = np.concatenate([
            np.asarray(self.model(np.asarray(x[i:i + 128])[..., None], training=False))
            for i in range(0, len(x), 128)
        ])
        return scores, dict(samples=len(x), values=int(x.size), clipped_low=0,
                            clipped_high=0, inference_seconds=perf_counter() - start)


def train(arm, seed, spec, src, dest, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    x, y, weights = [np.load(src / n) for n in (
        "train_data.npy", "train_label.npy", "train_sample_weight.npy")]
    xv, yv, index = [np.load(src / n) for n in (
        "validation_data.npy", "validation_label.npy", "validation_recording_index.npy")]
    training, inference = make_models(arm, spec.tensor_shape)

    class RecordingScore(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p, _ = FpPredictor(inference).predict(xv)
            yy, pp = aggregate_recordings(yv, p, index)
            logs["val_recording_macro_f1"] = classification_metrics(
                yy, pp, list(range(8)))["macro_f1"]
            print(f"  Xeno validation recording macro-F1={logs['val_recording_macro_f1']:.4f}", flush=True)

    training.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    train_ds = tf.data.Dataset.from_tensor_slices((x[..., None], y, weights))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    train_ds = train_ds.shuffle(len(x), seed=seed).batch(32).with_options(options)
    history = training.fit(train_ds, epochs=epochs, verbose=2, callbacks=[
        RecordingScore(), tf.keras.callbacks.EarlyStopping(
            monitor="val_recording_macro_f1", mode="max", patience=8, restore_best_weights=True)
    ])
    # Only shared inference layers are exported; no training-only custom layer.
    if training is not inference:
        sample = xv[:32, ..., None]
        np.testing.assert_allclose(training(sample, training=False), inference(sample, training=False),
                                   rtol=0, atol=0)
    inference.save(dest / "model.h5")
    from frontend_runtime import contract,write_contract
    write_contract(dest/"model.h5",contract({spec.feature:{"xeno":src}},[spec.feature]))
    write_json(dest / "training.json", dict(parameters=inference.count_params(),
               epochs_completed=len(history.epoch), history=history.history,
               fp32_sha256=sha(dest / "model.h5")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile",default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", nargs="+", choices=FEATURES, default=["LogMel"])
    parser.add_argument("--arms", nargs="+", choices=(*ARMS, "mlp"), default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--checkpoints-from", type=Path,
                        help="Copy verified checkpoints from a compatible completed training run")
    args = parser.parse_args()
    from training_dataset_registry import load_profile,feature_dir,dataset_dirs
    profile=load_profile(args.dataset_profile)
    if args.epochs < 1 or any(len(set(items)) != len(items) for items in (args.features, args.seeds, args.arms)):
        parser.error("Positive epochs and unique features/seeds required")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    labels = json.loads((ROOT / "shared/deployment_contract.json").read_text(encoding="utf-8"))["labels"]
    label_map = dict(zip(labels, range(8)))
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "protocol.json"
    config = dict(dataset_profile=profile,protocol="meeting_20261028_v2_closed_set_8", features=args.features,
                  arms=args.arms, seeds=args.seeds, epochs=args.epochs, classes=labels,
                  batch=32, patience=8, selection="source validation recording macro-F1",
                  calibration="256 evenly spaced source training windows only",
                  external_roles="evaluation only; no adaptation", tensorflow=tf.__version__,
                  implementation_sha256=sha(Path(__file__)),
                  source_arrays={f: {p.name: sha(p) for p in sorted(
                      feature_dir(f,profile).glob("*.npy"))} for f in args.features})
    if args.checkpoints_from:
        if args.stage != "evaluate" or args.checkpoints_from.resolve() == args.output.resolve():
            parser.error("Checkpoint import requires --stage evaluate and a separate output")
        source_protocol_path = args.checkpoints_from / "protocol.json"
        source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
        for key in ("protocol", "classes", "epochs", "batch", "patience", "selection",
                    "calibration", "external_roles", "tensorflow"):
            if source_protocol[key] != config[key]:
                raise ValueError(f"Checkpoint training protocol differs: {key}")
        for key in ("arms", "features", "seeds"):
            if not set(config[key]) <= set(source_protocol[key]):
                raise ValueError(f"Checkpoint source does not contain the requested {key}")
        if any(source_protocol["source_arrays"][f] != config["source_arrays"][f] for f in args.features):
            raise ValueError("Training input hashes differ from the checkpoint source")
        config["checkpoint_source_protocol_sha256"] = sha(source_protocol_path)
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Protocol differs; use a fresh output directory")
    write_json(config_path, config)
    jobs = []
    for feature in args.features:
        paths=dataset_dirs(feature,profile)
        src,db,bird=(paths[k] for k in ("xeno","db3v","ssw"))
        spec = FeatureInputSpec.for_feature(feature)
        if any(json.loads((d / "label_map.json").read_text(encoding="utf-8")) != label_map for d in (src, db, bird)):
            raise ValueError("Label order differs from the eight-class contract")
        for seed in args.seeds:
            for arm in args.arms:
                dest = args.output / f"{feature}_{arm}_{seed}"
                jobs.append((feature, arm, seed, src, db, bird, spec, dest))
    if args.checkpoints_from:
        for *_, dest in jobs:
            previous = args.checkpoints_from / dest.name
            expected = json.loads((previous / "training.json").read_text(encoding="utf-8"))["fp32_sha256"]
            if sha(previous / "model.h5") != expected:
                raise ValueError(f"Checkpoint source changed: {previous}")
            dest.mkdir(exist_ok=True)
            for name in ("model.h5", "training.json"):
                if not (dest / name).exists():
                    shutil.copy2(previous / name, dest / name)
    if args.stage in ("train", "all"):
        for _, arm, seed, src, _, _, spec, dest in jobs:
            dest.mkdir(exist_ok=True)
            if not (dest / "training.json").exists():
                print(f"Training {dest.name}", flush=True)
                train(arm, seed, spec, src, dest, args.epochs)
    if args.stage == "train":
        return
    rows, failures = [], []
    if any(not (job[-1] / "training.json").exists() for job in jobs):
        raise ValueError("Finish training every declared arm before external evaluation")
    for feature, arm, seed, src, db, bird, spec, dest in jobs:
        print(f"Evaluating {dest.name}", flush=True)
        h5 = dest / "model.h5"
        training = json.loads((dest / "training.json").read_text(encoding="utf-8"))
        if sha(h5) != training["fp32_sha256"]:
            raise ValueError(f"Model changed after checkpoint selection: {h5}")
        tflite = dest / "model.int8.tflite"
        try:
            metadata = convert_strict_int8(h5, tflite, spec, [src / "train_data.npy"])
            int8_predictor = StrictInt8Predictor(tflite, spec)
        except (RuntimeError, ValueError, tf.errors.OpError) as exc:
            metadata = None
            int8_predictor = None
            failure = dict(feature=feature, arm=arm, seed=seed, precision="INT8",
                           fp32_sha256=training["fp32_sha256"], error=str(exc),
                           status="failed_conversion_or_runtime_preflight")
            failures.append(failure)
            print(f"  {dest.name}: INT8 unavailable ({exc}); evaluating FP32", flush=True)
        predictors = [("FP32", FpPredictor(tf.keras.models.load_model(h5, compile=False)))]
        if int8_predictor is not None:
            predictors.append(("INT8", int8_predictor))
        for precision, predictor in predictors:
            xeno = evaluate_xeno(predictor, src, labels)
            db3v = evaluate_db3v(predictor, db, labels, spec.feature_shape)
            ssw = evaluate_birdset(predictor, bird, labels)
            if db3v["pooled"]["source_recordings"] != 970:
                raise ValueError("Unexpected DB3V common split")
            row = dict(feature=feature, arm=arm, seed=seed, precision=precision,
                       parameters=training["parameters"], int8_bytes=metadata["tflite_bytes"] if metadata else None,
                       xeno_macro_f1=xeno["recording_level"]["macro_f1"],
                       db3v_macro_f1=db3v["pooled"]["source_recording_level"]["macro_f1"],
                       ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
                       ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"])
            write_json(dest / f"{precision}.json", dict(summary=row, xeno=xeno, db3v=db3v,
                       birdset=ssw, int8=metadata, fp32_sha256=training["fp32_sha256"]))
            rows.append(row)
            print(row, flush=True)
    with (args.output / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "failures.json", failures)
    if failures:
        raise SystemExit("Some INT8 arms failed; see failures.json and the completed results.csv")


if __name__ == "__main__":
    main()
