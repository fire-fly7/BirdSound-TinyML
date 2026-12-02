"""Retrain the published DB3V-related TDNN+BN on the BirdSound eight-class split."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from run_channel_fusion import (
    ROOT, FILES, METRICS, FeatureInputSpec, Fp32Predictor, StrictInt8Predictor,
    aggregate_recordings, classification_metrics, convert_strict_int8, dataset_dirs,
    evaluate_birdset, evaluate_db3v, evaluate_xeno, load_json, np, sha, tf, write_json,
)

UPSTREAM = ("https://github.com/JianiD/bird_vocalization_db3v_improvement/"
            "blob/2588ba0f87fd091aa24ca0018d6f375ca8c396d4/TDNN2/tdnn_BN.py")
L = tf.keras.layers


@tf.keras.utils.register_keras_serializable(package="BirdSound")
class StatisticsPooling(L.Layer):
    """Temporal mean and sample standard deviation, as in the upstream TDNN."""

    def call(self, x):
        average = tf.reduce_mean(x, axis=1, keepdims=True)
        count = tf.cast(tf.shape(x)[1] - 1, x.dtype)
        variance = tf.reduce_sum(tf.square(x - average), axis=1) / count
        return tf.concat([average[:, 0], tf.sqrt(tf.maximum(variance, 1e-12))], axis=-1)


def make_model():
    inputs = L.Input((32, 40, 1))
    x = L.Reshape((32, 40))(inputs)
    for filters, kernel, dilation in ((512, 5, 1), (512, 3, 2), (512, 3, 3),
                                      (512, 1, 1), (1500, 1, 1)):
        x = L.Conv1D(filters, kernel, padding="same", dilation_rate=dilation,
                     use_bias=False, kernel_initializer="he_normal")(x)
        x = L.ReLU()(L.BatchNormalization(epsilon=1e-5, momentum=0.9)(x))
    x = StatisticsPooling()(x)
    x = L.Dense(512, kernel_initializer="he_normal")(x)
    x = L.ReLU()(L.BatchNormalization(epsilon=1e-5, momentum=0.9)(x))
    x = L.Dense(512, use_bias=False, kernel_initializer="he_normal")(x)
    x = L.ReLU()(L.BatchNormalization(epsilon=1e-5, momentum=0.9)(x))
    output = L.Dense(8, activation="softmax", kernel_initializer="he_normal")(x)
    return tf.keras.Model(inputs, output, name="TDNN_BN")


def train(dest, source, seed, epochs, labels):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = make_model()
    x, y, weights, xv, yv, index = [np.load(source / f"{name}.npy") for name in (
        "train_data", "train_label", "train_sample_weight", "validation_data",
        "validation_label", "validation_recording_index")]
    predictor = Fp32Predictor(model, FeatureInputSpec.for_feature("LogMel"))

    class RecordingScore(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p, _ = predictor.predict(xv)
            targets, scores = aggregate_recordings(yv, p, index)
            logs["val_recording_macro_f1"] = classification_metrics(targets, scores, labels)["macro_f1"]

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    dataset = tf.data.Dataset.from_tensor_slices((x[..., None], y, weights))
    dataset = dataset.shuffle(len(x), seed=seed).batch(32).with_options(options)
    history = model.fit(dataset, epochs=epochs, verbose=2, callbacks=[
        RecordingScore(),
        tf.keras.callbacks.EarlyStopping(monitor="val_recording_macro_f1", mode="max",
                                         patience=8, restore_best_weights=True),
    ])
    checkpoint = dest / "model.h5"
    model.save(checkpoint, include_optimizer=False)
    write_json(dest / "training.json", dict(history=history.history, parameters=model.count_params(),
               fp32_sha256=sha(checkpoint)))


def evaluate(dest, dirs, labels, seed):
    spec = FeatureInputSpec.for_feature("LogMel")
    checkpoint = dest / "model.h5"
    training = load_json(dest / "training.json")
    if sha(checkpoint) != training["fp32_sha256"]:
        raise ValueError(f"Checkpoint identity changed: {checkpoint}")
    for precision in ("FP32", "INT8"):
        report = dest / f"{precision}.json"
        if report.is_file():
            continue
        print(f"Evaluating TDNN+BN seed {seed}, {precision}", flush=True)
        quantization = None
        if precision == "FP32":
            predictor = Fp32Predictor(tf.keras.models.load_model(checkpoint, compile=False), spec)
        else:
            tflite = dest / "model.int8.tflite"
            try:
                quantization = convert_strict_int8(checkpoint, tflite, spec, [dirs["xeno"] / "train_data.npy"])
                predictor = StrictInt8Predictor(tflite, spec)
            except (RuntimeError, ValueError, tf.errors.OpError) as exc:
                write_json(dest / "INT8_failure.json", dict(reason=str(exc), exception=type(exc).__name__))
                print(f"Strict INT8 failed for seed {seed}: {type(exc).__name__}", flush=True)
                continue
        xeno = evaluate_xeno(predictor, dirs["xeno"], labels)
        db = evaluate_db3v(predictor, dirs["db3v"], labels, (32, 40))
        ssw = evaluate_birdset(predictor, dirs["ssw"], labels)
        if db["pooled"]["source_recordings"] != 970 or ssw["sample_specification"]["clips_5s"] != 18265:
            raise ValueError("Unexpected external split")
        row = dict(arm="tdnn_bn", seed=seed, precision=precision, parameters=training["parameters"],
                   int8_bytes=quantization["tflite_bytes"] if quantization else None,
                   xeno_macro_f1=xeno["recording_level"]["macro_f1"],
                   db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],
                   ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
                   ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"])
        write_json(report, dict(summary=row, fp32_sha256=training["fp32_sha256"], int8=quantization,
                   xeno=xeno, db3v=db, ssw=ssw))
        print(row, flush=True)


def summarize(output, baseline_dirs, seeds):
    rows = [load_json(p)["summary"] for seed in seeds for precision in ("FP32", "INT8")
            if (p := output / f"tdnn_bn_{seed}" / f"{precision}.json").is_file()]
    if not rows:
        return
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for precision in ("FP32", "INT8"):
        group = [row for row in rows if row["precision"] == precision]
        if not group:
            continue
        refs = {}
        for name, parent in baseline_dirs.items():
            pairs = [(row, load_json(parent / f"{name}_{row['seed']}" / f"{precision}.json")["summary"])
                     for row in group]
            refs[name] = {m: mean(100 * (row[m] - ref[m]) for row, ref in pairs) for m in METRICS}
        groups.append(dict(precision=precision, seeds=[r["seed"] for r in group], metrics={
            m: dict(mean=mean(r[m] for r in group),
                    sd=stdev(r[m] for r in group) if len(group) > 1 else None) for m in METRICS
        }, paired_deltas_pp=refs))
    write_json(output / "summary.json", dict(groups=groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile",default=None)
    parser.add_argument("--channel-baseline",type=Path)
    parser.add_argument("--temporal-baseline",type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    from training_dataset_registry import load_profile
    profile=load_profile(args.dataset_profile)
    channel = args.channel_baseline or ROOT/'exports'/(profile['dataset_id']+'_channel_fusion')
    temporal = args.temporal_baseline or ROOT/'exports'/(profile['dataset_id']+'_temporal_fusion')
    baseline = load_json(channel / "protocol.json")
    dirs = dataset_dirs("LogMel",profile)
    hashes = {key: {name: sha(dirs[key] / name) for name in (*files, "label_map.json")}
              for key, files in FILES.items()}
    if hashes != {key: {name: v["LogMel"] for name, v in files.items()}
                  for key, files in baseline["data"].items()}:
        raise ValueError("Input identities differ from the DS-CNN baseline")
    temporal_protocol = load_json(temporal / "protocol.json")
    if temporal_protocol["data"] != baseline["data"] or temporal_protocol["seeds"] != baseline["seeds"]:
        raise ValueError("Comparison protocol differs from early fusion")
    protocol = dict(protocol="TDNN_BN_project_matched_v1", upstream=UPSTREAM,
                    shape=[32, 40, 1], seeds=baseline["seeds"], labels=baseline["labels"],
                    epochs=baseline["epochs"], batch=32, patience=8, optimizer="adam",
                    selection="Xeno recording Macro-F1", calibration="256 Xeno training windows",
                    tensorflow=tf.__version__, input_hashes=hashes,
                    script_sha256=sha(Path(__file__)), baseline_protocol_sha256={
                        "logmel": sha(channel / "protocol.json"), "early_same": sha(temporal / "protocol.json")})
    path = output / "protocol.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Protocol changed; use a fresh output directory")
    if not path.exists():
        write_json(path, protocol)
    for seed in protocol["seeds"]:
        dest = output / f"tdnn_bn_{seed}"
        dest.mkdir(exist_ok=True)
        if not (dest / "training.json").is_file():
            print(f"Training TDNN+BN seed {seed}", flush=True)
            train(dest, dirs["xeno"], seed, protocol["epochs"], protocol["labels"])
        evaluate(dest, dirs, protocol["labels"], seed)
        summarize(output, {"logmel": channel, "early_same": temporal}, protocol["seeds"])


if __name__ == "__main__":
    main()
