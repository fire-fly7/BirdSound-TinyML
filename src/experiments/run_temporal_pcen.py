"""Compare three-frame PCEN input fusion and PCEN residual fusion on DS-CNN."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from run_channel_fusion import (
    ROOT, METRICS, add_inference_stats, aggregate_recordings, audit_inputs,
    channels_for, classification_metrics, dataset_dirs, ds_cnn, evaluate_birdset,
    evaluate_db3v, evaluate_xeno, load_json, np, sha, tf, write_json,
)
from shared.deployment_contract import quantize_int8

ARMS = ("early_same", "early_temporal", "residual_same", "residual_temporal")
CONTROLS = {"early_temporal": "early_same", "residual_temporal": "residual_same"}
CHANNELS = ("LogMel", "PCEN")
SEEDS = (42, 123, 2026)
L = tf.keras.layers


def model_inputs(arm, logmel, pcen, norm):
    """Prepare matching time coordinates at training, calibration and inference."""
    if arm.startswith("early"):
        logmel = (logmel - norm[0][0]) / norm[0][1]
        pcen = (pcen - norm[1][0]) / norm[1][1]
        if arm == "early_temporal":
            pcen = np.pad(pcen, ((0, 0), (2, 0), (0, 0)), mode="edge")
    else:
        pcen = pcen[:, 1:-1, 1:-1] if arm == "residual_same" else np.concatenate(
            [pcen[:, :1, 1:-1], pcen[:, :-1, 1:-1]], axis=1
        )
    return logmel[..., None], pcen[..., None]


def make_model(arm):
    early = arm.startswith("early")
    temporal = arm.endswith("temporal")
    logmel = L.Input((32, 40, 1), name="logmel")
    pcen_shape = (34 if temporal else 32, 40, 1) if early else (
        32 if temporal else 30, 38, 1
    )
    pcen = L.Input(pcen_shape, name="pcen")
    residual = pcen
    if temporal:
        # Keras convolution weights are ordered from the oldest frame to the newest.
        impulse = np.array([0, 0, 1], dtype=np.float32).reshape(3, 1, 1, 1)
        residual = L.Conv2D(1, (3, 1), use_bias=False, name="pcen_temporal",
                            kernel_initializer=tf.keras.initializers.Constant(impulse))(pcen)
    backbone = ds_cnn((32, 40, 2 if early else 1), 8)
    if early:
        fused = L.Concatenate()([logmel, residual])
        return tf.keras.Model([logmel, pcen], backbone(fused)), backbone
    stem = backbone.layers[0]
    stem_config = stem.get_config()
    stem_config.update(activation="linear", name="logmel_stem")
    main = L.Conv2D.from_config(stem_config)(logmel)
    residual = L.Conv2D(32, 1, use_bias=False, kernel_initializer="zeros",
                        name="pcen_projection")(residual)
    x = L.ReLU()(L.Add()([main, residual]))
    for layer in backbone.layers[1:]:
        x = layer(x)
    model = tf.keras.Model([logmel, pcen], x)
    return model, model


def deployment_inputs(arm, logmel, pcen, norm, weights):
    logmel, pcen = model_inputs(arm, logmel, pcen, norm)
    if not arm.startswith("early"):
        return [logmel, pcen]
    if weights is not None:
        pcen = weights[0] * pcen[:, :-2] + weights[1] * pcen[:, 1:-1] + weights[2] * pcen[:, 2:]
    return [np.concatenate([logmel, pcen], axis=-1)]


def train(dest, arm, seed, dirs, labels, norm, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    x, xv = (model_inputs(arm, *channels_for(dirs, "xeno", name, CHANNELS), norm)
             for name in ("train_data.npy", "validation_data.npy"))
    xeno = dirs["LogMel"]["xeno"]
    y, w, yv, index = [np.load(xeno / name) for name in (
        "train_label.npy", "train_sample_weight.npy", "validation_label.npy",
        "validation_recording_index.npy")]
    model, deploy = make_model(arm)

    class RecordingScore(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p = np.concatenate([np.asarray(model([a[i:i + 128] for a in xv], training=False))
                                for i in range(0, len(yv), 128)])
            targets, scores = aggregate_recordings(yv, p, index)
            logs["val_recording_macro_f1"] = classification_metrics(targets, scores, labels)["macro_f1"]

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    dataset = tf.data.Dataset.from_tensor_slices((x, y, w))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    dataset = dataset.shuffle(len(y), seed=seed).batch(32).with_options(options)
    history = model.fit(dataset, epochs=epochs, verbose=2, callbacks=[
        RecordingScore(), tf.keras.callbacks.EarlyStopping(
            monitor="val_recording_macro_f1", mode="max", patience=8, restore_best_weights=True),
    ])
    weights = None
    if arm == "early_temporal":
        weights = model.get_layer("pcen_temporal").get_weights()[0].reshape(-1)
    if arm.startswith("early"):
        val = [a[:64] for a in channels_for(dirs, "xeno", "validation_data.npy", CHANNELS)]
        np.testing.assert_allclose(model([a[:64] for a in xv], training=False),
                                   deploy(deployment_inputs(arm, *val, norm, weights)[0], training=False),
                                   rtol=1e-5, atol=1e-6)
    deploy.save(dest / "model.h5")
    write_json(dest / "training.json", dict(parameters=model.count_params(), history=history.history,
               frontend_weights=weights.tolist() if weights is not None else None,
               fp32_sha256=sha(dest / "model.h5")))


class TflitePredictor:
    def __init__(self, path, shapes):
        self.batch = 128
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=4)
        inputs = self.interpreter.get_input_details()
        if len(inputs) == 2:
            # FlatBuffer input ordering can differ from the Keras input ordering.
            inputs = [next(d for d in inputs if feature in d["name"].lower())
                      for feature in ("logmel", "pcen")]
        if len(inputs) != len(shapes):
            raise ValueError("Unexpected TFLite input count")
        for d, shape in zip(inputs, shapes, strict=True):
            if tuple(d["shape_signature"][1:]) != shape:
                raise ValueError(f"Unexpected TFLite input shape: {d['name']}")
            self.interpreter.resize_tensor_input(d["index"], [self.batch, *shape])
        self.interpreter.allocate_tensors()
        self.inputs = inputs
        outputs = self.interpreter.get_output_details()
        if len(outputs) != 1 or outputs[0]["shape_signature"][-1] != 8:
            raise ValueError("Expected one eight-class output")
        self.output = outputs[0]
        self.operators = sorted({d["op_name"] for d in self.interpreter._get_ops_details()})
        if (any(d["dtype"] != np.int8 or d["quantization"][0] <= 0 for d in [*inputs, self.output])
                or any(np.issubdtype(d["dtype"], np.floating) for d in self.interpreter.get_tensor_details())
                or {"QUANTIZE", "DEQUANTIZE"}.intersection(self.operators)):
            raise ValueError(f"Model is not strict INT8: {self.operators}")

    def predict(self, arrays):
        n = len(arrays[0])
        outputs = []
        for start in range(0, n, self.batch):
            count = min(n - start, self.batch)
            for data, detail in zip(arrays, self.inputs, strict=True):
                scale, zero = detail["quantization"]
                padded = np.full((self.batch, *data.shape[1:]), zero, dtype=np.int8)
                padded[:count] = quantize_int8(data[start:start + count], scale, zero)
                self.interpreter.set_tensor(detail["index"], padded)
            self.interpreter.invoke()
            outputs.append(self.interpreter.get_tensor(self.output["index"])[:count])
        scale, zero = self.output["quantization"]
        return (np.concatenate(outputs).astype(np.float32) - zero) * scale


def convert(model, dest, calibration):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: (
        [a[i:i + 1] for a in calibration] for i in range(len(calibration[0]))
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite = dest / "model.int8.tflite"
    tflite.write_bytes(converter.convert())
    predictor = TflitePredictor(tflite, [a.shape[1:] for a in calibration])
    metadata = dict(strict_int8=True, tflite_bytes=tflite.stat().st_size, tflite_sha256=sha(tflite),
                    output_scale=float(predictor.output["quantization"][0]),
                    output_zero_point=int(predictor.output["quantization"][1]),
                    operators=predictor.operators, inputs=[
        dict(name=d["name"], shape=d["shape_signature"].tolist(),
             scale=float(d["quantization"][0]), zero_point=int(d["quantization"][1]))
        for d in predictor.inputs
    ])
    return predictor, metadata


class DatasetPredictor:
    def __init__(self, dirs, dataset, arm, norm, weights, model):
        self.dirs, self.dataset, self.arm = dirs, dataset, arm
        self.norm, self.weights, self.model = norm, weights, model
        self.quantization = {}

    def predict(self, reference):
        name = Path(reference.filename).name
        left, right = channels_for(self.dirs, self.dataset, name, CHANNELS)
        quantized = isinstance(self.model, TflitePredictor)
        scores, totals = [], []
        channel_stats = np.zeros((2, 4), dtype=np.float64)
        for start in range(0, len(reference), 1024):
            sl = slice(start, start + 1024)
            inputs = deployment_inputs(self.arm, left[sl], right[sl], self.norm, self.weights)
            started = perf_counter()
            if quantized:
                scores.append(self.model.predict(inputs))
            elif len(inputs) == 1:
                x = inputs[0]
                scores.extend(np.asarray(self.model(x[i:i + 128], training=False))
                              for i in range(0, len(x), 128))
            else:
                scores.extend(np.asarray(self.model([a[i:i + 128] for a in inputs], training=False))
                              for i in range(0, len(inputs[0]), 128))
            elapsed = perf_counter() - started
            clipped = [0, 0]
            if quantized:
                streams = [inputs[0][..., 0], inputs[0][..., 1]] if len(inputs) == 1 else inputs
                details = self.model.inputs * 2 if len(inputs) == 1 else self.model.inputs
                for c, (data, d) in enumerate(zip(streams, details, strict=True)):
                    scale, zero = d["quantization"]
                    q = np.rint(data / np.float32(scale)) + zero
                    low, high = np.count_nonzero(q < -128), np.count_nonzero(q > 127)
                    errors = (np.clip(q, -128, 127) - zero) * np.float32(scale) - data
                    channel_stats[c] += [data.size, low + high, np.sum(errors ** 2, dtype=np.float64),
                                         np.sum(data ** 2, dtype=np.float64)]
                    clipped[0] += low
                    clipped[1] += high
            totals.append(dict(samples=len(inputs[0]), values=sum(a.size for a in inputs),
                               clipped_low=int(clipped[0]), clipped_high=int(clipped[1]),
                               inference_seconds=elapsed))
        if quantized:
            self.quantization[name] = {channel: dict(values=int(n), clipped=int(clipped),
                relative_rmse=float(np.sqrt(err / signal)) if signal else None)
                for channel, (n, clipped, err, signal) in zip(CHANNELS, channel_stats, strict=True)}
        return np.concatenate(scores), add_inference_stats(totals)


def evaluate(dest, arm, seed, precision, dirs, labels, norm, calibration):
    training = load_json(dest / "training.json")
    path = dest / "model.h5"
    if sha(path) != training["fp32_sha256"]:
        raise ValueError(f"Checkpoint hash changed: {path}")
    weights = training["frontend_weights"]
    model = tf.keras.models.load_model(path, compile=False)
    from frontend_runtime import contract,write_contract
    runtime=write_contract(path,dict(contract(dirs,list(CHANNELS),norm),temporal_arm=arm,frontend_weights=weights))
    metadata = None
    if precision == "INT8":
        model, metadata = convert(model, dest, deployment_inputs(arm, *calibration, norm, weights))
        metadata["frontend_runtime"]=runtime
    wrapped = {k: DatasetPredictor(dirs, k, arm, norm, weights, model) for k in dirs["LogMel"]}
    source = dirs["LogMel"]
    xeno = evaluate_xeno(wrapped["xeno"], source["xeno"], labels)
    db = evaluate_db3v(wrapped["db3v"], source["db3v"], labels, (32, 40))
    ssw = evaluate_birdset(wrapped["ssw"], source["ssw"], labels)
    if db["pooled"]["source_recordings"] != 970 or ssw["sample_specification"]["clips_5s"] != 18265:
        raise ValueError("Unexpected external evaluation split")
    row = dict(arm=arm, seed=seed, precision=precision, parameters=training["parameters"],
               int8_bytes=metadata["tflite_bytes"] if metadata else None,
               xeno_macro_f1=xeno["recording_level"]["macro_f1"],
               db3v_macro_f1=db["pooled"]["source_recording_level"]["macro_f1"],
               ssw_top1=ssw["clip_level"]["top1_any_target_accuracy"],
               ssw_singleton_macro_f1=ssw["globally_singleton_clip_level"]["supported_macro_f1"])
    write_json(dest / f"{precision}.json", dict(summary=row, fp32_sha256=training["fp32_sha256"],
               input_quantization={k: p.quantization for k, p in wrapped.items()}, int8=metadata,
               xeno=xeno, db3v=db, ssw=ssw))
    print(row, flush=True)


def summarize(output, baseline, seeds):
    rows = [load_json(p)["summary"] for seed in seeds for arm in ARMS
            for precision in ("FP32", "INT8")
            if (p := output / f"{arm}_{seed}" / f"{precision}.json").exists()]
    fields = list(rows[0])
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with baseline.open(encoding="utf-8", newline="") as f:
        historical = [dict(r, seed=int(r["seed"]), **{m: float(r[m]) for m in METRICS})
                      for r in csv.DictReader(f) if int(r["seed"]) in seeds]
    keyed = {(r["arm"], r["seed"], r["precision"]): r for r in [*historical, *rows]}
    groups, deltas = [], []
    for arm in ("logmel", "pcen", "logmel_pcen", *ARMS):
        for precision in ("FP32", "INT8"):
            group = [keyed[arm, s, precision] for s in seeds if (arm, s, precision) in keyed]
            if not group:
                continue
            groups.append(dict(arm=arm, precision=precision, seeds=[r["seed"] for r in group],
                               metrics={m: stats([r[m] for r in group]) for m in METRICS}))
            if arm in CONTROLS:
                for control in (CONTROLS[arm], "logmel", "pcen", "logmel_pcen"):
                    pairs = [(r, keyed[control, r["seed"], precision]) for r in group
                             if (control, r["seed"], precision) in keyed]
                    if pairs:
                        deltas.append(dict(arm=arm, precision=precision, baseline=control,
                            seeds=[r["seed"] for r, _ in pairs],
                            metrics_pp={m: stats([100 * (r[m] - b[m]) for r, b in pairs])
                                        for m in METRICS}))
    write_json(output / "summary.json", dict(groups=groups, paired_deltas=deltas))


def stats(values):
    return dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-profile", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be unique")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    labels = load_json(ROOT / "shared/deployment_contract.json")["labels"]
    from training_dataset_registry import load_profile
    profile=load_profile(args.dataset_profile)
    args.baseline=args.baseline or ROOT/"exports"/(profile["dataset_id"]+"_channel_fusion")
    dirs = {feature: dataset_dirs(feature,profile) for feature in CHANNELS}
    data = audit_inputs(dirs, labels)
    baseline_protocol = load_json(args.baseline / "protocol.json")
    if baseline_protocol["data"] != data or baseline_protocol["labels"] != labels:
        raise ValueError("Baseline does not use identical inputs and class order")
    if baseline_protocol["tensorflow"] != tf.__version__ or baseline_protocol["seeds"] != list(SEEDS):
        raise ValueError("Baseline TensorFlow version or seed set differs")
    epochs = baseline_protocol["epochs"]
    source_arrays = channels_for(dirs, "xeno", "train_data.npy", CHANNELS)
    norm = [[float(np.mean(x, dtype=np.float64)), float(np.std(x, dtype=np.float64))]
            for x in source_arrays]
    indices = np.linspace(0, len(source_arrays[0]) - 1, 256, dtype=np.int64)
    calibration = [x[indices] for x in source_arrays]
    protocol = dict(protocol="pcen_temporal_fusion_v1", arms=list(ARMS), seeds=args.seeds,
                    dataset_profile=profile,
                    epochs=epochs, labels=labels, tensorflow=tf.__version__, data=data,
                    normalization_train_mean_sd=norm, baseline_sha256=sha(args.baseline / "results.csv"),
                    baseline_protocol_sha256=sha(args.baseline / "protocol.json"),
                    script_sha256=sha(Path(__file__)), calibration_indices=indices.tolist(),
                    backbone_sha256=sha(Path(__file__).parent / "construct_model/DS_CNN_Model.py"),
                    dependency_sha256={name: sha(Path(__file__).with_name(name)) for name in (
                        "run_channel_fusion.py", "evaluate_int8_experiments.py", "evaluate_db3v.py",
                        "birdset_test_protocol.py")})
    path = output / "protocol.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Protocol or data changed; use a fresh output directory")
    if not path.exists():
        write_json(path, protocol)
    for seed in args.seeds:
        for arm in ARMS:
            dest = output / f"{arm}_{seed}"
            dest.mkdir(exist_ok=True)
            if not (dest / "training.json").exists():
                print(f"Training {arm}, seed {seed}", flush=True)
                train(dest, arm, seed, dirs, labels, norm, epochs)
            for precision in ("FP32", "INT8"):
                if not (dest / f"{precision}.json").exists():
                    print(f"Evaluating {arm}, seed {seed}, {precision}", flush=True)
                    evaluate(dest, arm, seed, precision, dirs, labels, norm, calibration)
            summarize(output, args.baseline / "results.csv", args.seeds)


if __name__ == "__main__":
    main()
