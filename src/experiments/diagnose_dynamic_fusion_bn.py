"""Same-checkpoint source-only BN recalibration; preserves original pilot evidence."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from run_dynamic_fusion import FeatureGate, WeightedConcat, analyze, digest, read, write, ROOT


def recalibrate(encoder, source):
    diagnostics = []
    for layer in encoder.layers:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            continue
        feature_model = tf.keras.Model(encoder.inputs, layer.input)
        total, square, count = None, None, 0
        for start in range(0, len(source), 32):
            value = np.asarray(feature_model(source[start:start+32], training=False), dtype=np.float64)
            axes = tuple(range(value.ndim-1))
            a, b = value.sum(axis=axes), np.square(value).sum(axis=axes)
            total = a if total is None else total+a
            square = b if square is None else square+b
            count += int(np.prod(value.shape[:-1]))
        mean = total/count
        variance = np.maximum(square/count - mean**2, 0)
        diagnostics.append(dict(layer=layer.name,
            mean_rmse_before=float(np.sqrt(np.mean((layer.moving_mean.numpy()-mean)**2))),
            variance_rmse_before=float(np.sqrt(np.mean((layer.moving_variance.numpy()-variance)**2)))))
        layer.moving_mean.assign(mean.astype(np.float32))
        layer.moving_variance.assign(variance.astype(np.float32))
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=ROOT / "exports/dynamic_fusion_pilot_v1")
    args = parser.parse_args()
    output = args.pilot / "bn_diagnostic"
    output.mkdir(parents=True, exist_ok=True)
    protocol = read(args.pilot / "protocol.json")
    directory = args.pilot / "dataset"
    for name, expected in protocol["prepared_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError("Prepared array changed")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    rows = []
    for original in sorted((args.pilot / "runs").glob("*/results.json")):
        report = read(original)
        source_model = original.parent / "model.keras"
        if digest(source_model) != report["model_sha256"]:
            raise ValueError("Checkpoint identity mismatch")
        destination = output / original.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / "results.json").exists():
            payload = read(destination / "results.json")
        else:
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(source_model, compile=False)
            feature = "LogMel" if report["feature"] == "LogMelDuplicate" else report["feature"]
            arrays = {split: [np.load(directory / f"{split}_{f}.npy") for f in ("LogMel", feature)]
                      for split in ("train", "validation")}
            changes = [recalibrate(model.get_layer(f"encoder_{i}"), arrays["train"][i]) for i in (0, 1)]
            gate = next(layer for layer in model.layers if isinstance(layer, FeatureGate))
            mix = next(layer for layer in model.layers if isinstance(layer, WeightedConcat))
            probe = tf.keras.Model(model.inputs, [model.output, gate.output, *mix.input[:2]])
            result = analyze(probe, model.get_layer("head"), *arrays["validation"], *arrays["train"],
                np.load(directory / "validation_label.npy"), np.load(directory / "validation_index.npy"))
            for key in ("scores", "gates"):
                np.save(destination / f"validation_{key}.npy", result.pop(key))
            model.save(destination / "model.keras")
            payload = dict(status="post_training_source_only_BN_diagnostic_not_final_experiment",
                feature=report["feature"], mode=report["mode"], original_model_sha256=report["model_sha256"],
                original_macro_f1=report["metrics"]["clean"]["macro_f1"],
                recalibrated_model_sha256=digest(destination / "model.keras"),
                protocol_sha256=digest(args.pilot / "protocol.json"),
                recalibration_implementation_sha256=digest(Path(__file__)), bn_changes=changes, **result)
            write(destination / "results.json", payload)
        rows.append(dict(feature=payload["feature"], mode=payload["mode"],
            original_macro_f1=payload["original_macro_f1"], recalibrated_macro_f1=payload["metrics"]["clean"]["macro_f1"],
            frozen_mean_macro_f1=payload["metrics"]["train_mean"]["macro_f1"],
            gate_std_left=payload["gate_std"][0]))
        print(rows[-1], flush=True)
    write(output / "summary.json", dict(rows=rows, calibration_source="source training subset only",
        limitations=["No retraining or new checkpoint selection", "No nine-class or external claim",
                     "Does not establish that BN is the only failure cause"]))


if __name__ == "__main__":
    main()
