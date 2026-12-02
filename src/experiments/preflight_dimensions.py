"""Validate all nine-class feature dimensions using synthetic calibration, without training."""
import argparse
import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from research_pipeline import ROOT, load_config, make_model, project_path, write, digest
from feature_frontends import resolve, extract
from int8_inference import FeatureInputSpec, convert_strict_int8, StrictInt8Predictor


def model_macs(model):
    total = 0
    for layer in model.layers:
        if not isinstance(layer, (tf.keras.layers.SeparableConv2D, tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
            continue
        output = tuple(layer.output.shape)
        inputs = tuple(layer.input.shape)
        if isinstance(layer, tf.keras.layers.SeparableConv2D):
            h, w, cout = output[1:]
            cin = inputs[-1]
            k = int(np.prod(layer.kernel_size))
            total += int(h*w*(k*cin*layer.depth_multiplier+cin*layer.depth_multiplier*cout))
        elif isinstance(layer, tf.keras.layers.Conv2D):
            h, w, cout = output[1:]
            total += int(h*w*cout*np.prod(layer.kernel_size)*inputs[-1]//layer.groups)
        elif isinstance(layer, tf.keras.layers.Dense):
            total += int(inputs[-1]*output[-1])
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/birdsound9_dimensions_pcen_stateful_v2.json")
    args = parser.parse_args()
    config = load_config(args.config)
    output = project_path(config["output"]) / "dimension_preflight"
    output.mkdir(parents=True, exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)
    t = np.arange(16000, dtype=np.float32)/16000
    wave = np.stack([.1*np.sin(2*np.pi*f*t)+.03*np.sin(2*np.pi*(f*2.1)*t) for f in (430, 1250, 2700)]).astype(np.float32)
    rows = []
    for name, recipe in config["recipes"].items():
        tf.keras.backend.clear_session()
        spec = resolve(config, recipe["features"][0])
        if spec['kind']=='PCENStateful':
            from feature_frontends import extract_recording
            data=extract_recording(wave.reshape(-1),spec,range(len(wave)),recording_id='synthetic')
        else:data = extract(wave, spec)
        normalization=[float(data.mean()),float(data.std())]
        data = ((data-normalization[0])/normalization[1]).astype(np.float32)
        dest = output / name
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "synthetic_calibration.npy", data)
        model = make_model(recipe, (*spec["shape"], 1), 9)
        assert tuple(model.output_shape) == (None, 9)
        parameters = model.count_params()
        macs = model_macs(model)
        model.save(dest / "untrained.h5", include_optimizer=False)
        from frontend_runtime import write_contract
        write_contract(dest/'untrained.h5',dict(revision=2,channels=recipe['features'],feature_specs=[spec],
            normalization=[normalization],calibration_domain='model_input',scope='untrained synthetic contract check only'))
        interface = FeatureInputSpec(name, tuple(spec["shape"]), class_count=9)
        meta = convert_strict_int8(dest / "untrained.h5", dest / "untrained.int8.tflite", interface,
                                  [dest / "synthetic_calibration.npy"], representative_samples=3)
        scores, _ = StrictInt8Predictor(dest / "untrained.int8.tflite", interface).predict(data)
        assert scores.shape == (3, 9) and np.isfinite(scores).all()
        write(dest / "contract_check.json", dict(status="untrained_synthetic_contract_check_only", feature=spec,
            input_shape=[*spec["shape"], 1], labels=config["labels"], model_sha256=digest(dest / "untrained.int8.tflite"),
            quantization=meta, no_training=True, no_scientific_accuracy=True))
        rows.append(dict(recipe=name, feature=spec["kind"], dimension=spec["shape"][1], frames=32,
            classes=9, parameters=parameters, conv_dense_macs=macs,
            int8_bytes=meta["tflite_bytes"], strict_int8=meta["strict_int8"], status="untrained_synthetic_check"))
        print(rows[-1], flush=True)
    if len({r["parameters"] for r in rows}) != 1:
        raise ValueError("Dimension-only DS-CNN sweep changed parameter count")
    with (output / "shape_resources.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(output / "summary.json", dict(status="untrained_synthetic_contract_check_only", recipes=rows,
        config_sha256=digest(args.config), frontend_implementation_sha256=digest(Path(__file__).with_name("feature_frontends.py")),
        mac_definition="Conv2D, SeparableConv2D and Dense multiply-accumulates; excludes frontend, BN, pooling and activations",
        scientific_training_completed=False))


if __name__ == "__main__":
    main()
