"""Synthetic contracts for fusion stages; no scientific performance results."""
from pathlib import Path
import csv
import numpy as np
import tensorflow as tf
from research_pipeline import ROOT, load_config, make_model, project_path, write, digest
from feature_frontends import extract, resolve
from int8_inference import FeatureInputSpec, convert_strict_int8, StrictInt8Predictor
from preflight_dimensions import model_macs


def main():
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    config_path = ROOT / "configs/experiments/birdsound9_fusion_stages_pcen_stateful_v2.json"
    config = load_config(config_path)
    output = project_path(config["output"]) / "preflight"
    output.mkdir(parents=True, exist_ok=True)
    t = np.arange(16000)/16000
    wave = np.stack([.15*np.sin(2*np.pi*f*t) for f in (400,1300,2600)]).astype(np.float32)
    cache = {};normalizations={}
    for name in config["feature_specs"]:
        spec=resolve(config,name)
        if spec['kind']=='PCENStateful':
            from feature_frontends import extract_recording
            x=extract_recording(wave.reshape(-1),spec,range(len(wave)),recording_id='synthetic')
        else:x = extract(wave, spec)
        normalizations[name]=[float(x.mean()),float(x.std())]
        cache[name] = ((x-normalizations[name][0])/normalizations[name][1]).astype(np.float32)
    rows = []
    for name, recipe in config["recipes"].items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        x = np.stack([cache[f] for f in recipe["features"]], axis=-1)
        dest = output / name
        dest.mkdir(exist_ok=True)
        model = make_model(recipe, x.shape[1:], 9)
        p = np.asarray(model(x, training=False))
        assert p.shape == (3,9)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
        with tf.GradientTape() as tape:
            tape.watch(value := tf.convert_to_tensor(x))
            loss = tf.reduce_sum(model(value, training=False)[:,0])
        gradients = tape.gradient(loss, value).numpy()
        assert np.isfinite(gradients).all()
        assert all(np.any(np.abs(gradients[...,i]) > 0) for i in (0,1)), "Disconnected feature branch"
        count, macs = model.count_params(), model_macs(model)
        model.save(dest / "untrained.h5", include_optimizer=False)
        from frontend_runtime import write_contract
        write_contract(dest/'untrained.h5',dict(revision=2,channels=recipe['features'],
            feature_specs=[resolve(config,f) for f in recipe['features']],
            normalization=[normalizations[f] for f in recipe['features']],calibration_domain='model_input',
            scope='untrained synthetic contract check only'))
        np.testing.assert_allclose(tf.keras.models.load_model(dest / "untrained.h5",compile=False)(x),p,atol=1e-6)
        np.save(dest / "synthetic_calibration.npy", x)
        spec = FeatureInputSpec(name, tuple(x.shape[1:3]), channel_dimension=2, class_count=9)
        meta = convert_strict_int8(dest / "untrained.h5", dest / "untrained.int8.tflite", spec,
            [dest / "synthetic_calibration.npy"], representative_samples=3)
        q,_ = StrictInt8Predictor(dest / "untrained.int8.tflite",spec).predict(x)
        assert q.shape == (3,9) and np.isfinite(q).all()
        row = dict(recipe=name, fusion_stage=recipe["fusion_stage"], parameters=count,
            conv_dense_macs=macs, int8_bytes=meta["tflite_bytes"], strict_int8=True,
            status="untrained_synthetic_contract_check")
        rows.append(row)
        write(dest / "contract.json", dict(**row, model_sha256=digest(dest / "untrained.int8.tflite"),
              feature_specs={f:resolve(config,f) for f in recipe["features"]}, integer_interface=meta))
        print(row,flush=True)
    with (output / "resources.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    write(output / "summary.json",dict(config_sha256=digest(config_path),results=rows,
        scientific_training_completed=False, stage_implementation_sha256=digest(Path(__file__).with_name("staged_fusion.py"))))


if __name__ == "__main__":
    main()
