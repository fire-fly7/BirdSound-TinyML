"""Pipeline integrity tests; synthetic smoke results are never research evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = pipeline.load_config(pipeline.ROOT / "configs/experiments/birdsound9_v1.json")
        self.config.update(protocol_id="synthetic_smoke_only", output=str(self.root / "out"),
                           annotation_manifest=str(self.root / "annotations.jsonl"),
                           epochs=1, seeds=[42], calibration_windows=9)
        self.config["recipes"] = {"smoke": self.config["recipes"]["dscnn_fusion_std"]}
        self.rows = []
        t = np.arange(16000) / 16000
        for split_id, split in enumerate(("train", "validation", "test")):
            for label_id, label in enumerate(self.config["labels"]):
                identity = f"{split}_{label_id}"
                path = self.root / f"{identity}.wav"
                sf.write(path, .15 * np.sin(2 * np.pi * (200 + label_id * 130 + split_id * 7) * t), 16000)
                self.rows.append(dict(sample_id=identity, path=str(path), recording_id=identity,
                    session_id=identity, source="synthetic", split=split, label=label,
                    slice_indices=[0], annotation="verified_target_absence" if label == "Other" else "reviewed_target",
                    verified_absent_targets=self.config["labels"][:-1], reviewed_slice_indices=[0],
                    reviewer="synthetic test fixture; no scientific use"))
        self.save()

    def save(self):
        Path(self.config["annotation_manifest"]).write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_absence_and_leakage_gates(self):
        self.assertTrue(pipeline.audit(self.config)["ready"])
        self.rows[8]["verified_absent_targets"] = []
        self.save()
        self.assertFalse(pipeline.audit(self.config)["ready"])
        self.rows[8]["verified_absent_targets"] = self.config["labels"][:-1]
        self.rows[9]["path"] = self.rows[0]["path"]
        self.save()
        self.assertTrue(any("duplicate" in e for e in pipeline.audit(self.config)["errors"]))

    def test_end_to_end(self):
        pipeline.prepare(self.config)
        directory, _ = pipeline.dataset(self.config)
        x, norm = pipeline.features(directory, "train", self.config["recipes"]["smoke"])
        np.testing.assert_allclose(x.mean(axis=(0, 1, 2)), 0, atol=1e-5)
        self.assertEqual(x.shape, (9, 32, 40, 2))
        pipeline.train(self.config, "smoke", 42)
        pipeline.evaluate(self.config, "smoke", 42)
        dest = Path(self.config["output"]) / "runs/smoke/seed_42"
        self.assertTrue((dest / "INT8.json").is_file(), (dest / "INT8_failure.json").read_text()
                        if (dest / "INT8_failure.json").exists() else "INT8 report missing")
        self.assertEqual(pipeline.read(dest / "INT8.json")["int8"]["output"]["shape_signature"][-1], 9)
        pipeline.evaluate(self.config, "smoke", 42)
        pipeline.report(self.config)
        self.assertEqual(len(pipeline.read(Path(self.config["output"]) / "summary.json")), 6)
        from int8_inference import FeatureInputSpec
        self.assertEqual(FeatureInputSpec.for_feature("LogMel").class_count, 8)
        for architecture in ("ds_cnn", "cnn", "mlp_bn"):
            recipe = dict(self.config["recipes"]["smoke"], architecture=architecture)
            self.assertEqual(pipeline.make_model(recipe, (32, 40, 2), 9).output_shape[-1], 9)
        with (directory / "train_label.npy").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            pipeline.dataset(self.config)


if __name__ == "__main__":
    unittest.main()
