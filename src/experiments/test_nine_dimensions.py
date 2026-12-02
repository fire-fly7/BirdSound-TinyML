"""Variable frontend equivalence, human-review provenance and nine-class end-to-end tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import soundfile as sf
from test_research_pipeline import PipelineTests
import research_pipeline as pipeline
from feature_frontends import resolve, extract
from other_review import build, import_review


class FrontendTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        sys.path.insert(0, str(pipeline.ROOT / "src/dataset_processing"))
        from data_sugment_MFCC import features_for_segments
        wave = np.random.default_rng(42).normal(0, .03, (2, 16000)).astype(np.float32)
        for kind in ("LogMel", "PCEN", "MFCC"):
            new = extract(wave, resolve({}, kind))
            old = features_for_segments(wave, kind.lower())
            np.testing.assert_allclose(new, old, rtol=2e-6, atol=2e-5)

    def test_invalid_and_cepstral_fusion(self):
        with self.assertRaises(ValueError):
            resolve({"feature_specs":{"bad":dict(kind="MFCC", mel_bands=16, coefficients=20)}}, "bad")
        with self.assertRaises(ValueError):
            resolve({}, "../LogMel")


class DimensionPipelineTests(PipelineTests):
    def setUp(self):
        super().setUp()
        self.config["feature_specs"] = {
            "LogMel16":dict(kind="LogMel", mel_bands=16),
            "PCEN80":dict(kind="PCEN", mel_bands=80),
            "MFCC13":dict(kind="MFCC", mel_bands=128, coefficients=13)}
        self.config["recipes"] = {f"smoke_{name}":dict(architecture="ds_cnn", features=[name], standardize=True)
                                   for name in self.config["feature_specs"]}
        self.config["required_splits"] = ["train", "validation", "test"]
        self.config["class_balance"] = True
        # A second, two-window source for class zero checks class AND recording balancing.
        extra = self.root / "extra_train_source.wav"
        t = np.arange(32000)/16000
        sf.write(extra, .12*np.sin(2*np.pi*2317*t), 16000)
        row = dict(self.rows[0], sample_id="extra_train", recording_id="extra_train",
                   session_id="extra_train", path=str(extra), slice_indices=[0, 1])
        self.rows.append(row)
        self.save()

    def test_end_to_end(self):
        pipeline.prepare(self.config)
        pipeline.train(self.config, None, 42)
        pipeline.evaluate(self.config, None, 42)
        result = pipeline.report(self.config)
        self.assertEqual(result["rows"], 18)
        for name in self.config["recipes"]:
            report = pipeline.read(Path(self.config["output"]) / f"runs/{name}/seed_42/INT8.json")
            self.assertEqual(report["int8"]["output"]["shape_signature"][-1], 9)
            self.assertTrue(report["int8"]["strict_int8"])
            training = pipeline.read(Path(self.config["output"]) / f"runs/{name}/seed_42/training.json")
            weights = list(training["class_training_weight_totals"].values())
            np.testing.assert_allclose(weights, weights[0], rtol=1e-6)

    def test_required_test_class_gate(self):
        self.rows = [r for r in self.rows if not (r["split"] == "test" and r["label"] == "Other")]
        self.save()
        self.assertFalse(pipeline.audit(self.config)["ready"])

    def test_review_roundtrip_and_rejection(self):
        for row in self.rows:
            if row["label"] == "Other":
                row.update(annotation="pending", split="unassigned", session_id="", slice_indices=[])
        self.save()
        metadata = [dict(id=row["recording_id"], local_file=row["path"], cnt="synthetic",
                         loc=row["recording_id"], date="2000-01-01", lat=0, lng=0)
                    for row in self.rows if row["label"] == "Other"]
        (self.root / "metadata.jsonl").write_text("".join(json.dumps(r)+"\n" for r in metadata), encoding="utf-8")
        self.config["require_review_evidence"] = True
        pack = self.root / "review_pack"
        result = build(self.config, pack)
        self.assertEqual(result["windows"], 3)
        decision = pipeline.read(pack / "review_template.json")
        decision.update(reviewer="synthetic test fixture only", reviewed_at="2026-11-13T00:00:00Z")
        for row in decision["decisions"]:
            row.update(decision="absent", verified_absent_targets=[])
        path = self.root / "decisions.json"
        pipeline.write(path, decision)
        with self.assertRaises(ValueError):
            import_review(self.config, pack, path)
        for row in decision["decisions"]:
            row["verified_absent_targets"] = self.config["labels"][:-1]
        pipeline.write(path, decision)
        result = import_review(self.config, pack, path)
        self.assertTrue(result["ready"], result)
        decision["decisions"][0]["decision"] = "present"
        pipeline.write(path, decision)
        excluded = import_review(self.config, pack, path)
        self.assertFalse(excluded["ready"])
        self.assertEqual(excluded["imported_recordings"], 2)
        decision["decisions"][0]["decision"] = "absent"
        pipeline.write(path, decision)
        self.assertTrue(import_review(self.config, pack, path)["ready"])
        rows = [json.loads(line) for line in Path(self.config["annotation_manifest"]).read_text(encoding="utf-8").splitlines()]
        original_seconds = next(r for r in rows if r["label"] == "Other")["slice_indices"][:]
        other = next(r for r in rows if r["label"] == "Other")
        other["slice_indices"] = [99]
        other["reviewed_slice_indices"] = [99]
        Path(self.config["annotation_manifest"]).write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        self.assertFalse(pipeline.audit(self.config)["ready"])
        other["slice_indices"] = original_seconds
        other["reviewed_slice_indices"] = original_seconds
        Path(self.config["annotation_manifest"]).write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        evidence = next((Path(self.config["output"]) / "review_imports").glob("*.json"))
        evidence.write_text("{}", encoding="utf-8")
        self.assertFalse(pipeline.audit(self.config)["ready"])


if __name__ == "__main__":
    unittest.main()
