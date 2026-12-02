"""Synthetic-only nine-class stage training and strict-INT8 regression."""
from pathlib import Path
import numpy as np
from test_research_pipeline import PipelineTests
import research_pipeline as pipeline


class StagedPipelineTests(PipelineTests):
    def setUp(self):
        super().setUp()
        self.config["recipes"] = {stage:dict(architecture="staged_fusion",
            features=["LogMel","PCEN"],standardize=True,fusion_stage=stage)
            for stage in ("input","block2","decision")}

    def test_end_to_end(self):
        pipeline.prepare(self.config)
        pipeline.train(self.config,None,42)
        pipeline.evaluate(self.config,None,42)
        self.assertEqual(pipeline.report(self.config)["rows"],18)
        for stage in self.config["recipes"]:
            directory=Path(self.config["output"])/f"runs/{stage}/seed_42"
            result=pipeline.read(directory/"INT8.json")
            self.assertTrue(result["int8"]["strict_int8"])
            self.assertEqual(result["int8"]["output"]["shape_signature"][-1],9)
            scores=np.load(directory/"validation_FP32_scores.npy")
            np.testing.assert_allclose(scores.sum(axis=1),1,atol=1e-6)
