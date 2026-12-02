import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.signal import savgol_filter
from run_fusion_stages_8class import Wrapper, combine, paired


class Capture:
    def predict(self, x):
        self.values.append(x)
        return np.full((len(x),8),1/8,dtype=np.float32),dict(samples=len(x),values=x.size,
            clipped_low=0,clipped_high=0,inference_seconds=.01)


class WrapperTests(unittest.TestCase):
    def test_evaluation_matches_training_transform_across_chunks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            dirs={f:{"xeno":root/f} for f in ("LogMel","PCEN")}
            rng=np.random.default_rng(42)
            for feature in dirs:
                dirs[feature]["xeno"].mkdir()
                np.save(dirs[feature]["xeno"]/"validation_data.npy",rng.normal(size=(515,32,40)).astype(np.float32))
            reference=np.load(dirs["LogMel"]["xeno"]/"validation_data.npy",mmap_mode="r")
            norm=[[1.,2.],[.5,3.]]
            for pair in ("pcen","delta","duplicate"):
                capture=Capture();capture.values=[]
                scores,stats=Wrapper(capture,dirs,"xeno",pair,norm).predict(reference)
                expected=combine(paired(dirs,"xeno","validation_data.npy",pair),norm)
                np.testing.assert_allclose(np.concatenate(capture.values),expected,atol=1e-6)
                self.assertEqual(scores.shape,(515,8))
                self.assertEqual(stats["samples"],515)
            reference._mmap.close()
