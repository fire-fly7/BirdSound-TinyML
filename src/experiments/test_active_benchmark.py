"""Verify bounded evaluation transforms preserve independent-window semantics."""
import unittest
import sys
from pathlib import Path
import numpy as np
from benchmark_active_training import NormalizedPredictor

class Echo:
    def predict(self,values):
        return values.mean(axis=1)[:,:8],dict(samples=len(values),values=values.size,
            clipped_low=0,clipped_high=0,inference_seconds=1.)

class TransformTests(unittest.TestCase):
    def test_new_frontends_match_legacy_extractor(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dataset_processing"))
        from data_sugment_MFCC import features_for_segments
        from feature_frontends import resolve,extract
        values=np.random.default_rng(42).normal(0,.01,(3,16000)).astype(np.float32)
        values[0]=0
        for kind in ("LogMel","PCEN","MFCC"):
            np.testing.assert_allclose(extract(values,resolve({},kind)),
                features_for_segments(values,kind.lower()),atol=1e-5,rtol=1e-5,err_msg=kind)

    def test_normalization_across_batch_boundary(self):
        values=np.arange(513*32*13,dtype=np.float32).reshape(513,32,13)
        original=values.copy()
        scores,stats=NormalizedPredictor(Echo(),"MFCC",[3.,2.]).predict(values)
        np.testing.assert_allclose(scores,((values-3.)/2.).mean(axis=1)[:,:8])
        np.testing.assert_array_equal(original,values)
        self.assertEqual(stats["samples"],513)

    def test_delta_uses_time_inside_each_window(self):
        values=np.broadcast_to(np.arange(32,dtype=np.float32)[None,:,None],(513,32,40)).copy()
        values[512]+=1000
        scores,_=NormalizedPredictor(Echo(),"DeltaLogMel",[0.,1.]).predict(values)
        np.testing.assert_allclose(scores[0],scores[512],atol=1e-5)
        self.assertTrue(np.all(scores>0))

if __name__=="__main__":unittest.main()
