import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dataset_processing"))
from sync_pcen_stateful_external import feature_chunks,recording_name
from feature_frontends import resolve,extract,extract_recording

class SyncTests(unittest.TestCase):
    def test_batched_filter_matches_stream_across_batch_and_gap_boundaries(self):
        wave=np.random.default_rng(42).normal(0,.02,70*16000).astype(np.float32)
        seconds=[1,3,63,64,69];outputs={k:[] for k in ("LogMel","PCEN","PCENStateful")};seen=[]
        for indices,features in feature_chunks(wave,seconds):
            seen.extend(indices)
            for kind in outputs:outputs[kind].append(features[kind])
        self.assertEqual(seen,seconds)
        np.testing.assert_allclose(np.concatenate(outputs["PCENStateful"]),
            extract_recording(wave,resolve({},"PCENStateful"),seconds),atol=2e-6,rtol=2e-6)
        segments=np.stack([wave[s*16000:(s+1)*16000] for s in seconds])
        for kind in ("LogMel","PCEN"):
            np.testing.assert_allclose(np.concatenate(outputs[kind]),extract(segments,resolve({},kind)),atol=2e-5,rtol=2e-6)

    def test_clip_identity_timestamp(self):
        self.assertEqual(recording_name("SSW_007_20170225_110009Z_1785_1790.ogg"),("SSW_007_20170225_110009Z",1785))
        with self.assertRaises(ValueError):recording_name("SSW_007_0_6.ogg")

if __name__=="__main__":unittest.main()
