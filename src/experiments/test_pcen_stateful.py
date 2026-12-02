import unittest
import numpy as np
import librosa
from feature_frontends import resolve,extract,extract_recording
from pcen_stateful import StatefulPCEN,mel_spectrogram
from shared.deployment_contract import CONTRACT

class StatefulTests(unittest.TestCase):
    def setUp(self):
        self.spec=resolve({},"PCENStateful")
        self.wave=np.random.default_rng(42).normal(0,.03,(4,16000)).astype(np.float32)
        self.wave[1]*=.05

    def test_chunked_filter_equals_one_pass_over_same_mel_grid(self):
        mels=mel_spectrogram(self.wave,self.spec)
        p=CONTRACT["pcen"]
        expected=librosa.pcen(np.concatenate(mels,axis=1)*p["input_scale"],sr=16000,
            hop_length=CONTRACT["stft"]["hop_length"],gain=p["gain"],bias=p["bias"],power=p["power"],
            time_constant=p["time_constant"],eps=p["eps"],max_size=p["max_size"])
        stream=StatefulPCEN(self.spec)
        actual=np.concatenate([stream.process_mel(m,recording_id="a",second=i).T for i,m in enumerate(mels)],axis=1)
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)

    def test_first_window_legacy_equal_later_depends_on_history(self):
        legacy=extract(self.wave,resolve({},"PCEN"))
        carried=extract_recording(self.wave.ravel(),self.spec,[0,1,2,3])
        np.testing.assert_array_equal(carried[0],legacy[0])
        self.assertGreater(float(np.max(np.abs(carried[1]-legacy[1]))),.01)

    def test_boundary_and_gap_reset_no_cross_recording_leak(self):
        stream=StatefulPCEN(self.spec)
        stream.process_window(self.wave[0],recording_id="a",second=0)
        for rid,second in (("a",2),("b",3),("b",3),("b",1)):
            actual=stream.process_window(self.wave[1],recording_id=rid,second=second)
            self.assertTrue(stream.was_reset)
            expected=extract(self.wave[1:2],resolve({},"PCEN"))[0]
            np.testing.assert_array_equal(actual,expected)

    def test_sparse_selection_consumes_intervening_audio(self):
        dense=extract_recording(self.wave.ravel(),self.spec,[0,1,2,3])
        sparse=extract_recording(self.wave.ravel(),self.spec,[1,3])
        np.testing.assert_array_equal(sparse,dense[[1,3]])
        noisy=self.wave.copy();noisy[2]*=20
        altered=extract_recording(noisy.ravel(),self.spec,[1,3])
        np.testing.assert_array_equal(altered[0],sparse[0])
        self.assertFalse(np.allclose(altered[1],sparse[1]))

    def test_invalid_order_and_random_batches_rejected(self):
        with self.assertRaises(ValueError):extract(self.wave,self.spec)
        for order in ([2,1],[1,1],[-1],[4],[]):
            with self.assertRaises(ValueError):extract_recording(self.wave.ravel(),self.spec,order)

    def test_state_not_exposed_mutably(self):
        stream=StatefulPCEN(self.spec);stream.process_window(self.wave[0],recording_id="a",second=0)
        before=stream.state;copy=stream.state;copy[:]=0
        np.testing.assert_array_equal(stream.state,before)

    def test_preparation_pipeline_retains_source_boundaries(self):
        import soundfile as sf
        from pathlib import Path
        import test_research_pipeline as fixtures
        import research_pipeline as pipeline
        fixture=fixtures.PipelineTests(methodName="test_absence_and_leakage_gates")
        fixture.setUp()
        try:
            fixture.config["recipes"]={"smoke":dict(architecture="ds_cnn",features=["LogMel","PCENStateful"],standardize=True)}
            for row in fixture.rows:
                pcm,sr=sf.read(row["path"],dtype="float32")
                sf.write(row["path"],np.tile(pcm,3),sr)
                row["slice_indices"]=[0,2];row["reviewed_slice_indices"]=[0,2]
            fixture.save();pipeline.prepare(fixture.config)
            directory,_=pipeline.dataset(fixture.config)
            actual=np.load(directory/"train_PCENStateful.npy")
            pcm,_=librosa.load(fixture.rows[0]["path"],sr=16000,mono=True)
            np.testing.assert_allclose(actual[:2],extract_recording(pcm,self.spec,[0,2]),rtol=1e-6,atol=1e-6)
            packed,_=pipeline.features(directory,"train",fixture.config["recipes"]["smoke"])
            self.assertEqual(packed.shape,(18,32,40,2))
        finally:fixture.tearDown()

if __name__=="__main__":unittest.main()
