"""Synthetic-only checks: no confirmation model scores are opened by these tests."""
from pathlib import Path
import sys
import unittest
import tempfile
import hashlib
import json
from unittest import mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dataset_processing'))
from audit_birdset_public_expansion import original_clip,resampling_group
from prepare_public_soundscapes_v3 import context_chunks
import prepare_public_soundscapes_v3 as preparation
from feature_frontends import resolve,extract_recording
from public_soundscape_metrics import evaluate,support_presence_threshold
from paired_seed_statistics import exact_seed_sign_flip,holm_adjust,paired_seed_group_bootstrap,ranked_ap_template,ranked_weighted_ap
from evaluate_public_soundscapes_v3 import pool_windows

class PublicProtocolTests(unittest.TestCase):
    def fixture(self):
        y=np.zeros((4,8),dtype=bool);y[0,0]=True;y[1,1]=True
        p=np.full((4,8),.01);p[0,0]=.9;p[1,1]=.9;p[2,2]=.9;p[3,3]=.9
        return y,p

    def test_negative_clips_are_scored_in_map_and_false_alarm(self):
        y,p=self.fixture();r=evaluate(y,p,[True,True,False,False],threshold=.5,
            strata=['target_positive','target_positive','non_target_birds','no_bird_annotation'])
        self.assertEqual(r['positive_top1_hit'],1.)
        self.assertEqual(r['negative_samples'],2)
        self.assertEqual(r['support_fixed_operating_point']['test_false_positive_rate'],1.)
        self.assertEqual(r['supported_classes'],[0,1])
        self.assertEqual(r['supported_macro_ap'],1.)

    def test_constant_scores_have_prevalence_ap(self):
        y,_=self.fixture();r=evaluate(y,np.full((4,8),.125),[True,True,False,False])
        self.assertEqual(r['supported_macro_ap'],.25)

    def test_threshold_uses_support_and_ties_preserve_recall(self):
        y,p=self.fixture();t=support_presence_threshold(y,p)
        self.assertEqual(t['positive_support_clips'],2)
        self.assertEqual(t['support_presence_recall'],1.)
        self.assertFalse(t['class_recall_guaranteed'])

    def test_five_seeds_cannot_produce_exact_two_sided_point05(self):
        self.assertEqual(exact_seed_sign_flip([1]*5)['two_sided_exact_p'],2/32)
        self.assertEqual(exact_seed_sign_flip([1]*9)['two_sided_exact_p'],2/512)
        self.assertEqual(exact_seed_sign_flip([0]*9)['two_sided_exact_p'],1.)
        np.testing.assert_allclose(holm_adjust([.03,.04]),[.06,.06])

    def test_bootstrap_is_paired_at_seed_and_recording_group(self):
        y,p=self.fixture();a=np.stack([p,p])
        r=paired_seed_group_bootstrap(y,a,a,[0,0,1,1],[0,1],repetitions=20)
        self.assertEqual(r['lower'],0.)
        self.assertEqual(r['upper'],0.)
        self.assertEqual(r['statistical_groups'],2)

    def test_cached_weighted_ap_matches_reference_with_ties(self):
        from sklearn.metrics import average_precision_score
        rng=np.random.default_rng(42)
        for _ in range(10):
            y=rng.integers(0,2,100);scores=rng.integers(0,8,100)/8;weights=rng.integers(0,4,100)
            self.assertAlmostEqual(ranked_weighted_ap(ranked_ap_template(y,scores),weights),
                average_precision_score(y,scores,sample_weight=weights),places=12)

    def test_pow_segments_share_upstream_group(self):
        first=original_clip('Recording_1_Segment_03_005_010.ogg')[0]
        second=original_clip('Recording_1_Segment_04_000_005.ogg')[0]
        self.assertEqual(resampling_group('POW',first,{}),resampling_group('POW',second,{}))
        self.assertEqual(original_clip('HSN_003_20150708_085105_595_597.ogg')[1:],(595,597))

    def test_short_tail_pooling_uses_actual_duration(self):
        p=np.zeros((3,8));p[0,0]=1;p[1,1]=1;p[2,2]=1
        actual=pool_windows(p,[0,0,0],[1.,1.,.25],1)
        np.testing.assert_allclose(actual[0,:3],[1/2.25,1/2.25,.25/2.25])

    def test_public_chunked_pcen_preserves_history(self):
        wave=np.random.default_rng(42).normal(0,.01,7*16000).astype(np.float32)
        actual=np.concatenate([values['PCENStateful'] for _,values in context_chunks(wave,chunk_size=3)])
        expected=extract_recording(wave,resolve({},'PCENStateful'),range(7))
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)

    def test_reusing_ssw_audio_never_overwrites_original_with_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'new_raw';raw.mkdir()
            (raw/'source_inventory.json').write_text(json.dumps(dict(revision='synthetic',files={'SSW':[]})),encoding='utf-8')
            old=root/'src/row_dataset/BirdSet_SSW_stateful_v1/audio';old.mkdir(parents=True)
            name='SSW_unit.ogg';content=b'unchanged original audio';(old/name).write_bytes(content)
            (old.parent/'acquisition.json').write_text(json.dumps(dict(audio={name:dict(sha256=hashlib.sha256(content).hexdigest())})),encoding='utf-8')
            table=mock.Mock();table.to_pylist.return_value=[dict(filepath=name)]
            with mock.patch.object(preparation,'ROOT',root),mock.patch.object(preparation,'RAW',raw),\
                mock.patch('pyarrow.parquet.read_table',return_value=table),mock.patch('requests.get',side_effect=AssertionError('No download needed')):
                preparation.acquire(['SSW'])
            self.assertEqual((old/name).read_bytes(),content)
            metadata=json.loads((raw/'audio/SSW/acquisition.json').read_text(encoding='utf-8'))
            self.assertTrue(metadata['complete'])
            self.assertEqual(root/metadata['audio'][name]['relative_path'],old/name)

if __name__=='__main__':unittest.main()
