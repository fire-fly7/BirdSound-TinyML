"""Integration boundaries that prevent reset/stateful or normalization mismatches."""
import copy
import tempfile
import unittest
from pathlib import Path
import training_dataset_registry as registry
from frontend_runtime import contract,write_contract,load_contract
from feature_frontends import resolve
from research_pipeline import read,load_config

class ChainTests(unittest.TestCase):
    def test_active_and_reset_profiles_are_independent(self):
        active=registry.load_profile()
        reset=registry.load_profile('configs/datasets/pcen_reset_v2.json')
        self.assertEqual(active['pcen_mode'],'recording_stateful')
        for feature in ('LogMel','PCEN','MFCC'):
            a,b=registry.dataset_dirs(feature,active),registry.dataset_dirs(feature,reset)
            for role in a:
                self.assertTrue(a[role].is_dir())
                self.assertEqual(a[role]==b[role],feature!='PCEN')
        self.assertEqual(resolve({},'PCEN')['kind'],'PCEN')

    def test_state_contract_matches_actual_channels_and_normalization(self):
        dirs={f:registry.dataset_dirs(f) for f in ('LogMel','PCEN')}
        value=contract(dirs,['LogMel','PCEN'],[[2.,3.],[4.,5.]])
        self.assertEqual([s['kind'] for s in value['feature_specs']],['LogMel','PCENStateful'])
        self.assertEqual(value['normalization'],[[2.,3.],[4.,5.]])
        with self.assertRaises(ValueError):contract(dirs,['PCEN'],[[0.,0.]])

    def test_checkpoint_contract_is_hash_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'model.h5';p.write_bytes(b'original')
            value=write_contract(p,dict(channels=['PCEN']))
            self.assertEqual(load_contract(p),value)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):load_contract(p)

    def test_all_new_dimension_and_stage_specs_are_stateful(self):
        configs=list((registry.ROOT/'configs/experiments').glob('*_pcen_stateful_v2.json'))
        self.assertEqual(len(configs),4)
        for path in configs:
            config=load_config(path)
            for name,supplied in config.get('feature_specs',{}).items():
                if name.startswith('PCEN'):self.assertEqual(resolve(config,name)['kind'],'PCENStateful')
            self.assertNotEqual(config['annotation_manifest'],'exports/birdsound9_v1/annotations.jsonl')

if __name__=='__main__':unittest.main()
