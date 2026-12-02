"""Synthetic checks for source filtering, grouped split and active-profile integrity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dataset_processing"))
from prepare_birdset_focal8 import eligible,event_windows,split_records,CODES
import training_dataset_registry as registry


class MigrationTests(unittest.TestCase):
    def test_filtering(self):
        rows=[dict(id=i,filepath=f"XC{i}.ogg",ebird_code=CODES[0],ebird_code_secondary=[],
                   detected_events=[[0.,1.]],recordist="tester") for i in range(7)]
        rows[2]["ebird_code_secondary"]=[CODES[1]]
        rows[3]["detected_events"]=[]
        rows[4]["recordist"]=""
        kept,reasons=eligible(rows,{"0"},{"1"})
        self.assertEqual({r["recording_id"] for r in kept},{"5","6"})
        self.assertEqual(reasons["db3v_overlap"],1)
        self.assertEqual(reasons["other_target_secondary_label"],1)

    def test_event_selection(self):
        self.assertEqual(event_windows([[1.25,1.8]],3),[1])
        self.assertEqual(event_windows([[2.,4.]],3),[2])
        self.assertEqual(event_windows([[float("nan"),1.]],3),[])
        selected=event_windows([[0.,20.]],20,limit=8)
        self.assertEqual(len(selected),8)
        self.assertEqual(len(set(selected)),8)

    def test_recordist_disjoint(self):
        rows=[dict(label=label,recordist=f"recordist {i}",recording_id=f"{label}_{i}")
              for label in range(8) for i in range(25)]
        split=split_records(rows)
        self.assertFalse({r["recordist"] for r in split["train"]}&{r["recordist"] for r in split["validation"]})
        self.assertEqual({r["label"] for r in split["validation"]},set(range(8)))

    def test_profile_integrity_and_legacy_access(self):
        previous=registry.ACTIVE_PATH
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            try:
                registry.ACTIVE_PATH=root/"active.json"
                with self.assertRaises(FileNotFoundError):registry.load_profile()
                self.assertEqual(registry.load_profile('legacy')['dataset_id'],'xeno8_legacy')
                manifest=root/"manifest.json";manifest.write_text("{}")
                profile=dict(dataset_id="synthetic_only",labels=registry.CONTRACT["labels"],
                    feature_dirs={f:str(root/f) for f in ("LogMel","PCEN","MFCC")},
                    manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
                registry.ACTIVE_PATH.write_text(json.dumps(profile))
                self.assertEqual(registry.load_profile()["dataset_id"],"synthetic_only")
                self.assertEqual(registry.load_profile("legacy")["dataset_id"],"xeno8_legacy")
                manifest.write_text('{"changed":true}')
                with self.assertRaises(ValueError):registry.load_profile()
            finally:registry.ACTIVE_PATH=previous
