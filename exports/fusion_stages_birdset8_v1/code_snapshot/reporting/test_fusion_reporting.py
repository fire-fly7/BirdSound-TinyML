import unittest
from report_birdset_fusion import per_class_rows

def report(matrix,samples):
    metrics=dict(confusion_matrix=matrix,samples=samples)
    return dict(source=dict(recording_level=metrics),db3v=dict(pooled=dict(source_recording_level=metrics)),
        ssw=dict(globally_singleton_clip_level=metrics))

class ReportTests(unittest.TestCase):
    def test_class_metrics_and_sample_units(self):
        rows=per_class_rows(report([[3,1],[2,4]],10),["a","b"],"single","test","single","FP32")
        self.assertEqual(len(rows),6)
        self.assertEqual(rows[0]["support"],4)
        self.assertAlmostEqual(rows[0]["f1"],2/3)
        self.assertAlmostEqual(rows[1]["f1"],8/11)
        for dataset in ("source","db3v","ssw_singleton"):
            self.assertEqual(sum(r["support"] for r in rows if r["dataset"]==dataset),10)

    def test_unsupported_class_is_flagged(self):
        rows=per_class_rows(report([[2,1],[0,0]],3),["a","b"],"single","test","single","INT8")
        self.assertFalse(rows[1]["supported_macro_member"])
        self.assertEqual(rows[1]["f1"],0)

    def test_support_mismatch_fails(self):
        with self.assertRaises(ValueError):
            per_class_rows(report([[3,1],[2,4]],11),["a","b"],"single","test","single","FP32")

if __name__=="__main__":unittest.main()
