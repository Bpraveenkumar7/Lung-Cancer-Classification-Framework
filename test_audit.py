import tempfile
import unittest
import numpy as np
import pandas as pd
from fit_stack import fit_stack, SCORES
from pathlib import Path
from pipeline_audit import audit, froc_export
from ratings_benchmark import partition

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def file(self,name,contents):
        path=self.root/name
        path.write_text(contents)
        return path

    def test_repeated_scan_leakage(self):
        mapping=self.file("map.csv","seriesuid,patient_id\na,p1\nb,p2\nc,p2\nd,p3\n")
        rows=["seriesuid,stage,role"]
        for stage in ["detection","segmentation","classification"]:
            rows.extend([f"a,{stage},train",f"b,{stage},test"])
        log=self.file("log.csv","\n".join(rows))
        self.assertTrue(audit(log,mapping)["passed"])
        log.write_text(log.read_text()+"\nc,detection,validation")
        self.assertFalse(audit(log,mapping)["passed"])
        self.assertEqual(audit(log,mapping)["stage_development_intersections_with_final_test"]["detection"],1)

    def test_zero_proposal_scan_and_missing_run(self):
        expected=self.file("list.csv","seriesuid\na\nb\n")
        ledger=self.file("ledger.csv","seriesuid,status\na,complete\nb,complete\n")
        cand=self.file("c.csv","seriesuid,coordX,coordY,coordZ,probability\na,1,2,3,.8\n")
        self.assertEqual(froc_export(ledger,cand,expected,self.root/"out")["no_proposals"],1)
        ledger.write_text("seriesuid,status\na,complete\n")
        with self.assertRaises(ValueError):
            froc_export(ledger,cand,expected,self.root/"out")
    def test_disjoint_stack_and_test_label_isolation(self):
        rng=np.random.default_rng(5)
        rows=[]
        for role in ["stack_fit","calibration","threshold","test"]:
            for i in range(12):
                y=i%2
                rows.append([f"{role}{i}",f"unit{role}{i}",role,y,*(y+rng.normal(size=4))])
        scores=pd.DataFrame(rows,columns=["patient_id","unit_id","role","y",*SCORES])
        exposure=pd.DataFrame({"patient_id":["base"],"use":["train"]})
        a,pa=fit_stack(scores,exposure)
        scores.loc[scores.role=="test","y"]=1-scores.loc[scores.role=="test","y"]
        b,pb=fit_stack(scores,exposure)
        self.assertEqual(a["locked_threshold"],b["locked_threshold"])
        np.testing.assert_array_equal(pa.score,pb.score)
        exposure.loc[0,"patient_id"]="test0"
        with self.assertRaises(ValueError):
            fit_stack(scores,exposure)

    def test_deterministic_partition(self):
        self.assertEqual(partition("example"),partition("example"))

if __name__=="__main__":
    unittest.main()
