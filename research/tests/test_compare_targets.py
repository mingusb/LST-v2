"""Original and proposed references must be scored on the same scenes."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("compare_targets",ROOT/"scripts/compare_targets.py")
targets=importlib.util.module_from_spec(spec)
spec.loader.exec_module(targets)


def sample():
    return dict(reference=[0.]*50,requested=[0.]*50,scale=[1.]*50,
        operating=dict(n=32,worst=[0.]*50),stationary=dict(n=32,worst=[0.]*50))


class ProposedTargets(unittest.TestCase):
    def test_worst_observation_counts_even_in_another_scene(self):
        p=sample()
        p["requested"][29]=.25
        p["requested"][46]=.5
        p["operating"]["worst"][29]=.25
        q=deepcopy(p)
        q["warmup_max"]=1.25
        q["stationary"]["worst"][46]=.5
        result=targets.target_comparison([p,q])
        self.assertEqual(result["changed"],[30,47])
        self.assertEqual(result["gained"],[30])
        self.assertEqual(result["lost"],[47])
        self.assertEqual(result["tight"],49)
        self.assertEqual(len(result["joint"]),48)
        self.assertEqual(result["warmup_max"],1.25)
        self.assertEqual(result["worst"][46],.5)

    def test_tolerance_is_inclusive(self):
        p=sample()
        for key in ("operating","stationary"):
            p[key]["worst"][:2]=[1.e-5,math.nextafter(1.e-5,1.)]
        r=targets.target_comparison([p])
        self.assertEqual(r["changed"],[])
        self.assertIn(1,r["joint"])
        self.assertNotIn(2,r["tight_rows"])

    def test_reject_mismatched_references_unpaired_or_nonfinite(self):
        with self.assertRaises(ValueError):
            targets.target_comparison([])
        for key in ("reference","scale","requested"):
            q=sample()
            q[key][3]=.04
            with self.assertRaises(ValueError):
                targets.target_comparison([sample(),q])
        for value in (1.e-8,-1,math.inf,math.nan):
            q=sample()
            q["stationary"]["worst"][4]=value
            with self.assertRaises(ValueError):
                targets.target_comparison([q])
        q=sample()
        q["stationary"]["n"]-=1
        with self.assertRaises(ValueError):
            targets.target_comparison([q])
        q=sample()
        q["scale"][0]=0.
        with self.assertRaises(ValueError):
            targets.target_comparison([q])


if __name__=="__main__":
    unittest.main()
