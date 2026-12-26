"""Tests for exact bounds on each constant operating point. No neural model."""
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("constant_targets",ROOT/"scripts/constant_targets.py")
ct=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


class FixedTargetTests(unittest.TestCase):
    def test_bound_is_inclusive(self):
        edge=ct.interval(-1,1,0,100000)
        self.assertTrue(edge["held"] and edge["possible"])
        outside=ct.interval(-1,math.nextafter(1,2),0,100000)
        self.assertFalse(outside["held"] or outside["possible"])

    def test_distinct_point_would_help_synthetic_trace(self):
        r=ct.interval(-3,-1,0,100000)
        self.assertEqual((r["held"],r["possible"]),(False,True))
        self.assertEqual(r["midpoint"],-2.)
        self.assertEqual(r["optimum"],1/100000)

    def test_small_integer_grid(self):
        # Double all coordinates to include every possible midpoint.
        for lo in range(-3,4):
            for hi in range(lo,4):
                for radius in [1,2,3]:
                    best=min(max(abs(k-2*lo),abs(k-2*hi)) for k in range(-8,9))
                    r=ct.interval(lo,hi,0,1,Fraction(radius))
                    self.assertEqual(2*r["optimum"],best)
                    self.assertEqual(r["possible"],best<=2*radius)

    def test_rejects_invalid_data(self):
        for args in [(1,0,0,1),(0,1,0,0),(0,1,0,-1),(0,1,math.nan,1),
                     (0,math.inf,1,1),(False,1,0,1)]:
            with self.assertRaises(ValueError):
                ct.interval(*args)

    def test_checked_data_and_pooled_intersection(self):
        raw=(ct.BOARD/"zones.json").read_bytes()
        assets=ct.assets(raw)
        for name,body in assets.items():
            self.assertEqual((ct.BOARD/name).read_bytes(),body.encode("utf8"))
        data=json.loads(assets["centres.json"])["groups"]
        for key in ("camera","mixed","pooled"):
            for f in data[key]["fits"].values():
                self.assertEqual(f["held"],f["possible"])
        self.assertEqual(len(data["camera"]["held"]),38)
        allrows=data["pooled"]
        self.assertEqual([len(allrows[k]) for k in ("held","within","both")],[30,29,26])
        self.assertEqual(set(allrows["held"])-set(allrows["within"]),{1,4,12,44})
        self.assertEqual(set(allrows["within"])-set(allrows["held"]),{27,28,45})
        self.assertEqual(sum(f["n"] for f in allrows["fits"].values()),32400)

    def test_incompatible_centres_across_tests(self):
        # Two constant streams need not admit a single constant together.
        self.assertTrue(ct.interval(1,1,0,1)["possible"])
        self.assertTrue(ct.interval(2,2,0,1)["possible"])
        self.assertFalse(ct.interval(1,2,0,1)["possible"])

    def test_rejects_different_reference_and_bad_counts(self):
        z=json.loads((ct.BOARD/"zones.json").read_bytes())
        z["mixed"]["101"]["point"][2]+=1
        with self.assertRaises(ValueError):
            ct.validate(z)
        z=json.loads((ct.BOARD/"zones.json").read_bytes())
        z["camera"]["303"]["above"][4]+=1
        with self.assertRaises(ValueError):
            ct.validate(z)


if __name__=="__main__":
    unittest.main()
