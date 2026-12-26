"""Direct numerical checks of the motion identities. No network, simulator or replay."""
from pathlib import Path
import json
import math
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import motion_certificate as cert
from motion_certificate import repeatable as rule


def dot(x,y):
    return float((x*y).sum())


def measured(x,y,z):
    """Four raw formulas, independent of the Gram construction."""
    eps=1.e-5
    variance=float(z.var())+eps
    step,prior=z-y,y-x
    s=dot(step,step)
    old=dot(prior,prior)
    critical=len(z)/(2*math.pi*math.e)
    e=s/(2.*len(z)*variance+eps)
    bend=step-prior
    j=math.sqrt(dot(bend,bend)+eps)/(math.sqrt(s+eps)+.001)
    h=abs(variance-critical)/critical
    c=dot(step,prior)/math.sqrt(s*old+eps**2)
    t=math.acos(min(.999,max(-.999,c)))/math.pi
    return np.asarray([e,j,h,t])


def orthogonal(v,*others):
    v=v-v.mean()
    if others:
        x=others[0]
        v=v-x*(dot(x,v)/dot(x,x))
    if len(others)>1:
        y=others[1]-x*(dot(x,others[1])/dot(x,x))
        v=v-y*(dot(y,v)/dot(y,y))
    return v/math.sqrt(dot(v,v))


class Motion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zones=json.loads((cert.BOARD/"zones.json").read_bytes())
        cls.scale=cls.zones["scale"]
        cls.data=cert.report()

    def test_input_bands_and_all_variance_branches(self):
        self.assertIn(cert.lean(self.data),(ROOT/"formal/Motion.lean").read_text(encoding="utf8"))
        for row in self.data["records"].values():
            self.assertEqual(set(row["checks"]),{"00","01","10","11"})
            for c in row["checks"].values():
                self.assertTrue(c["left"][1]<c["right"][0] or c["right"][1]<c["left"][0])
                self.assertGreater(c["gap"],0)

    def test_all_six_constructions(self):
        for seed in cert.FITS:
            target=self.zones["camera"][seed]["point"]
            backup=target.copy()
            for change in (30,47):
                rng=np.random.default_rng(int(seed))
                reference,p=rule.proposed(target,self.scale,change=change)
                self.assertEqual(target,backup)
                self.assertEqual([k for k,(a,b) in enumerate(zip(target,reference),1) if a!=b],[change])
                self.assertEqual(p["free_dimensions"],92)
                self.assertGreater(p["adjustable_fraction"],.46)
                self.assertGreaterEqual(reference[change-1],self.zones["lower"][change-1])
                self.assertLessEqual(reference[change-1],self.zones["upper"][change-1])
                v=p["radius2"]
                x=orthogonal(rng.standard_normal(96))*math.sqrt(v)
                y=p["alpha"]*x+orthogonal(rng.standard_normal(96),x)*math.sqrt(v-p["lag1"]**2/v)
                for step in range(24):
                    delta=orthogonal(rng.standard_normal(96),x,y)*math.sqrt(p["free2"])
                    anchor=p["alpha"]*y+p["gamma"]*(x-p["alpha"]*y)
                    z=anchor+delta
                    self.assertAlmostEqual(dot(z,z),v,places=8)
                    self.assertAlmostEqual(dot(y,z),p["lag1"],places=8)
                    self.assertAlmostEqual(dot(x,z),p["lag2"],places=8)
                    self.assertAlmostEqual(float(z.mean()),0.,places=10)
                    np.testing.assert_allclose(measured(x,y,z),p["values"],rtol=0.,atol=2.e-10)
                    # Two opposite innovations produce different admissible states.
                    np.testing.assert_allclose(measured(x,y,anchor-delta),p["values"],rtol=0.,atol=2.e-10)
                    self.assertGreater(dot(delta,delta),0.)
                    x,y=y,z

    def test_bad_inputs(self):
        target=self.zones["camera"]["101"]["point"]
        for row,bad in ((24,0.),(24,3.),(30,-.5),(45,1.),(45,math.nan),(47,0.)):
            p=target.copy()
            p[row-1]=bad
            with self.assertRaises(ValueError):
                rule.plan(p,self.scale)
        with self.assertRaises(ValueError):
            rule.plan(target,self.scale,change=24)
        with self.assertRaises(ValueError):
            rule.plan(target,self.scale,width=3)


if __name__=="__main__":
    unittest.main()
