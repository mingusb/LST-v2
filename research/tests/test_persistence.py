"""Checks of exact radius comparisons and sequence ordering on synthetic scalars."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_persistence import analyse,combine,outside


class TimeBounds(unittest.TestCase):
    def test_closed_band(self):
        a=np.asarray([.5,np.nextafter(.5,0.),np.nextafter(.5,1.)])
        self.assertEqual(outside(a,0,50000).tolist(),[False,False,True])
        self.assertEqual(outside(0,a,25000,2).tolist(),[False,False,True])
        self.assertFalse(outside(.5,0.,50000.))
        self.assertTrue(outside(1e-5,0.,1.)) # the stored binary64 value exceeds 1/100000

    def test_exact_boundaries(self):
        for k in (1,2):
            for scale in (.01,.2,.5,1.,100.,100000.):
                delta=scale*k/100000
                for a in (0.,1.,-delta,.75*delta,1e8):
                    centre=a+delta
                    arr=np.array([np.nextafter(centre,-np.inf),centre,np.nextafter(centre,np.inf)])
                    expected=[abs(Fraction(float(b))-Fraction(a))>Fraction(scale)*k/100000 for b in arr]
                    self.assertEqual(outside(a,arr,scale,k).tolist(),expected)

    def test_trajectory_boundary_and_gradual_drift(self):
        ref=np.zeros(50)
        scale=np.full(50,100000.)
        x=np.zeros((2,6,50))
        x[1,:,0]=100. # Separate constants work, with no inter-sequence jump counted.
        x[0,:,1]=np.arange(6) # Consecutive bands meet but the full intersection is empty.
        x[1,0,2]=-4. # First reading violates the band, later readings have settled.
        x[0,:,3]=np.tile([-1.,1.],3)
        summary=analyse(x,ref,scale)
        self.assertEqual(summary["transitions"],10)
        self.assertEqual(summary["noCentre"][:4],[0,1,1,0])
        self.assertEqual(summary["lateNoCentre"][:4],[0,0,0,0])
        self.assertEqual(summary["adjacent"][:4],[0,0,1,0])
        self.assertEqual(summary["affected"][:4],[1,1,1,0])
        self.assertEqual(summary,combine([analyse(row[None],ref,scale) for row in x]))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            outside(1.,0.,0.)
        with self.assertRaises(ValueError):
            outside(np.nan,0.,1.)
        with self.assertRaises(ValueError):
            analyse(np.zeros((1,1,50)),np.zeros(50),np.ones(50))


if __name__=="__main__":
    unittest.main()
