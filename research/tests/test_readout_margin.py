"""Independent checks for the circular decision made in Bearing.lean."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import readout_margin as audit


class Bearings(unittest.TestCase):
    def test_ties_and_wrap(self):
        w=audit.W
        pairs=np.array([[-w,w],[0,w],[-w,0],[-2*w,w],[-w,-2*w],
                        [-1,2*w-1],[1,w],[2*w-1,w],[w,-w]])
        self.assertEqual(audit.margin(pairs).tolist(),[w,0,0,0,0,1,-1,-1,-w])
        with self.assertRaises(ValueError):
            audit.margin(np.array([[-w,2*w+1]]))

    def test_rotation(self):
        shifts=np.deg2rad(np.array([-179.2,0,178,780]))
        truth=np.stack((shifts,shifts+np.pi),1)
        exact=np.tile([-90000,90000],(4,1))
        np.testing.assert_array_equal(audit.coordinates(truth,truth),exact)
        offset=truth+np.deg2rad([25.69,-7.434])
        np.testing.assert_array_equal(audit.margin(audit.coordinates(truth,offset)),[64310]*4)

    def test_robustness_on_a_small_circle(self):
        # Cover all predictions and all independent disturbances on
        # a 12-position circle. An adversary may cross the zero meridian.
        w=audit.W//3
        positions=np.arange(-6,6)
        a,b=np.meshgrid(positions,positions)
        actual=audit.margin(np.stack((a*w,b*w),2))
        for r in range(7):
            safe=np.ones_like(a,dtype=bool)
            for da in range(-r,r+1):
                for db in range(-r,r+1):
                    safe&=((a+da)%12>6)&((b+db)%12>0)&((b+db)%12<6)
            np.testing.assert_array_equal(actual>r*w,safe)

    def test_cell_keys(self):
        self.assertEqual(audit.classify(np.array([0,1,-2,4]),np.array([-1,-1,2,4])).tolist(),[0,1,2,3])
        with self.assertRaises(ValueError):
            audit.classify(np.zeros(1),np.zeros(2))


if __name__=="__main__":
    unittest.main()
