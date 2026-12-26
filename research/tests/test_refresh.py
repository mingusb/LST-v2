"""Check the correction on the prescribed grid algebraically."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("refresh_certificate",ROOT/"scripts/refresh_certificate.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Protection(unittest.TestCase):
    def test_coefficients_and_all_integer_sums(self):
        self.assertEqual(audit.check(),
            dict(radius=5,unit=256,gridSums=1922,hinges=304,templates=384,scoreDrift=325,damage=372))

    def test_extreme_disturbance_and_erasure(self):
        # Perturb only bank A, using the same loss of contrast at every site.
        c=audit.load("clocked")
        marker=32*(c.A-c.A.max())
        for r in (5,6):
            a=np.full(32,r,dtype=np.int64)
            a[1]=-r
            lost=32*a-a.sum()
            self.assertEqual(lost[1],-62*r)
            self.assertEqual(set(lost),{2*r,-62*r})
            rival=np.delete(marker+lost,1)
            self.assertLessEqual(rival.max(),-564)
            self.assertEqual(344+lost[1]>0,r==5)

    def test_decoder_and_transition_have_identical_detectors(self):
        c=audit.load("clocked")
        op=audit.load("refresh")
        a,b,d=op.protected(c),op.protected(c,turns=True),op.protected(c,restore=True)
        for p,q in ((a,b),(b,d),(a,d)):
            np.testing.assert_array_equal(p.first,q.first)
            np.testing.assert_array_equal(p.bias,q.bias)
            self.assertFalse(np.array_equal(p.last,q.last))
            self.assertFalse(np.array_equal(p.recurrence(),q.recurrence()))


if __name__=="__main__":
    unittest.main()
