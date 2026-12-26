"""Rolling targets on generated geometry alone. No machine learning imports."""
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import window_certificate as proof
from motion_certificate import repeatable as plan


def measured(h):
    eps=1.e-5
    v=h[-1].var()+eps
    d0=h[-1]-h[-2]
    d1=h[-2]-h[-3]
    s=d0@d0
    a,b=(h-h.mean(axis=0))[-2:][::-1]
    u=math.sqrt(a@a+eps)
    w=math.sqrt(b@b+eps)
    reference=96/(2*math.pi*math.e)
    unit=h-h.mean(axis=0)
    unit=unit/np.linalg.norm(unit,axis=1,keepdims=True)
    def corr(lag):
        return (unit[:-lag]*unit[lag:]).sum(axis=-1).mean()
    return [s/(192*v+eps),u/(w+eps),corr(4)/(.1+abs(corr(1))),
            math.sqrt((d0-d1)@(d0-d1)+eps)/(math.sqrt(s+eps)+.001),
            ((a@b)/(u*w+eps))**2,abs(v-reference)/reference,
            math.acos(np.clip((d0@d1)/math.sqrt(s*(d1@d1)+eps**2),-.999,.999))/math.pi]


class Rolling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z=json.loads((proof.motion.BOARD/"zones.json").read_bytes())
        cls.scale=z["scale"]
        cls.point={k:r["point"] for k,r in z["mixed"].items()}

    def test_lower_and_upper_bound(self):
        data=proof.check()
        self.assertEqual(set(data),set(self.point))
        for r in data.values():
            self.assertEqual(len(r["checks"]),8)
            self.assertTrue(all(t["margin"]>0 for t in r["checks"]))
            self.assertGreater(r["lengthGap"],0)
            self.assertGreater(r["jerkGap"],0)
            self.assertEqual([t["changed"] for t in r["plans"]],[[25,30],[25,47]])
            self.assertTrue(all(t["free"]>.43 and t["dimension"]==87 for t in r["plans"]))

    def test_quadratics_match_direct_vector_calculation(self):
        # Test the factor of 2 on off-diagonal terms, the direction of
        # time, and use of the same mean on both sides of a step.
        rng=np.random.default_rng(725)
        for weights in (proof.NEGATIVE,proof.POSITIVE,proof.OVERLAP):
            q=np.array(proof.quadratic(weights))
            n=len(q)
            h=rng.standard_normal((n+1,96))
            v=(h[:-1]-h[1:])
            terms=[float(x@x) for x in v]+[float(x@y) for x,y in zip(v,v[1:])]
            for start in range(n-6):
                block=h[start:start+8]
                terms.extend(float(x@x) for x in (block[:2]-block.mean(axis=0)))
            self.assertAlmostEqual(float((v*(q@v)).sum()/64),sum(x*y for x,y in zip(terms,weights)),places=8)
            with self.assertRaises(ArithmeticError):
                proof.quadratic(tuple(-x for x in weights))

    def test_both_signs_of_new_inputs(self):
        for seed,p in self.point.items():
            for change in (30,47):
                old=list(p)
                goal,g=plan.window_plan(p,self.scale,change=change)
                self.assertEqual(p,old)
                self.assertEqual([k for k,(a,b) in enumerate(zip(p,goal),1) if a!=b],[25,change])
                rng=np.random.default_rng(int(seed)+change)
                r=g["radius"]
                c=np.array(g["lags"])
                rows=np.subtract(plan.WINDOW_ROWS,1)
                history=np.empty((0,96))
                for t in range(32):
                    raw=rng.normal(size=96)
                    raw-=raw.mean()
                    count=len(history)
                    if count:
                        gram=history@history.T
                        parallel=np.linalg.solve(gram,c[1:count+1][::-1]*r*r)@history
                        raw-=np.linalg.solve(gram,history@raw)@history
                    else:
                        parallel=np.zeros_like(raw)
                    residual=raw*(math.sqrt(r*r-parallel@parallel)/np.linalg.norm(raw))
                    if count==7:
                        for sign in (-1,1):
                            h=np.vstack((history,parallel+sign*residual))
                            gap=np.abs(np.asarray(measured(h))-np.asarray(goal)[rows])/np.asarray(self.scale)[rows]
                            self.assertLess(max(gap),1.e-8)
                        self.assertAlmostEqual(np.linalg.norm(residual)/np.linalg.norm(h[-1]-h[-2]),
                                               g["adjustable_fraction"],places=8)
                    history=np.vstack((history,parallel+residual))[-7:]

    def test_no_fabricated_calibration(self):
        p=self.point["101"]
        for k,value in [(25,0),(31,0),(31,float("nan")),(31,.00001)]:
            q=list(p)
            q[k-1]=value
            with self.assertRaises(ValueError):
                plan.window_plan(q,self.scale)
        with self.assertRaises(ValueError):
            plan.window_plan(p,self.scale,width=8)
        with self.assertRaises(ValueError):
            plan.window_plan(p,self.scale,change=31)
        with self.assertRaises(ArithmeticError):
            proof.pivots([[1,2],[2,1]])
        with self.assertRaises(ArithmeticError):
            proof.certificate_bound(proof.POSITIVE,*[proof.Interval(1)]*4)


if __name__=="__main__":
    unittest.main()
