"""Static vector fixtures for the fixed-mixed-input alignment equations."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("drive_geometry",ROOT/"src/lrt/kerr/drive_geometry.py")
geometry=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def rows(b,h,prev,mixed):
    unit=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
    return np.column_stack(((unit(b)*unit(h)).sum(1),
            abs((unit(b)*unit(prev)).sum(1)),
            np.linalg.norm(mixed-b,axis=1)/np.sqrt((b*b).sum(1)+1.e-5)))


class JointGeometry(unittest.TestCase):
    def test_feasible_original_is_retained_for_both_signs(self):
        # Generate feasible targets from independently chosen vectors.
        rng=np.random.default_rng(492)
        for width in (4,7,96):
            shape=(64,width)
            b=rng.normal(size=shape)
            h=rng.normal(size=shape)
            p=rng.normal(size=shape)
            d=rng.normal(size=shape)
            m=b+.4*np.linalg.norm(b,axis=1,keepdims=True)*d/np.linalg.norm(d,axis=1,keepdims=True)
            goals=rows(b,h,p,m)
            value,ok,error,branch=geometry.project(np,b,h,p,m,goals)
            self.assertTrue(ok.all())
            self.assertLess(float(error.max()),1.e-9)
            np.testing.assert_allclose(value,b,rtol=0,atol=2.e-9)
            np.testing.assert_array_equal(branch,np.sign((b*p).sum(-1)))
            self.assertEqual(set(branch),{-1,1})

    def test_samples_include_nearest_at_known_radius(self):
        rng=np.random.default_rng(731)
        b,known,h,p,v=rng.normal(size=(5,72,16))
        m=known+.18*v
        goals=rows(known,h,p,m)
        value,ok,error,_=geometry.project(np,b,h,p,m,goals,guess=known)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(rows(value,h,p,m),goals,rtol=0,atol=1.e-9)
        self.assertTrue((np.linalg.norm(value-b,axis=-1)<=np.linalg.norm(known-b,axis=-1)+1.e-10).all())

    def test_burn_targets_on_orthogonal_fixtures(self):
        data=json.loads((ROOT/"viewer/data/controllers/zones.json").read_bytes())
        e=np.eye(6)
        h,p=e[0:1],e[1:2]
        for case in data["mixed"].values():
            goals=np.array(case["point"])[[35,40,41]]
            c,d,k=goals
            z=np.sqrt(1-c*c-d*d)
            known=c*h+d*p+z*e[2:3]
            mix=known+k*np.sqrt(1+1.e-5)*e[3:4]
            val,ok,_,_=geometry.project(np,e[4:5],h,p,mix,goals,guess=known)
            self.assertTrue(ok.item())
            np.testing.assert_allclose(rows(val,h,p,mix)[0],goals,rtol=0,atol=1.e-9)

    def test_zero_orthogonal_original_and_infeasible_frames(self):
        v=np.eye(6)
        b,h,p,m=v[:1],v[:1],v[1:2],v[2:3]
        target=np.array([.1,.1,.3])
        val,ok,_,_=geometry.project(np,b,h,p,m,target)
        self.assertTrue(ok.item())
        np.testing.assert_allclose(rows(val,h,p,m)[0],target,rtol=0,atol=1.e-9)
        for prior,mixed,goals in ((p,m,[.95,.95,.5]),(p,m,[.5,.5,.1]),
                     (h,m,[.2,.3,.5]),(p,h,[.5,.5,.5]),(p,m,[.1,.1,1.1])):
            value,ok,error,branch=geometry.project(np,b,h,prior,mixed,np.array(goals))
            self.assertFalse(ok.item())
            self.assertTrue(np.isinf(error.item()))
            self.assertEqual(branch.item(),0)
            np.testing.assert_array_equal(b,value)



    def test_in_plane_minimum_at_each_burn_target(self):
        # If original is 3 times the current unit direction, row 36
        # forces cost = (r-3*c)^2 + 9*(1-c*c). Exhibit a feasible
        # interior optimum without supplying its radius as a guess.
        data=json.loads((ROOT/"viewer/data/controllers/zones.json").read_bytes())
        e=np.eye(6)
        h,p=e[0:1],e[1:2]
        for case in data["mixed"].values():
            goals=np.array(case["point"])[[35,40,41]]
            c,d,k=goals
            r=3*c
            optimum=r*(c*h+d*p+np.sqrt(1-c*c-d*d)*e[2:3])
            mixed=optimum+k*np.sqrt(r*r+1.e-5)*e[3:4]
            b,ok,_,_=geometry.project(np,3*h,h,p,mixed,goals,refinements=0)
            self.assertTrue(ok.item())
            self.assertAlmostEqual(np.linalg.norm(b),r,places=10)
            self.assertAlmostEqual(np.sum((b-3*h)**2),9*(1-c*c),places=10)
            np.testing.assert_allclose(rows(b,h,p,mixed)[0],goals,atol=1.e-9,rtol=0)

    def test_refinement_keeps_previous_candidates(self):
        rng=np.random.default_rng(801)
        original,known,h,p,d=rng.normal(size=(5,96,12))
        mixed=known+.33*d
        target=rows(known,h,p,mixed)
        before,ok,_,_=geometry.project(np,original,h,p,mixed,target,refinements=0)
        after,valid,_,_=geometry.project(np,original,h,p,mixed,target)
        self.assertTrue(ok.all() and valid.all())
        gain=np.sum((before-original)**2,axis=1)-np.sum((after-original)**2,axis=1)
        self.assertGreaterEqual(float(gain.min()),-1.e-11)
        self.assertGreater(int(np.sum(gain>1.e-7)),60)
        np.testing.assert_allclose(rows(after,h,p,mixed),target,atol=1.e-9,rtol=0)
        with self.assertRaises(ValueError):
            geometry.project(np,original,h,p,mixed,target,refinements=-1)

    def test_command_checks_are_independent_after_rounding(self):
        # Four metric errors and two pose deviations. The first candidate
        # improves a failing row without harming any protected coordinate.
        old=np.tile([1.e-3,8.e-6,4.e-6,2.e-6,1.e-3,-7.e-6],(11,1))
        new=old.copy()
        new[:,0]=.5e-3
        new[1,1]=1.0001e-5     # a pass at the publication cutoff is lost
        new[2,2]=4.0001e-6     # a pass at the retry cutoff is lost
        new[3,4]+=.0001        # worse pose estimate
        new[4,3]=np.nan
        new[5,0]=-1.e-3        # no strict reduction
        change=np.zeros((len(old),8))
        change[0,0]=1.          # exactly on the radius
        change[6,0]=1.000001
        change[7,0]=np.nan
        radius=np.ones(len(old))
        radius[8]=np.inf
        found=np.ones(len(old),dtype=bool)
        found[9]=False
        old[10,:4]=3.e-6
        new[10,:4]=0.          # never change a converged command
        actual=geometry.admissible(np,old,new,4,change,radius,found)
        np.testing.assert_array_equal(actual,np.arange(len(old))==0)
        with self.assertRaises(ValueError):
            geometry.admissible(np,old,new,4,change,radius[:,None],found)


    def test_parallel_and_coplanar_data(self):
        # With parallel states one alignment is redundant. With mixed input
        # in their span, row 42 fixes a radius instead of a direction.
        e=np.eye(8)
        h=np.stack([e[0]]*6)
        prior=np.stack([e[0],-e[0],e[1],e[1],e[0],-e[0]])
        mixed=np.stack([e[1],e[1],e[0]+e[1],e[0]-e[1],e[0],e[0]])
        known=mixed+.2*e[3]
        original=np.stack([e[2],e[0],e[5],e[1],e[0],e[7]])
        goals=rows(known,h,prior,mixed)
        b,ok,error,branch=geometry.project(np,original,h,prior,mixed,goals,guess=known)
        self.assertTrue(ok.all())
        self.assertTrue((error<=1.e-9).all())
        np.testing.assert_allclose(rows(b,h,prior,mixed),goals,atol=1.e-9,rtol=0)
        self.assertTrue((np.linalg.norm(b-original,axis=-1)<=
                         np.linalg.norm(known-original,axis=-1)+1.e-9).all())
        self.assertEqual(list(branch[-2:]),[1,-1])
        bad=goals.copy()
        bad[-2:,1]-=.001
        bad[:2,1]+=.01
        b,ok,_,_=geometry.project(np,original,h,prior,mixed,bad)
        np.testing.assert_array_equal(ok,[False,False,True,True,False,False])
        np.testing.assert_array_equal(b[~ok],original[~ok])

    def test_mixed_rank_batches_at_all_widths(self):
        rng=np.random.default_rng(148)
        for d in (4,12,96):
            b,h,p,m,w=rng.normal(size=(5,48,d))
            p[::2]=h[::2]*1.7
            p[::4]*=-1
            m[::3]=h[::3]-.22*p[::3]
            # Use a feasible witness with error norm < 0.2*||m||.
            w=m+.15*w*(np.linalg.norm(m,axis=1,keepdims=True)/np.linalg.norm(w,axis=1,keepdims=True))
            target=rows(w,h,p,m)
            val,ok,_,_=geometry.project(np,b,h,p,m,target,guess=w)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(rows(val,h,p,m),target,atol=1.e-9,rtol=0)
            self.assertTrue((np.linalg.norm(val-b,axis=1)<=np.linalg.norm(w-b,axis=1)+1.e-8).all())

    def test_rounded_window_drive(self):
        rng=np.random.default_rng(3929)
        raw,known,h,p,v=rng.normal(size=(5,60,96))
        mixed=known+.28*v
        goal=rows(known,h,p,mixed)
        prior=known.copy()
        prior[::2]=raw[::2]
        units=np.array([.10,.04,.25])
        b,take=geometry.window_drive(np,raw,prior,h,p,mixed,goal,units)
        self.assertTrue(take[::2].all())
        self.assertGreater(int(take[1::2].sum()),20)
        np.testing.assert_array_equal(b,b.astype("float32").astype(float))
        self.assertLess(float((np.abs(rows(b,h,p,mixed)-goal)/units).max()),1.e-5)
        self.assertTrue((np.linalg.norm(b[1::2]-raw[1::2],axis=-1)<=
                     np.linalg.norm(prior[1::2].astype("float32")-raw[1::2],axis=-1)).all())
        goal[:,2]=1.2
        b,take=geometry.window_drive(np,raw,prior,h,p,mixed,goal,units)
        self.assertFalse(take.any())
        np.testing.assert_array_equal(b,prior.astype("float32").astype(float))
        with self.assertRaises(ValueError):
            geometry.window_drive(np,raw,prior,h,p,mixed,goal,units[:2])

    def test_bad_shape_precision_and_missing_rows(self):
        x=np.ones((1,96))
        for data,goal in ((x.astype("float32"),np.ones(3)),(x,np.ones(2)),(x[:,:3],np.ones(3))):
            with self.assertRaises(ValueError):
                geometry.project(np,data,data,data,data,goal)


if __name__=="__main__":
    unittest.main()
