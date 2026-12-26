"""Integration fixtures for the CUDA-only correction. No model weights required."""
import math
import unittest

try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"requires CUDA")
class ProjectionOnDevice(unittest.TestCase):
    def fixture(self,limit=2.):
        from lrt.kerr.servo import Servo,ServoPlan
        from lrt.kerr.alignment import with_alignment
        dev="cuda"
        p=Servo.__new__(Servo)
        p.width=8
        p.active=(36,41,42,45)
        p.size=16
        p.settings=ServoPlan(keep_pose=1.,limit=limit,leverage=1.)
        p.leverage=1.
        p.eye=torch.eye(p.size,device=dev,dtype=torch.float64)
        p.recolor=p.depth=p.first=p.eye[:8,:8]
        p.eps=1.e-5
        p.covectors=p.eye[:12,:8]
        p.pose_scale=p.eye.new_ones(12)
        p.units=p.eye.new_ones(4)
        e=p.eye[:8,:8].float()
        h,v=e[0],e[1]
        good=.4*h+.5*v+math.sqrt(.59)*e[2]
        m=good+.3*math.sqrt(1.00001)*e[3]
        b=torch.stack((good,e[4],e[5]))
        history=torch.stack((v,v,h))[:,None].expand(-1,7,-1).contiguous()
        u=h.expand_as(b)
        # The final fixture has incompatible angles on parallel states. Preserve it.
        p.goal=p.eye.new_tensor([.4,.5,.3,1.-(7./64.+1.e-5)*(2*math.pi*math.e)/8.])
        original=torch.cat((b,torch.zeros_like(b)),-1)
        p.correction=lambda original,*args:original
        return with_alignment(p),(original,history,m.expand_as(b),u,u)

    def test_projection_fallback_and_counter_reset(self):
        p,args=self.fixture()
        answer=p.correction(*args)
        raw,hist,mix,first,src=args
        torch.testing.assert_close(answer[[0,2]],raw[[0,2]],atol=0,rtol=0)
        torch.testing.assert_close(answer[:,8:],raw[:,8:],atol=0,rtol=0)
        base=p.alignment.base
        state=tuple(t.double() for t in (raw[:,:8],mix,first,src,hist))
        out=p.evaluate(base.coordinates(answer,state[0]),*state)
        self.assertLess(out[:2,:4].abs().max().item(),4.e-6)
        self.assertEqual(p.alignment.report(),dict(commands=3,attempts=2,fixed_mix=1,
                        revised_mix=0,negative=0,unresolved=1))
        p.alignment.reset()
        self.assertEqual(sum(p.alignment.report().values()),0)

    def test_window_candidate_after_rounding(self):
        from lrt.kerr.drive_geometry import window_drive
        e=torch.eye(8,device="cuda",dtype=torch.float64)
        raw=e[[4,5]]
        h=e[[0,0]]
        previous=e[[1,0]]
        drive=.4*e[0]-.5*e[1]+math.sqrt(.59)*e[2]
        mixed=(drive+.3*math.sqrt(1.00001)*e[3]).expand_as(raw)
        b,changed=window_drive(torch,raw,raw,h,previous,mixed,
                    e.new_tensor([.4,.5,.3]),e.new_tensor([.1,.1,.1]))
        self.assertEqual(changed.tolist(),[True,False])
        torch.testing.assert_close(b[1],raw[1])
        torch.testing.assert_close(b.float().double(),b)
        norm=b[0].norm()
        self.assertAlmostEqual(float(b[0,0]/norm),.4,places=6)
        self.assertAlmostEqual(float((b[0,1]/norm).abs()),.5,places=6)

    def test_outside_budget_retains_the_native_command(self):
        p,args=self.fixture(.01)
        out=p.correction(*args)
        torch.testing.assert_close(out,args[0],rtol=0,atol=0)
        self.assertEqual(p.alignment.report()["unresolved"],2)


if __name__=="__main__":
    unittest.main()
