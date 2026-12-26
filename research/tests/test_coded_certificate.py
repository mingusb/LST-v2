"""Independent checks of the 96-channel construction. No fitted network."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("coded_certificate",ROOT/"scripts/coded_certificate.py")
cc=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
m=cc.model


class ClockedCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op=m.matrices()
        cls.const,cls.geom=cc.operators(cls.op)
        cls.saved=json.loads((cc.BOARD/"coded.json").read_bytes())
        cls.zone=json.loads((cc.BOARD/"zones.json").read_bytes())

    def test_address_cycles_and_background(self):
        self.assertEqual(m.SITES.shape,(32,3))
        self.assertEqual(set(m.SITES.flat),set(range(96)))
        self.assertEqual(m.SITES[0].tolist(),[0,1,65])
        self.assertTrue(np.array_equal((13*m.SITES+3)%96,np.roll(m.SITES,-1,0)))
        self.assertTrue(np.array_equal(65*m.SITES%96,m.SITES[:,[0,2,1]]))
        # The Lean profile is a cyclic difference. Reconstruct a primitive.
        for a in [m.A,m.B]:
            p=np.cumsum(np.r_[0,a])
            self.assertEqual(p[-1],0)
            np.testing.assert_array_equal(np.roll(p[:-1],-1)-p[:-1],a)

    def test_recovery_from_both_projections(self):
        bits=np.array([False,True])
        for sign in (-1,1):
            x=m.template(np.arange(32)[:,None],bits[None,:])+sign*m.CUE
            observed=x@m.READOUT.T
            self.assertTrue((observed[...,0]==4*sign*m.CUE).all())
            self.assertTrue((observed[...,1]==np.array([-6,6])*m.AMP/32).all())
            self.assertTrue((observed[...,2]==0).all())
            self.assertEqual(float(np.sum(m.READOUT*m.READOUT)),1.)
            self.assertTrue((x.mean(-1)==sign*m.CUE).all())

    def test_relay_markers_and_coefficients(self):
        shallow=cc.shallow_signature()
        self.assertEqual(shallow,self.saved["shallow"])
        self.assertNotEqual(shallow["copy"],shallow["turn"])
        self.assertEqual(shallow["units"],2*32*2*2+2*4)
        self.assertEqual(shallow["noise"],2*m.AMP-1)
        for phase in range(32):
            row=m.template(phase,True)
            a=row[m.SITES[:,0]]
            self.assertEqual(int(a.argmax()),(phase+1)%32)
            self.assertEqual(a.sum(),0)
        # A zero at the centre of the hinge is a half pulse.
        for score,gate in ((344,2),(-344,0),(-576,0)):
            for error in (-343,0,343):
                v=2*(score+error)
                self.assertEqual(max(0,v+1)-max(0,v-1),gate)
        self.assertEqual(max(0,1)-max(0,-1),1)

    def test_exact_spectra_and_coupling(self):
        data=cc.exact_signatures()
        self.assertEqual(data,self.saved["exact"])
        rows=[*self.const,*data["windowRows"],*data["fourierRows"],*data["productRows"]]
        self.assertEqual(sorted(rows),list(range(1,51)))
        self.assertEqual(data["adjacent"],256)
        # Independent double sum for every phase bucket on an asymmetric row.
        x=m.template(9,True)
        j=np.arange(96)
        coeff=cc.power_coefficients(x)
        for k in (0,1,3,13,16,24,37,48):
            product=np.outer(x,x)
            key=k*(j[:,None]-j[None,:])%96
            expected=[product[key==f].sum() for f in range(96)]
            np.testing.assert_array_equal(expected,coeff[k])
        self.assertTrue(np.all(coeff.sum(1)==0))
        broken=x.copy()
        broken[0],broken[1]=x[1],x[0]
        self.assertFalse(np.array_equal(coeff,cc.power_coefficients(broken)))

    def test_return_contact_and_noise_boundary(self):
        # No trajectory evaluation. Each address is read independently.
        for i in range(32):
            _,b,c=m.SITES[i]
            for bit in (False,True):
                h=m.template(i,bit)
                gap=h[b]-h[c]
                self.assertEqual(gap,344 if bit else -344)
                for e in (-343,0,343):
                    self.assertEqual(gap+e>0,bit)
            self.assertFalse(gap-344>0)

    def test_direct_fourier_sum_and_one_sided_entropy(self):
        # No FFT or assumption of invariance for a general permutation.
        root=np.exp(-2j*np.pi*np.outer(np.arange(96),np.arange(49))/96)
        codes=m.codebook().reshape(-1,96)
        freq=abs(codes@root)**2+1.e-5
        np.testing.assert_allclose(np.sort(freq),np.tile(np.sort(freq[0]),(64,1)),rtol=1.e-10,atol=1.e-9)
        p=freq/(freq.sum(-1,keepdims=True)+1.e-5)
        ent=-(p*np.log(p)).sum(-1)/np.log(49)
        np.testing.assert_allclose(ent,self.saved["reference"][27],rtol=0.,atol=6.e-12)

    def test_local_and_complete_derivatives(self):
        op=self.op
        u=np.ones((96,1))
        average=u@u.T/96
        local=op.depth@op.direct@op.gate*m.ALPHA
        whole=local-op.depth@op.direct@op.rotation@op.recurrent@(np.eye(96)-average)*m.ALPHA
        np.testing.assert_allclose(whole,average*7./64.,atol=2.e-14,rtol=0)
        self.assertGreater(np.linalg.norm(whole-local),1.)
        cache=m.HEADS.mean(0)[:3]*m.VALUE_SCALE
        np.testing.assert_allclose(cache,np.repeat(19./64.,3),rtol=0,atol=1.e-15)
        block=np.block([[whole,u@cache[None,:]],[u.T/96,np.zeros((1,3))],
                        [np.zeros((2,96)),np.eye(2,3)]])
        np.testing.assert_allclose(block.sum(1),1.,rtol=0,atol=2.e-14)
        self.assertLess(abs(np.max(abs(np.linalg.eigvals(block)))-1),1.e-12)

    def test_unseen_words_against_single_reference(self):
        self.assertEqual(self.saved["pilot"],self.zone["profile"])
        self.assertEqual(self.saved["windows"],2*32*256)
        self.assertEqual(self.saved["constantRows"],sorted(self.const))
        self.assertEqual(self.saved["inPilot"],list(range(1,51)))
        scale=np.array(self.zone["scale"])
        original=np.array(self.saved["reference"])
        bits=cc.words()[[0,4,9,72,103,255]]
        for cue in (-m.CUE,m.CUE):
            hist=m.window(31,bits,cue)/m.UNIT
            x=cc.measure(hist,np.ones(len(hist)),self.op,self.const,self.geom)
            self.assertTrue(np.all((x>=self.zone["lower"])&(x<=self.zone["upper"])))
            self.assertTrue(np.all(abs(x-original)<scale*self.saved["tolerance"]))
            # Moving a single coordinate of the newest state changes the
            # third projection and the spatial distribution.
            disturbed=hist[:,-1].copy()
            disturbed[:,0]+=1.
            self.assertFalse(np.allclose(disturbed.var(-1),hist[:,-1].var(-1)))
            self.assertTrue(np.all(np.abs((disturbed@m.READOUT.T)[:,2])>0.))
        self.assertEqual(original[43],1.)


if __name__=="__main__":
    unittest.main()
