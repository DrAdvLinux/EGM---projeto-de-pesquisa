"""Generic coupled spatial-temporal refinement and finite-reference residual."""
import unittest
import numpy as np
from test_local_tensor_director_atlas import Local

def embed(M,R,z):
    q,v,d,w,u,p=M.unpack(z)
    U=np.zeros((len(R.k),6)); P=U.copy()
    lookup={(tuple(k),bool(s)):i for i,(k,s) in enumerate(zip(R.k,R.sine))}
    ix=[lookup[(tuple(k),bool(s))] for k,s in zip(M.k,M.sine)]
    U[ix]=u; P[ix]=p
    return R.pack(q,v,d,w,U,P)

class JointConvergence(unittest.TestCase):
    def test_spacetime_refinement(self):
        for n in [3,5,8]:
            R=Local(n,3,2190+n); T=.3; ref=R.ref(T,2e-13)
            prev=None
            for K,steps in [(1,8),(2,16),(3,32),(3,64)]:
                M=Local(n,K,2190+n); z=M.z.copy()
                e0=ef=ep=defect=0.
                for j in range(steps+1):
                    t=T*j/steps
                    full=embed(M,R,z); target=ref.sol(t)
                    q,v,d,w,u,p=R.unpack(full); qr,vr,dr,wr,ur,pr=R.unpack(target)
                    e0=max(e0,np.max(abs(full-target)))
                    ep=max(ep,np.max(abs(q-qr)))
                    ef=max(ef,np.sqrt(np.mean((u-ur)**2+(p-pr)**2)))
                    # Model residual of exact embedded truncated ODE, NOT numerical time defect.
                    r=embed(M,R,M.rhs(t,z))-R.rhs(t,full)
                    defect=max(defect,np.max(abs(r)))
                    if j<steps:z=M.step(z,T/steps)
                print('JOINT_SPACE_TIME',n,K,steps,'state',e0,'position',ep,'field_rms',ef,'sampled_model_defect',defect,flush=True)
                if prev is not None:self.assertLess(e0,prev)
                prev=e0
            self.assertLess(e0,1e-7);self.assertLess(defect,1e-12)
