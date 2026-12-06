"""Generic global torus observation atlas and joint dynamics controls."""
import unittest
import numpy as np
from itertools import product
from scipy.optimize import linear_sum_assignment
from scipy.integrate import solve_ivp
from test_local_tensor_director_atlas import moments_inverse,Local,coords
from test_separate_synthetic_regimes import pn,exact_acc,config

def getmom(q,m,k):
    return np.sum(m*np.exp(1j*q@k))
def reconstruct(q,m):
    n=len(m)
    # A finite degree n-1 polynomial interpolation space separates distinct nodes.
    # Try small bases before using the guaranteed degree.
    for degree in range(1,n):
        B=np.array([k for k in product(range(degree+1),repeat=3) if sum(k)<=degree])
        if len(B)<n:continue
        A=np.exp(1j*q@B.T)
        # This helper constructs synthetic measurements; inverse receives only the Gram.
        G=A.conj().T@(m[:,None]*A)
        ev=np.linalg.eigvalsh(G)
        if ev[-n]>1e-10:
            return moments_inverse(lambda k:getmom(q,m,k),n,B),degree
    raise ValueError('numerical rank insufficient')

class AtlasRegime(unittest.TestCase):
    def test_axis_degenerate_atlas(self):
        for n in [4,8]:
            q=np.array(list(product([0.,np.pi],repeat=3)))[:n]
            m=np.ones(n)
            (Q,low,cond),degree=reconstruct(q,m)
            D=np.linalg.norm(np.angle(np.exp(1j*(Q[:,None,:]-q[None,:,:]))),axis=2)
            i,j=linear_sum_assignment(D)
            er=max(D[i,j]); print('TORUS_ATLAS',n,degree,low,cond,er,flush=True)
            self.assertLess(er,1e-10)
    def test_geometry_moment_tangent_pn(self):
        # Exact moment derivative identity, tested independently against Newton and 1PN.
        for n in [3,5]:
            q,v,m=config(n,np.random.default_rng(990+n)); K=np.array(list(product(range(-2,3),repeat=3)))
            for c in [np.inf,16.,32.]:
                acc=lambda x,w:exact_acc(x,m)+(pn(x,w,m)/c**2 if np.isfinite(c) else 0.)
                def rhs(t,z):
                    x,w=z.reshape(2,n,3);return np.r_[w.ravel(),acc(x,w).ravel()]
                T=.02; z=np.r_[q.ravel(),v.ravel()]
                def rho(t):
                    s=solve_ivp(rhs,(0,t),z,rtol=2e-13,atol=2e-15,method='DOP853')
                    x,w=s.y[:,-1].reshape(2,n,3)
                    return m@np.exp(1j*x@K.T)
                exact=np.sum(m[:,None]*np.exp(1j*q@K.T)*(1j*(acc(q,v)@K.T)-(v@K.T)**2),axis=0)
                # symmetric independent orbit samples; derivative test not prediction.
                errs=[]
                for h in [1e-3,5e-4,2.5e-4]:
                    val=(-rho(2*h)+16*rho(h)-30*(m@np.exp(1j*q@K.T))+16*rho(-h)-rho(-2*h))/(12*h*h)
                    errs.append(float(np.max(abs(val-exact))))
                print('REGIME_TANGENT',n,c,errs,flush=True)
                self.assertLess(errs[-1],2e-6)
    def test_internal_sign_obstruction(self):
        M=Local(3,2,400); q,v,d,w,u,p=M.unpack(M.z)
        a,b,F=M.force(q,d,u); dd=d.copy();dd[0]*=-1
        aa,bb,FF=M.force(q,dd,u)
        self.assertLess(np.max(abs(F-FF)),1e-14)
        self.assertLess(np.max(abs(a-aa)),1e-14)
        self.assertLess(np.max(abs(bb[0]+b[0])),1e-14)
        print('DIRECTOR_OBSTRUCTION','sign indistinguishable by tensor',np.max(abs(F-FF)),flush=True)
    def test_local_coupling_ablation(self):
        for n in [3,5,8]:
            M=Local(n,2,510+n); T=.3; ref=M.ref(T).y[:,-1]
            # Freeze internal dynamics, preserve the original translation-field terms.
            def f(t,z):
                q,v,d,w,u,p=M.unpack(z); a,b,F=M.force(q,d,u)
                return M.pack(v,a,np.zeros_like(d),np.zeros_like(w),p,-M.om2[:,None]*u+F)
            s=solve_ivp(f,(0,T),M.z,rtol=2e-12,atol=2e-14,method='DOP853')
            q,v,d,w,u,p=M.unpack(s.y[:,-1]); qr,vr,dr,wr,ur,pr=M.unpack(ref)
            err=np.max(abs(q-qr)); field=np.max(abs(u-ur))
            print('DIRECTOR_ABLATION',n,err,field,flush=True)
            self.assertGreater(field,1e-6)
