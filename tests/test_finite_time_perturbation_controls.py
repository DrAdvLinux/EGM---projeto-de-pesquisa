"""Generic perturbation envelopes in Newtonian three-body dynamics.
Normalized units; finite-time sensitivity, not universal chaos."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

def f(t,z):
    q,v=z.reshape(2,3,2)
    d=q[None,:,:]-q[:,None,:]
    r=np.linalg.norm(d,axis=2);np.fill_diagonal(r,np.inf)
    return np.r_[v.ravel(),np.sum(d/r[:,:,None]**3,axis=1).ravel()]
def integrate(z,a,b,tol=2e-12):
    s=solve_ivp(f,(a,b),z,rtol=tol,atol=tol*.01,method='DOP853',dense_output=True)
    assert s.success;return s

class PerturbationControls(unittest.TestCase):
    def test_finite_time_sensitivity(self):
        # figure eight and unstable rotating equilateral equal-mass configuration.
        q=np.array([[-.97000436,.24308753],[.97000436,-.24308753],[0.,0.]])
        v=np.array([[.466203685,.43236573],[.466203685,.43236573],[-.93240737,-.86473146]])
        th=np.arange(3)*2*np.pi/3
        Q=np.c_[np.cos(th),np.sin(th)]
        V=3**(-.25)*np.c_[-Q[:,1],Q[:,0]]
        for name,z,T in [('eight',np.r_[q.ravel(),v.ravel()],30.),('triangle',np.r_[Q.ravel(),V.ravel()],30.)]:
            ref=integrate(z,0.,T); times=np.linspace(0,T,301)
            fine=integrate(z,0.,T,2e-13)
            print('PERT_REFERENCE',name,np.max(abs(ref.sol(times)-fine.sol(times))),flush=True)
            direction=np.zeros(12);direction[6]=1;direction[8]=-1
            for eps in [1e-8,1e-6,1e-4]:
                s=integrate(z+eps*direction,0.,T)
                err=np.max(abs(s.sol(times)[:6]-ref.sol(times)[:6]),axis=0)
                hit=np.flatnonzero(err>=.01)
                print('PERT_INITIAL',name,eps,'max',max(err),'final',err[-1],'first_sample_over_.01',times[hit[0]] if len(hit) else None,flush=True)
                self.assertGreater(max(err),0)
            # Apply a velocity perturbation at an intermediate physical instant.
            tau=10.; future=times[times>=tau]
            for eps in [1e-8,1e-6,1e-4]:
                base=ref.sol(tau);s=integrate(base+eps*direction,tau,T)
                err=np.max(abs(s.sol(future)[:6]-ref.sol(future)[:6]),axis=0)
                print('PERT_INTERMEDIATE',name,eps,'time',tau,'max',max(err),'final',err[-1],flush=True)
                self.assertGreater(max(err),0)
