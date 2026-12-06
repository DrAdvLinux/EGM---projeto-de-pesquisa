"""Generic finite moment observations: redundant local inversion under fixed noise.
No private data. A previous state is supplied for local tracking, not future truth."""
import unittest
import numpy as np
from scipy.optimize import least_squares
from test_mixed_moment_joint_constraints import encode

def charts():
    return [(np.zeros(3),np.eye(3)),(np.array([0.,0.,2.]),np.eye(3)[[1,2,0]]),
            (np.array([2.,0.,0.]),np.eye(3)[[2,0,1]])]

def obs(z,m,cs):
    n=len(m); q=z[:3*n].reshape(n,3); v=z[3*n:].reshape(n,3)
    out=[]
    for o,E in cs:
        x=np.concatenate(encode(q-o,v,m,E))
        out.extend([x.real,x.imag])
    return np.concatenate(out)

class NoisyAtlas(unittest.TestCase):
    def test_local_redundant_tracking(self):
        # Independent holdout trajectories, known masses, local initialization.
        for n in [3,5,8]:
            rng=np.random.default_rng(20261207+n)
            th=np.linspace(0,2*np.pi,n,endpoint=False)+.31
            q=np.c_[1.4*np.cos(th),1.4*np.sin(th),np.linspace(-.35,.35,n)]
            v=.08*rng.normal(size=q.shape); a=.04*rng.normal(size=q.shape)
            m=np.linspace(.7,1.3,n); initial=np.r_[q.ravel(),v.ravel()]
            cs=charts()
            scale=np.maximum(1.,np.abs(obs(initial,m,cs)))
            for eps in [0.,1e-8,1e-5]:
                prior=initial.copy(); single=initial.copy(); errs=[]; base=[]; residual=[]; sigma=[]
                for j in range(1,5):
                    t=.05*j; qt=q+t*v+.5*t*t*a; vt=v+t*a
                    true=np.r_[qt.ravel(),vt.ravel()]
                    y=obs(true,m,cs)+eps*scale*rng.normal(size=len(scale))
                    # Prior extrapolation uses previous reconstructed state only.
                    prior[:3*n]+=.05*prior[3*n:]
                    single[:3*n]+=.05*single[3*n:]
                    f=lambda z:(obs(z,m,cs)-y)/scale
                    k=len(scale)//3
                    r=least_squares(f,prior,xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=80)
                    b=least_squares(lambda z:f(z)[:k],single,xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=80)
                    prior=r.x.copy(); single=b.x.copy()
                    errs.append(float(np.max(abs(prior-true)))); base.append(float(np.max(abs(single-true))))
                    residual.append(float(np.sqrt(np.mean(r.fun**2))))
                    sigma.append(float(np.linalg.svd(r.jac,compute_uv=False)[-1]))
                print('NOISY_ATLAS',n,eps,'single',max(base),'multi',max(errs),'residual',max(residual),'sigma_min',min(sigma),flush=True)
                if eps==0: self.assertLess(max(errs),1e-8)
                else: self.assertLess(max(errs),.01)
    def test_indistinguishability(self):
        # Equal-weight symmetric real nodes; fixed bounded noise, no algorithm can distinguish.
        for d in [1e-2,1e-3,1e-4]:
            s=lambda a:np.array([(-a)**k+a**k for k in range(4)])
            A=s(d); B=s(2*d); y=(A+B)/2
            eps=np.max(abs(y-A)); separation=d
            self.assertLessEqual(np.max(abs(y-B)),eps+1e-16)
            print('NOISE_OBSTRUCTION',d,'noise',eps,'minimax_node_error',separation/2,flush=True)
            self.assertAlmostEqual(eps,3*d*d)
