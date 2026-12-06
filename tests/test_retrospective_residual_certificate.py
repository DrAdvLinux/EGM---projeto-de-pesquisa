"""Generic retrospective replay and continuous residual enclosure.
The target equations and initial data are fixed; no future truth enters correction.
"""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from test_autonomous_enrichment_replay import Weighted,adapt
from test_joint_spacetime_finite_residual import embed

def retrospective(models,T,tol,budget):
    R=models[-1]; online,events,jumps,steps,rejects=adapt(models,T,tol,budget)
    times=np.array([t for t,z in online])
    # Replay only from known initial data, reconstruct EVERY recorded interval.
    # Reuse the chosen final model; independent reference not used.
    M=models[[m.K for m in models].index(events[-1][1])] if events else models[0]
    corrected=[embed(M,R,M.z)]
    z=M.z.copy()
    for a,b in zip(times[:-1],times[1:]):
        # Two half-steps at each of 8 subintervals; no orbit reference.
        h=(b-a)/16
        for j in range(16):z=M.step(z,h)
        corrected.append(embed(M,R,z))
    return times,np.array([z for t,z in online]),np.array(corrected),events

def polynomial_defect_bound(a,b,h):
    # cubic Hermite reconstruction y(s), s in [0,1], for y'=-y^3.
    # residual is polynomial of degree <=9; Bernstein coefficients bound range.
    from numpy.polynomial import Polynomial as Poly
    from math import comb
    y=Poly([a,-h*a**3,3*(b-a)+h*(2*a**3+b**3),2*(a-b)-h*(a**3+b**3)])
    r=y.deriv()/h+y**3
    c=np.pad(r.coef,(0,10-len(r.coef)))
    bern=np.array([sum(c[j]*comb(k,j)/comb(9,j) for j in range(k+1)) for k in range(10)])
    return y,float(np.max(abs(bern)))

class RemissiveControls(unittest.TestCase):
    def test_retrospective_replay(self):
        for n,spread in [(3,1.),(8,10.),(12,30.)]:
            models=[Weighted(n,k,8730+n,spread) for k in [1,2,3]]
            R=models[-1];T=.6
            t,old,new,events=retrospective(models,T,1e-10,.003)
            ref=R.ref(T,2e-13)
            truth=ref.sol(t).T
            eo=np.max(abs(old-truth)); en=np.max(abs(new-truth))
            print('RETROSPECTIVE',n,'old_all',eo,'new_all',en,'old_final',np.max(abs(old[-1]-truth[-1])),'new_final',np.max(abs(new[-1]-truth[-1])),'samples',len(t),flush=True)
            self.assertLess(en,1e-7);self.assertLess(en,eo)
    def test_continuous_defect_certificate(self):
        # Scalar nonlinear dissipative control: one-sided Lipschitz constant zero globally.
        # |e(t)| <= |e(0)|+ integral |residual|. No reference used in certificate.
        T=2.; previous=np.inf
        for N in [8,16,32,64,128]:
            h=T/N
            def f(y):return -y**3
            x=1.;bound=0.;measured=0.;peak=0.
            for i in range(N):
                a=f(x);b=f(x+h*a/2);c=f(x+h*b/2);d=f(x+h*c)
                y=x+h*(a+2*b+2*c+d)/6
                P,R=polynomial_defect_bound(x,y,h)
                bound+=h*R;peak=max(peak,R)
                # Independent exact solution used only for adversarial validation.
                s=np.linspace(0,1,101); truth=1/np.sqrt(1+2*(i+s)*h)
                measured=max(measured,np.max(abs(P(s)-truth)))
                x=y
            print('CONTINUOUS_CERT',N,'bound',bound,'sample_error',measured,'max_defect',peak,flush=True)
            self.assertLessEqual(measured,bound+1e-14);self.assertLess(bound,previous)
            previous=bound
        self.assertLess(bound,1e-6)
