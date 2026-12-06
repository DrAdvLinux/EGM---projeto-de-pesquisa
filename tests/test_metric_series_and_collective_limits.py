"""Independent exact spacetime, relativistic series and identifiability controls.
Generic mathematical tests, not physical claims or private data.
"""
import unittest
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import comb
from test_separate_synthetic_regimes import rk4, pn, config, run_orbit, poserr, exact_acc, alternate

class MetricAndSeries(unittest.TestCase):
    def test_08_exact_precession_series(self):
        # r/M=p/(1+e*cos(chi)), stable bound Schwarzschild geodesics p>6+2e.
        for p,e in [(40.,.2),(15.,.5),(9.,.7),(7.2,.5)]:
            zmax=(6+2*e)/p
            truth=quad(lambda x:1/np.sqrt(1-(6+2*e*np.cos(x))/p)-1,0,2*np.pi,epsabs=1e-12,epsrel=1e-12)[0]
            # Positive binomial series with a uniform geometric upper bound on tail.
            chi=np.linspace(0,2*np.pi,4097)
            z=(6+2*e*np.cos(chi))/p
            acc=np.zeros_like(z); coef=1.; data={}
            for k in range(1,513):
                coef*= (2*k-1)/(2*k); acc+=coef*z**k
                if k in [1,2,4,8,16,32,64,128,256,512]:
                    value=np.trapezoid(acc,chi)
                    err=abs(value-truth)
                    cert=2*np.pi*zmax**(k+1)/(1-zmax)
                    data[k]=[float(err),float(cert)]
                    self.assertLessEqual(err,cert+1e-11)
            self.assertLess(data[512][0],data[1][0])
            print('PRECESSION',p,e,'exact',truth,'errors_bounds',data,flush=True)
    def test_09_exact_metrics(self):
        # diagonal metric -dt^2+sum_i a_i(t)^2 dx_i^2; t in [1,2].
        # isotropic dust, de Sitter, flat dust+Lambda, and vacuum Kasner.
        H=.4; Om=.3; Ol=.7; b=1.5*H*np.sqrt(Ol); s0=np.arcsinh(np.sqrt(Ol/Om))
        cases=[
          ('dust',lambda t:np.ones(3)*t**(2/3),lambda t:np.ones(3)*2/(3*t)),
          ('deSitter',lambda t:np.ones(3)*np.exp(H*(t-1)),lambda t:np.ones(3)*H),
          ('mixed',lambda t:np.ones(3)*(np.sinh(s0+b*(t-1))/np.sinh(s0))**(2/3),lambda t:np.ones(3)*H*np.sqrt(Ol)/np.tanh(s0+b*(t-1))),
          ('Kasner',lambda t:t**np.array([-1/3,2/3,2/3]),lambda t:np.array([-1/3,2/3,2/3])/t)]
        P=np.array([.6,.3,.2]); x0=np.array([.1,-.2,.05])
        for name,a,HH in cases:
            v0=P/a(1)**2/np.sqrt(1+np.sum(P**2/a(1)**2))
            def velo(t):
                A=a(t); return P/A**2/np.sqrt(1+np.sum(P**2/A**2))
            target=x0+np.array([quad(lambda t:velo(t)[i],1,2,epsabs=1e-13)[0] for i in range(3)])
            # coordinate-time geodesic, independent direct equation using Christoffels.
            def raw(s,z):
                t=1+s; v=z[3:]; h=HH(t)
                return np.r_[v,-2*h*v+v*np.sum(h*a(t)**2*v**2)]
            z0=np.r_[x0,v0]; data={}
            for n in [4,8,16,32]:
                zz=rk4(raw,z0,1,n); half=rk4(raw,z0,1,n*2)
                corr=half+(half-zz)/15
                canonical=rk4(lambda s,x:velo(1+s),x0,1,n)
                err=np.max(abs(zz[:3]-target)); ec=np.max(abs(corr[:3]-target)); ep=np.max(abs(canonical-target))
                pnum=a(2)**2*zz[3:]/np.sqrt(1-np.sum(a(2)**2*zz[3:]**2))
                data[n]=[float(err),float(ec),float(ep),float(np.max(abs(pnum-P)))]
            print('METRIC',name,'displacement',(target-x0).tolist(),'raw_richardson_canonical_momentum',data,flush=True)
            self.assertLess(data[32][1],1e-9)
            self.assertLess(data[4][1],data[4][0])
            # Momentum variables preserve the invariant by construction; do not assert all RK4 errors decrease monotonically.
    def test_10_pn_scaling(self):
        for n in [3,5]:
            q,v,m=config(n,np.random.default_rng(331+n)); T=.10
            base=run_orbit(lambda t,x,w:exact_acc(x,m),q,v,T)
            ee=[]
            for c in [12.,24.,48.]:
                r=run_orbit(lambda t,x,w:exact_acc(x,m)+pn(x,w,m)/c**2,q,v,T)
                ee.append(poserr(r,base,n))
            ratios=np.array(ee[:-1])/ee[1:]
            print('PN_SCALE',n,ee,ratios.tolist(),flush=True)
            self.assertTrue(np.all(abs(ratios-4)<.12))
    def test_11_collective_nonuniqueness_and_scale(self):
        # Arbitrary polynomial pair potential: two 1D configurations have same M, COM,
        # S2, C, S3 but different fourth moment and inverse-distance response.
        # equal masses at +/-1,+/-2 versus +/-sqrt(2),+/-sqrt(3).
        a=np.c_[np.array([-2.,-1.,1.,2.]),np.zeros((4,2))]
        b=np.c_[np.array([-np.sqrt(3),-np.sqrt(2),np.sqrt(2),np.sqrt(3)]),np.zeros((4,2))]
        m=np.ones(4)
        def moments(x):
            return np.r_[np.sum(x,axis=0),np.sum(x*x), (x.T@x).ravel(),np.sum(np.sum(x*x,axis=1)[:,None]*x,axis=0)]
        self.assertLess(np.max(abs(moments(a)-moments(b))),1e-13)
        # Field at same external probe differs for inverse-square law, while polynomial field agrees.
        p=np.array([0.,3.,0.])
        def newfield(x):
            d=p-x; return -np.sum((.13+.07*np.sum(d*d,axis=1))[:,None]*d,axis=0)
        def oldfield(x):
            d=p-x; return -np.sum(d/np.linalg.norm(d,axis=1)[:,None]**3,axis=0)
        newdiff=np.linalg.norm(newfield(a)-newfield(b)); olddiff=np.linalg.norm(oldfield(a)-oldfield(b))
        print('MOMENT_LIMIT','same_polynomial_field',newdiff,'different_inverse_square_field',olddiff,flush=True)
        self.assertLess(newdiff,1e-13); self.assertGreater(olddiff,1e-4)
        # Scaling of exact aggregate identity, deterministic operation counts not runtime.
        for n in [40,100,300]:
            q,v,m=config(n,np.random.default_rng(9+n))
            err=np.max(abs(alternate(q,m,True)-alternate(q,m,False)))
            print('AGG_SCALE',n,'pair_count',n*(n-1),'moment_passes',n,'accel_error',err,flush=True)
            self.assertLess(err,1e-9)
    def test_12_background_dark_matter_degeneracy(self):
        # FLRW pressureless components with same total density have same H(a).
        H0=1.; Ol=.7
        a=np.linspace(.2,2.,101)
        ref=H0*np.sqrt((.05+.25)*a**-3+Ol)
        for baryon,dm in [(.3,0.),(.15,.15),(.0,.3)]:
            h=H0*np.sqrt((baryon+dm)*a**-3+Ol)
            err=np.max(abs(h-ref))
            print('DARK_DEGENERACY',baryon,dm,err,flush=True)
            self.assertLess(err,1e-14)
