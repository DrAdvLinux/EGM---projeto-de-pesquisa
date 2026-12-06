"""Generic resummation and combined cosmological weak-field controls."""
import unittest, math
import numpy as np
from scipy.integrate import quad
from test_separate_synthetic_regimes import config, run_orbit, poserr, exact_acc

class ResummationCosmology(unittest.TestCase):
    def test_16_near_separatrix_resummation(self):
        e=.5
        for p in [40.,15.,9.,7.2,7.001,7.000001]:
            gap=p-6-2*e
            # Evaluate the integral via a stable decomposition of its denominator.
            reference=2*quad(lambda x:np.sqrt(p/(gap+4*e*np.sin(x/2)**2)),0,np.pi,epsabs=1e-11,epsrel=1e-12,limit=400)[0]-2*np.pi
            q=2*e/(p-6); pref=np.sqrt(p/(p-6))
            # Recentered binomial expansion; exact cosine moments for even orders.
            c=1.; moment=1.; total=1.; partial={}
            for k in range(1,513):
                c*=(2*k-1)/(2*k)
                if k%2==0:
                    moment*=(k-1)/k
                    total+=c*q**k*moment
                if k in [16,64,128,512]:
                    partial[k]=abs(2*np.pi*(pref*total-1)-reference)
            # Complete elliptic integral by arithmetic-geometric mean.
            a=1.; b=np.sqrt(gap/(p-6+2*e)); it=0
            while abs(a-b)>2e-16*a and it<100:
                a,b=(a+b)/2,np.sqrt(a*b); it+=1
            value=2*np.pi*np.sqrt(p/(p-6+2*e))/a-2*np.pi
            err=abs(value-reference)
            print('RESUM',p,'gap',gap,'reference',reference,'recentered_errors',partial,'agm_iterations',it,'agm_error',err,flush=True)
            self.assertLess(err,1e-8)
    def test_17_combined_cosmology_without_correction(self):
        # Phenomenological Newtonian local limit, not a full matched spacetime.
        # A(t) is exact flat dust+Lambda scale factor; halo is a local excess.
        Om=.3; Ol=.7
        for n in [3,5,8]:
            q,v,m=config(n,np.random.default_rng(220+n))
            T=.3; H=.12; b=1.5*H*np.sqrt(Ol); s0=np.arcsinh(np.sqrt(Ol/Om))
            def scale(t):
                return (np.sinh(s0+b*t)/np.sinh(s0))**(2/3)
            def dust(t,x): return -.5*H**2*Om/scale(t)**3*x
            def de(t,x): return H**2*Ol*x
            def halo(t,x): return -.03*x/(1+np.sum(x*x,axis=1))[:,None]**1.5
            acc=lambda t,x,w:exact_acc(x,m)
            ref=run_orbit(acc,q,v,T)
            data={}
            for name,term in [('dust',dust),('Lambda',de),('local_halo',halo),('combined',lambda t,x:dust(t,x)+de(t,x)+halo(t,x))]:
                sol=run_orbit(lambda t,x,w:acc(t,x,w)+term(t,x),q,v,T)
                data[name]=poserr(sol,ref,n)
            print('COSMO_COMBINED',n,'H0',H,'a_final',scale(T),'effects',data,flush=True)
            self.assertTrue(all(np.isfinite(list(data.values()))))
