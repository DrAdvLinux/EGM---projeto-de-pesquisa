"""Reference controls for a prescribed linear tidal response.
Gupta, Steinhoff and Hinderer (2021), DOI 10.1103/PhysRevResearch.3.013147,
Eqs. 5.6, 5.12, 5.14. Dimensionless manufactured inputs; no orbit or GR solver."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp, quad

class TidalResponse(unittest.TestCase):
    def test_retarded_response(self):
        # One magnetic harmonic in a corotating tetrad, constant spin.
        # J_m'= -i*k*J_m + 2*sigma_M*b', J=J_m+2*sigma_F*b.
        # The forcing is a smooth-endpoint pulse, zero outside [0,2].
        def bp(t):
            return np.pi/2*np.sin(np.pi*t) if 0<t<2 else 0.
        t=np.linspace(0,4,41)
        for k in (0.,.11,-.11,.23,-.23):
            s=solve_ivp(lambda t,y:-1j*k*y-2*bp(t),(0,4),[0j],
                        t_eval=t,rtol=1e-10,atol=1e-12,max_step=.05,method="DOP853")
            self.assertTrue(s.success)
            ref=[]
            for z in t:
                f=lambda u:-2*np.exp(-1j*k*(z-u))*bp(u)
                hi=min(z,2)
                ref.append(quad(lambda u:f(u).real,0,hi,epsabs=1e-11)[0]+1j*quad(lambda u:f(u).imag,0,hi,epsabs=1e-11)[0])
            err=float(np.max(abs(s.y[0]-ref)))
            tail=float(abs(s.y[0,-1]))
            self.assertLess(err,1e-8)
            self.assertLess(np.ptp(abs(s.y[0,t>=2])),1e-8)
            if k==0:self.assertLess(tail,1e-8)
            else:self.assertGreater(tail,.01)
            print("MAGNETIC",k,err,tail,flush=True)

    def test_harmonic_response(self):
        for k in (-.2,0.,.2):
            for delta in (.03,.1,.5):
                w=k+delta; a=-2*w/(w-k)
                t=np.linspace(0,3,31)
                s=solve_ivp(lambda t,y:-1j*k*y+2j*w*np.exp(-1j*w*t),(0,3),[complex(a)],t_eval=t,rtol=1e-10,atol=1e-12,max_step=.05,method="DOP853")
                self.assertTrue(s.success)
                err=float(np.max(abs(s.y[0]-a*np.exp(-1j*w*t))))
                self.assertLess(err,1e-8)
                print("HARMONIC",k,w,err,flush=True)

if __name__=="__main__": unittest.main()
