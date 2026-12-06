"""Generic synthetic continuum, memory and reciprocal coupling checks."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

class ContinuumControls(unittest.TestCase):
    def test_nonlinear_periodic_chain(self):
        n=24
        x=np.arange(n)*2*np.pi/n
        u=.06*np.sin(x)+.02*np.cos(3*x)
        v=.04*np.cos(2*x)
        for d in [0.,.01,.1]:
            def rhs(t,y):
                q,p=y[:n],y[n:]
                diff=np.roll(q,-1)-q
                stress=diff+2*diff**3
                lap=np.roll(q,-1)+np.roll(q,1)-2*q
                bilap=np.roll(lap,-1)+np.roll(lap,1)-2*lap
                return np.r_[p,stress-np.roll(stress,1)-d*bilap]
            def energy(y):
                q,p=y[:n],y[n:]
                diff=np.roll(q,-1)-q
                lap=np.roll(q,-1)+np.roll(q,1)-2*q
                return np.sum(.5*p*p+.5*diff*diff+.5*diff**4+.5*d*lap*lap)
            s=solve_ivp(rhs,(0,3),np.r_[u,v],rtol=1e-12,atol=1e-14,method='DOP853',t_eval=np.linspace(0,3,101))
            self.assertTrue(s.success)
            err=max(abs(energy(y)-energy(s.y[:,0])) for y in s.y.T)
            print('chain_energy_drift',d,err,flush=True)
            self.assertLess(err,1e-10)
    def test_reciprocal_oscillator(self):
        M=np.array([[2.,-.3],[-.3,3.]])
        q=np.array([.2,-.1]); p=np.array([.1,.4])
        def rhs(t,y): return np.r_[y[2:],-M@y[:2]]
        def energy(y): return .5*(y[2:]@y[2:]+y[:2]@M@y[:2])
        s=solve_ivp(rhs,(0,4),np.r_[q,p],rtol=1e-12,atol=1e-14,method='DOP853',t_eval=np.linspace(0,4,101))
        self.assertTrue(s.success)
        err=max(abs(energy(y)-energy(s.y[:,0])) for y in s.y.T)
        print('reciprocal_oscillator_energy_drift',err,flush=True)
        self.assertLess(err,1e-10)
    def test_causal_memory(self):
        A=np.array([[-.1,.9],[-.7,-.3]])
        initial=np.array([.8,.4])
        errors=[]
        for n in [40,80,160,320]:
            dt=2/n; z,h=initial; pred=[z]
            d=np.exp(A[1,1]*dt); dh=np.exp(A[1,1]*dt/2)
            for j in range(n):
                zm=z+dt/2*(A[0,0]*z+A[0,1]*h)
                hm=dh*h+(dh-1)/A[1,1]*A[1,0]*z
                z=z+dt*(A[0,0]*zm+A[0,1]*hm)
                h=d*h+(d-1)/A[1,1]*A[1,0]*zm
                pred.append(z)
            ref=np.array([(expm(A*t)@initial)[0] for t in np.linspace(0,2,n+1)])
            errors.append(max(abs(np.array(pred)-ref)))
        print('causal_memory_errors',errors,flush=True)
        self.assertLess(errors[-1],errors[0]/50)
        self.assertLess(errors[-1],1e-5)
