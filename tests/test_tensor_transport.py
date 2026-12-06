"""Generic rotation-covariance controls for tensor oscillators.
Manufactured examples only; no private inputs or physical validation."""
import unittest
import json
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp

B=np.array([np.diag([1.,-1.,0.])/np.sqrt(2),np.diag([1.,1.,-2.])/np.sqrt(6),
 [[0,1,0],[1,0,0],[0,0,0]],[[0,0,1],[0,0,0],[1,0,0]],[[0,0,0],[0,0,1],[0,1,0]]])
B[2:]/=np.sqrt(2)
def vec(t): return np.einsum('kij,...ij->...k',B,t)
def rot(R): return vec(R@B@R.T).T
def gen(W): return vec(W@B-B@W).T
def emit(name,obj): print("RESULT",name,json.dumps(obj),flush=True)
W=np.array([[0.,-.3,.2],[.3,0.,-.4],[-.2,.4,0.]])
J=gen(W)
def field(t):return np.array([np.sin(t),np.cos(2*t),.3,.1*t,-.2])

class TensorTransport(unittest.TestCase):
    def test_generator(self):
        U=rot(expm(W*.71))
        err=float(np.linalg.norm(U-expm(J*.71)))
        self.assertLess(err,1e-12)
        self.assertLess(np.linalg.norm(J+J.T),1e-12)
        emit("generator",{"error":err})

    def test_projected_oscillators(self):
        ts=np.linspace(0,3,151); rows=[]
        for iso in (True,False):
            a=np.ones(5)*2 if iso else np.array([1.,2.,3.,4.,5.])
            b=np.ones(5)*.6 if iso else np.array([.4,.7,.5,.9,.6])
            A=np.diag(a);K=np.diag(b)
            q=np.array([.2,-.1,.3,.1,.05]);d=np.zeros(5)
            def ref(t,z):
                O=rot(expm(W*t)); return np.r_[z[5:],-a*z[:5]-b*(O.T@field(t))]
            def proj(t,z):
                x,d=z[:5],z[5:10];AA=z[10:35].reshape(5,5);KK=z[35:].reshape(5,5)
                return np.r_[d+J@x,-AA@x-KK@field(t)+J@d,(J@AA-AA@J).ravel(),(J@KK-KK@J).ravel()]
            r=solve_ivp(ref,(0,3),np.r_[q,d],t_eval=ts,rtol=1e-11,atol=1e-13,method="DOP853")
            p=solve_ivp(proj,(0,3),np.r_[q,d,A.ravel(),K.ravel()],t_eval=ts,rtol=1e-11,atol=1e-13,method="DOP853")
            self.assertTrue(r.success and p.success)
            target=np.stack([np.r_[rot(expm(W*t))@z[:5],rot(expm(W*t))@z[5:]] for t,z in zip(ts,r.y.T)])
            err=float(np.max(abs(target-p.y[:10].T)))
            spec=float(max(np.max(abs(np.linalg.eigvalsh(z[10:35].reshape(5,5))-a)) for z in p.y.T))
            self.assertLess(err,1e-8);self.assertLess(spec,1e-8)
            rows.append({"isotropic":iso,"max_error":err,"spectral_error":spec})
        emit("oscillators",rows)

    def test_missing_constitutive_orientation(self):
        O=rot(expm(W*.6));K=np.diag([.4,.7,.5,.9,.6]);e=field(.3)
        gap=float(np.linalg.norm((K-O@K@O.T)@e))
        scalar_gap=float(np.linalg.norm((np.eye(5)-O@O.T)@e))
        self.assertGreater(gap,1e-3);self.assertLess(scalar_gap,1e-12)
        emit("fiber",{"anisotropic_gap":gap,"isotropic_gap":scalar_gap})

if __name__=="__main__": unittest.main()
