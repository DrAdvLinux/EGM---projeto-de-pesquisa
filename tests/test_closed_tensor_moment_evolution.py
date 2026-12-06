"""Generic closed moment-field evolution, exact on the admissible moment manifold.
No particle trajectories supplied after initialization."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_integrated_tensor_field_controls import Model

def encode(M,q,v):
    phase=np.exp(1j*q@M.k.T)
    rho=M.m@phase
    sig=1j*np.sum(M.m[:,None]*phase*(v@M.k.T),axis=0)
    return rho,sig

def pack(u,p,r,s):
    return np.r_[u.ravel(),p.ravel(),r.real,r.imag,s.real,s.imag]

def unpack(M,Y):
    k=M.nk; u=Y[:12*k].reshape(k,2,6); p=Y[12*k:24*k].reshape(k,2,6)
    r=Y[24*k:25*k]+1j*Y[25*k:26*k]; s=Y[26*k:27*k]+1j*Y[27*k:]
    return u,p,r,s

def rhs(M,Y):
    u,p,r,s=unpack(M,Y)
    q,v,m,c,a=M.inverse(r,s)
    # Known, fixed source tensor signatures are associated by the distinct mass order.
    acc,F=M.force(q,u)
    phase=np.exp(1j*q@M.k.T)
    sdot=np.sum(M.m[:,None]*phase*(1j*(acc@M.k.T)-(v@M.k.T)**2),axis=0)
    return pack(p,-M.om**2*u+F,s,sdot)

class ClosedFieldMoments(unittest.TestCase):
    def test_closed_evolution(self):
        for n in [3,5,8]:
            M=Model(n,2780+n); q,v,u,p=M.unpack(M.z)
            # Include an exactly coincident real-axis projection without coincident sources.
            q[1,0]=q[0,0]; M.z=M.pack(q,v,u,p)
            r,s=encode(M,q,v); Y=pack(u,p,r,s)
            T=.25; ref=M.ref(T)
            for tol in [1e-7,1e-9,1e-11]:
                sol=solve_ivp(lambda t,z:rhs(M,z),(0,T),Y,rtol=tol,atol=tol*.01,method='DOP853',t_eval=np.linspace(0,T,11))
                self.assertTrue(sol.success)
                ep=ev=ef=ec=0.; axes=set(); mass_error=0.
                for t,z in zip(sol.t,sol.y.T):
                    U,P,R,S=unpack(M,z)
                    Q,V,mm,cond,a=M.inverse(R,S); axes.add(a)
                    q0,v0,u0,p0=M.unpack(ref.sol(t))
                    ep=max(ep,np.max(abs(np.angle(np.exp(1j*(Q-q0))))))
                    ev=max(ev,np.max(abs(V-v0))); ef=max(ef,np.max(abs(U-u0)),np.max(abs(P-p0)))
                    mass_error=max(mass_error,np.max(abs(mm-M.m)))
                    rr,ss=encode(M,Q,V)
                    ec=max(ec,np.max(abs(rr-R)),np.max(abs(ss-S)))
                print('CLOSED_MOMENTS',n,tol,'position',ep,'velocity',ev,'field',ef,'compat',ec,'mass',mass_error,'axes',sorted(axes),'dim',len(Y),flush=True)
            self.assertLess(ep,1e-7); self.assertLess(ev,1e-6); self.assertLess(ef,1e-7); self.assertLess(ec,1e-6)
    def test_moment_tangent_consistency(self):
        for n in [3,5,8]:
            M=Model(n,990+n); q,v,u,p=M.unpack(M.z)
            r,s=encode(M,q,v); Y=pack(u,p,r,s)
            a,F=M.force(q,u)
            h=1e-5; z1=M.pack(q+h*v,v+h*a,u+h*p,p+h*(-M.om**2*u+F))
            z2=M.pack(q-h*v,v-h*a,u-h*p,p-h*(-M.om**2*u+F))
            def transform(z):
                q,v,u,p=M.unpack(z); r,s=encode(M,q,v); return pack(u,p,r,s)
            err=np.max(abs((transform(z1)-transform(z2))/(2*h)-rhs(M,Y)))
            print('MOMENT_TANGENT',n,err,flush=True)
            self.assertLess(err,1e-5)
