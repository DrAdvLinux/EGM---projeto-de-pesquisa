"""Generic constrained cosmology and alternative action controls.
Units 8*pi*G=1; homogeneous models only."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

def integrate(f,z,T,tol=2e-12):
    s=solve_ivp(f,(0,T),z,rtol=tol,atol=tol*.01,method='DOP853',t_eval=np.linspace(0,T,101))
    assert s.success
    return s.y.T

class ConstrainedRegimes(unittest.TestCase):
    def test_einstein_matter_constraint(self):
        # Flat FLRW, canonical scalar plus conserved pressureless dust and Lambda.
        for mass in [.3,1.,3.]:
            rho0=.25; Lam=.1; phi0=.4; w0=.12
            V=lambda p:.5*mass**2*p*p
            H=lambda a,p,w:np.sqrt((rho0/a**3+.5*w*w+V(p)+Lam)/3)
            z=np.array([1.,phi0,w0,H(1,phi0,w0)])
            def f(t,x):
                a,p,w,h=x
                return np.array([a*h,w,-3*h*w-mass**2*p,-.5*(rho0/a**3+w*w)])
            def reduced(t,x):
                a,p,w=x; h=H(a,p,w)
                return [a*h,w,-3*h*w-mass**2*p]
            T=.8; ref=integrate(f,z,T)
            for tol in [1e-6,1e-9,1e-12]:
                a=integrate(reduced,z[:3],T,tol)
                hh=np.array([H(*x) for x in a]); x=np.c_[a,hh]
                err=np.max(abs(x-ref))
                C=3*hh**2-rho0/a[:,0]**3-.5*a[:,2]**2-V(a[:,1])-Lam
                print('GR_CONSTRAINT',mass,tol,err,np.max(abs(C)),flush=True)
            self.assertLess(err,1e-9);self.assertLess(np.max(abs(C)),1e-13)
    def test_modified_action_constraint(self):
        # f(R)=R+alpha R^2-2 Lambda, flat FLRW dust, expanding branch.
        # Rdot=S; Sdot=-3HS+(rho+4Lambda-R)/(6alpha).
        Lam=.07; rho0=.3; T=.5
        ref=integrate(lambda t,z:[z[0]*np.sqrt((rho0/z[0]**3+Lam)/3)],[1.],T)[:,0]
        for alpha in [.1,.03,.01,.003]:
            R0=rho0+4*Lam; S0=-3*np.sqrt((rho0+Lam)/3)*rho0
            def h(a,R,S):
                F=1+2*alpha*R; D=alpha*R*R/2+Lam+rho0/a**3
                return (-6*alpha*S+np.sqrt((6*alpha*S)**2+12*F*D))/(6*F)
            init=[1.,R0,S0,h(1.,R0,S0)]
            def full(t,z):
                a,R,S,H=z
                return [a*H,S,-3*H*S+(rho0/a**3+4*Lam-R)/(6*alpha),R/6-2*H*H]
            def red(t,z):
                a,R,S=z; H=h(a,R,S)
                return [a*H,S,-3*H*S+(rho0/a**3+4*Lam-R)/(6*alpha)]
            A=integrate(full,init,T); B=integrate(red,init[:3],T)
            H=np.array([h(*z) for z in B])
            err=np.max(abs(np.c_[B,H]-A)); a,R,S=B.T
            C=3*(1+2*alpha*R)*H**2+6*alpha*H*S-alpha*R**2/2-Lam-rho0/a**3
            shift=np.max(abs(a-ref))
            print('MODIFIED_ACTION',alpha,'equivalence',err,'constraint',np.max(abs(C)),'GR_difference',shift,flush=True)
            self.assertLess(err,1e-8);self.assertLess(np.max(abs(C)),1e-12)
    def test_wave_constraint_projection(self):
        # Linearized vacuum TT sector: Fourier spatial trace and divergence.
        rng=np.random.default_rng(903)
        for n in [8,32,128]:
            k=rng.normal(size=(n,3)); k/=np.linalg.norm(k,axis=1)[:,None]
            T=rng.normal(size=(n,3,3)); T=(T+T.transpose(0,2,1))/2
            P=np.eye(3)-k[:,:,None]*k[:,None,:]
            A=P@T@P; Q=A-.5*np.trace(A,axis1=1,axis2=2)[:,None,None]*P
            err=max(np.max(abs(np.einsum('ni,nij->nj',k,Q))),np.max(abs(np.trace(Q,axis1=1,axis2=2))))
            # Projection commutes with the linear mode propagator.
            om=np.linspace(.5,2,n)[:,None,None]; t=.8
            Y=T*np.cos(om*t); B=P@Y@P; Z=B-.5*np.trace(B,axis1=1,axis2=2)[:,None,None]*P
            com=np.max(abs(Z-Q*np.cos(om*t)))
            print('TT_PROJECT',n,err,com,flush=True)
            self.assertLess(max(err,com),1e-12)
