"""Generic mixed harmonic moments and joint invariant projection controls."""
import unittest
import numpy as np
from test_regional_collective_adaptive_controls import moments

def encode(q,v,m,E):
    d=np.linalg.norm(q,axis=1); X=q/d[:,None]**2
    f=np.sum(q*v,axis=1)/d**2
    Xd=(v-2*f[:,None]*q)/d[:,None]**2
    z=X@E[0]+1j*(X@E[1]); zd=Xd@E[0]+1j*(Xd@E[1])
    h=X@E[2]; hd=Xd@E[2]; w=m/d; wd=-w*f
    l=np.arange(len(m))[:,None]; A=z[None,:]**l
    D=np.zeros_like(A); D[1:]=l[1:]*z[None,:]**(l[1:]-1)
    s,sd=moments(q,v,m,E[[0,1]])
    return s,sd,A@(w*h),A@(wd*h+w*hd)+D@(w*h*zd)

def decode(s,sd,p,pd,E):
    n=len(p); H=np.array([s[j:j+n] for j in range(n)])
    c=np.linalg.solve(H,-s[n:2*n]); z=np.roots(np.r_[1,c[::-1]])
    l=np.arange(2*n)[:,None]; A=z[None,:]**l
    D=np.zeros_like(A); D[1:]=l[1:]*z[None,:]**(l[1:]-1)
    w=np.linalg.solve(A[:n],s[:n]); v=np.linalg.solve(np.c_[A,D],sd)
    wd=v[:n]; zd=v[n:]/w
    h=np.linalg.solve(A[:n],p)/w
    hd=(np.linalg.solve(A[:n],pd-D[:n]@(w*h*zd))-wd*h)/w
    X=np.c_[z.real,z.imag,h.real]@E; Xd=np.c_[zd.real,zd.imag,hd.real]@E
    r2=np.sum(X*X,axis=1); q=X/r2[:,None]
    vel=Xd/r2[:,None]-2*X*np.sum(X*Xd,axis=1)[:,None]/r2[:,None]**2
    mass=w.real*np.linalg.norm(q,axis=1)
    return q,vel,mass,np.linalg.cond(H),max(np.max(abs(h.imag)),np.max(abs(hd.imag)))

def project_joint(q,v,m,P,L,K):
    # Centered coordinates; P and L are linear momentum and angular momentum about COM.
    M=sum(m); x=q-np.average(q,axis=0,weights=m)
    I=sum(mi*((r@r)*np.eye(3)-np.outer(r,r)) for mi,r in zip(m,x))
    rigid=P/M+np.cross(np.linalg.pinv(I)@L,x)
    u=v-np.average(v,axis=0,weights=m)
    u-=np.cross(np.linalg.pinv(I)@np.sum(m[:,None]*np.cross(x,u),axis=0),x)
    kr=.5*np.sum(m*np.sum(rigid*rigid,axis=1)); ku=.5*np.sum(m*np.sum(u*u,axis=1))
    if K<kr or ku<=0: raise ValueError('incompatible kinetic energy or absent residual direction')
    return rigid+np.sqrt((K-kr)/ku)*u

class ExtraControls(unittest.TestCase):
    def test_04_mixed_moments(self):
        rng=np.random.default_rng(421)
        for n in [3,5,8]:
            X=rng.normal(size=(n,3)); X[:,0]=.4
            X[:,1]=np.linspace(-1.,1.,n)
            q=X/np.sum(X*X,axis=1)[:,None]; v=.05*rng.normal(size=q.shape)
            m=np.linspace(.6,1.4,n); E=np.eye(3)
            # Shared real projection is identically .4; different complex nodes.
            # Scale coordinates to improve Vandermonde conditioning where necessary.
            s,sd,p,pd=encode(q,v,m,E)
            a,b,mm,c,imag=decode(s,sd,p,pd,E)
            ix=np.argsort(mm); a,b,mm=a[ix],b[ix],mm[ix]
            er=np.max(np.linalg.norm(a-q,axis=1)); ev=np.max(np.linalg.norm(b-v,axis=1)); em=np.max(abs(mm-m))
            print('MIXED',n,'position',er,'velocity',ev,'mass',em,'condition',c,'imaginary',imag,flush=True)
            self.assertLess(er,1e-6); self.assertLess(ev,1e-5); self.assertLess(em,1e-6)
    def test_05_joint_projection(self):
        rng=np.random.default_rng(124)
        for n in [3,5,8]:
            q=rng.normal(size=(n,3)); m=np.linspace(.6,1.4,n); v=rng.normal(size=q.shape)
            x=q-np.average(q,axis=0,weights=m)
            def obs(w): return np.r_[np.sum(m[:,None]*w,axis=0),np.sum(m[:,None]*np.cross(x,w),axis=0),.5*np.sum(m*np.sum(w*w,axis=1))]
            target=obs(v); noisy=v+.08*rng.normal(size=v.shape)
            y=project_joint(q,noisy,m,target[:3],target[3:6],target[6])
            residual=np.max(abs(obs(y)-target))
            # A single scalar energy rescale generally changes the two momenta.
            single=noisy*np.sqrt(target[6]/obs(noisy)[6])
            print('JOINT',n,'raw',np.max(abs(obs(noisy)-target)),'energy_only',np.max(abs(obs(single)-target)),'joint',residual,'state_error',np.max(abs(y-v)),flush=True)
            self.assertLess(residual,1e-10)
            with self.assertRaises(ValueError):
                project_joint(q,noisy,m,np.ones(3)*10,target[3:6],0.)
