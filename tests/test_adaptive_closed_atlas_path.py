"""Adaptive multivariate observation atlas in a closed tensor-moment trajectory."""
import unittest
import numpy as np
from itertools import product
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from test_local_tensor_director_atlas import Local,E

B8=np.array(list(product(range(2),repeat=3)))
B20=np.array([k for k in product(range(4),repeat=3) if sum(k)<=3])
def setup():
    K=set()
    for a in B20:
        for b in B20:
            for e in np.r_[np.zeros((1,3),int),np.eye(3,dtype=int)]:
                k=b-a+e;K.add(tuple(k));K.add(tuple(-k))
    return np.array(sorted(K))
K=setup()
IX={tuple(k):i for i,k in enumerate(K)}
def idx(B,e):
    return np.array([[IX[tuple(b-a+e)] for b in B] for a in B])
TABLES=[(B,idx(B,np.zeros(3,int)),[idx(B,e) for e in np.eye(3,dtype=int)]) for B in (B8,B20)]

def encode(M,q,v,d,w):
    X=np.exp(1j*q@K.T); A=M.signatures(d)
    Ad=2*np.einsum('ni,cij,nj->nc',d,E,w);Ad[:,0]=0
    J=X.T@A; L=X.T@Ad+(1j*X*(v@K.T)).T@A
    return J,L

def invert(M,J,L):
    n=M.n; selected=None
    for B,ij,ijj in TABLES:
        if len(B)<n:continue
        G=J[ij,0]; G=(G+G.conj().T)/2
        ev,V=np.linalg.eigh(G); w=ev[-n:]
        if w[0]<=1e-12:continue
        selected=(B,ijj,V[:,-n:]/np.sqrt(w),w[0]/w[-1])
        if w[0]/w[-1]>0.002:break
    if selected is None:raise ValueError('rank insufficient')
    B,ijj,W,ratio=selected
    A=[W.conj().T@J[ij,0]@W for ij in ijj]
    H=[X for a in A for X in ((a+a.conj().T)/2,(a-a.conj().T)/(2j))]
    best=None
    for t in np.linspace(-1,1,5*n*(n-1)//2+1):
        c=t**np.arange(6);c/=np.linalg.norm(c)
        ev,Q=np.linalg.eigh(sum(x*y for x,y in zip(c,H)))
        gap=min(np.diff(ev))
        if best is None or gap>best[0]:best=(gap,Q)
    gap,Q=best
    q=np.angle(np.array([np.diag(Q.conj().T@a@Q) for a in A]).T)
    X=np.exp(1j*K@q.T)
    S=np.linalg.lstsq(X,J,rcond=None)[0].real
    C=1j*np.einsum('ki,kj->kij',X,K).reshape(len(K),3*n)
    v=np.linalg.lstsq(np.r_[C.real,C.imag],np.r_[L[:,0].real,L[:,0].imag],rcond=None)[0].reshape(n,3)
    Sd=np.linalg.lstsq(X,L-(1j*X*(K@v.T))@S,rcond=None)[0].real
    d=[];w=[]
    for a,b in zip(S,Sd):
        T=np.einsum('c,cij->ij',np.r_[0,a[1:]],E)
        ev,Q=np.linalg.eigh(T);x=np.sqrt(max(1e-15,1.5*ev[-1]))*Q[:,-1]
        T=np.einsum('c,cij->ij',np.r_[0,b[1:]],E)
        y=(T@x-x*(x@T@x)/(4*(x@x)))/(x@x)
        d.append(x);w.append(y)
    return q,v,np.array(d),np.array(w),len(B),ratio,gap

def pack(u,p,J,L):
    return np.r_[u.ravel(),p.ravel(),J.real.ravel(),J.imag.ravel(),L.real.ravel(),L.imag.ravel()]
def unpack(M,y):
    a=6*len(M.k); u=y[:a].reshape(-1,6);p=y[a:2*a].reshape(-1,6)
    r,i,s,t=y[2*a:].reshape(4,-1,6)
    return u,p,r+1j*i,s+1j*t

class AdaptiveMomentPath(unittest.TestCase):
    def test_closed_adaptive_atlas(self):
        for n in [3,8,12]:
            M=Local(n,2,870+n);q,v,d,w,u,p=M.unpack(M.z)
            # Start with a near pair; same initial data for both representations.
            if n==8:q[1]=q[0]+[.15,.19,.24]
            M.z=M.pack(q,v,d,w,u,p)
            J,L=encode(M,q,v,d,w);Y=pack(u,p,J,L);T=.18
            choices=set()
            def rhs(t,y):
                u,p,J,L=unpack(M,y)
                q,v,d,w,b,ratio,gap=invert(M,J,L);choices.add(b)
                a,dd,F=M.force(q,d,u);X=np.exp(1j*K@q.T); vel=K@v.T
                S=M.signatures(d)
                Sd=2*np.einsum('ni,cij,nj->nc',d,E,w);Sd[:,0]=0
                Sdd=2*(np.einsum('ni,cij,nj->nc',w,E,w)+np.einsum('ni,cij,nj->nc',d,E,dd));Sdd[:,0]=0
                Ld=(X*(1j*(K@a.T)-vel**2))@S+2*(1j*X*vel)@Sd+X@Sdd
                return pack(p,-M.om2[:,None]*u+F,L,Ld)
            ref=M.ref(T); sol=solve_ivp(rhs,(0,T),Y,method='DOP853',rtol=1e-10,atol=1e-12,t_eval=np.linspace(0,T,5))
            self.assertTrue(sol.success)
            err=np.zeros(5);minratio=mingap=1.
            for t,y in zip(sol.t,sol.y.T):
                U,P,J,L=unpack(M,y);Q,V,D,W,b,ratio,gap=invert(M,J,L)
                qr,vr,dr,wr,ur,pr=M.unpack(ref.sol(t))
                dist=np.linalg.norm(np.angle(np.exp(1j*(Q[:,None,:]-qr[None,:,:]))),axis=2)
                i,j=linear_sum_assignment(dist); sign=np.where(np.sum(D[i]*dr[j],axis=1)>=0,1.,-1.)[:,None]
                err=np.maximum(err,[max(dist[i,j]),np.max(abs(V[i]-vr[j])),np.max(abs(sign*D[i]-dr[j])),np.max(abs(sign*W[i]-wr[j])),max(np.max(abs(U-ur)),np.max(abs(P-pr)))])
                minratio=min(minratio,ratio);mingap=min(mingap,gap)
            print('ADAPTIVE_CLOSED_ATLAS',n,'basis',sorted(choices),'errors',err.tolist(),'gram_ratio',minratio,'gap',mingap,'moments',len(K),flush=True)
            self.assertLess(max(err),2e-6)
            if n==12:self.assertIn(20,choices)
