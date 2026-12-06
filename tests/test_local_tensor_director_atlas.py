"""Generic local tensor-field Hamiltonian with evolving internal directors.
Finite Fourier Galerkin on a three-torus, not a gravitational spacetime.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from itertools import product

E=np.array([np.eye(3)/np.sqrt(3),np.diag([1,-1,0])/np.sqrt(2),
 np.diag([1,1,-2])/np.sqrt(6),[[0,1,0],[1,0,0],[0,0,0]],
 [[0,0,1],[0,0,0],[1,0,0]],[[0,0,0],[0,0,1],[0,1,0]]],float)
E[3:]/=np.sqrt(2)
class Local:
    def __init__(self,n,K,seed):
        self.n=n; self.K=K
        ks=[k for k in product(range(-K,K+1),repeat=3) if 0<sum(i*i for i in k)<=K*K and next(i for i in k if i)!=abs(next(i for i in k if i))]
        self.k=np.array([(0,0,0)]+[k for k in ks for _ in (0,1)])
        self.sine=np.array([False]+[b for k in ks for b in (False,True)])
        self.om2=1+np.sum(self.k*self.k,axis=1)
        self.w=.08*np.exp(-.45*np.sum(self.k*self.k,axis=1))
        self.beta=2.; self.lam=.6; self.mu=.25
        N=4*K+1; grid=np.array(list(product(np.arange(N)*2*np.pi/N,repeat=3)))
        self.B,_=self.basis(grid); self.BT=self.B.T/len(grid)
        rng=np.random.default_rng(seed)
        self.m=np.ones(n); q=rng.uniform(-2,2,(n,3)); v=.13*rng.normal(size=q.shape)
        d=rng.normal(size=q.shape); d/=np.linalg.norm(d,axis=1)[:,None]; d*=rng.uniform(.8,1.2,(n,1)); w=.17*rng.normal(size=q.shape)
        u=np.zeros((len(self.k),6)); p=u.copy()
        for j,k in enumerate(self.k):
            if sum(k*k)<=1:
                # Shared initial low modes independent of cut.
                rr=np.random.default_rng(1234+sum((int(k[i])+4)*17**i for i in range(3))+int(self.sine[j])*911)
                u[j]=rr.normal(size=6)*.12; p[j]=rr.normal(size=6)*.08
        self.z=self.pack(q,v,d,w,u,p)
    def basis(self,q):
        th=q@self.k.T; b=np.where(self.sine,np.sin(th),np.cos(th))*np.sqrt(2)
        db=np.where(self.sine,np.cos(th),-np.sin(th))*np.sqrt(2)
        b[:,0]=1; db[:,0]=0
        return b,db
    def pack(self,*x):return np.concatenate([a.ravel() for a in x])
    def unpack(self,z):
        n=self.n; k=len(self.k); q,v,d,w=z[:12*n].reshape(4,n,3)
        return q,v,d,w,z[12*n:12*n+6*k].reshape(k,6),z[12*n+6*k:].reshape(k,6)
    def signatures(self,d):
        A=np.einsum('ni,cij,nj->nc',d,E,d); A[:,0]=1
        return A
    def local_grad(self,u):
        f=self.B@u
        return self.beta*self.BT@(np.sum(f*f,axis=1)[:,None]*f)
    def force(self,q,d,u):
        b,db=self.basis(q); A=self.signatures(d)
        J=self.w[:,None]*(b.T@A)
        a=-((A@u.T)*db*self.w)@self.k
        U=b@(self.w[:,None]*u); U[:,0]=0
        dd=-self.lam*(np.sum(d*d,axis=1)-1)[:,None]*d-2*np.einsum('nc,cij,nj->ni',U,E,d)
        return a,dd/self.mu,-self.local_grad(u)-J
    def rhs(self,t,z):
        q,v,d,w,u,p=self.unpack(z); a,b,F=self.force(q,d,u)
        return self.pack(v,a,w,b,p,-self.om2[:,None]*u+F)
    def energy(self,z):
        q,v,d,w,u,p=self.unpack(z); B,_=self.basis(q); f=self.B@u
        return .5*np.sum(v*v)+self.mu/2*np.sum(w*w)+self.lam/4*np.sum((np.sum(d*d,axis=1)-1)**2)+.5*np.sum(p*p+self.om2[:,None]*u*u)+self.beta/4*np.mean(np.sum(f*f,axis=1)**2)+np.sum(self.w[:,None]*(B.T@self.signatures(d))*u)
    def momentum(self,z):
        q,v,d,w,u,p=self.unpack(z)
        # derivative basis: cos -> -sin, sin -> cos; translation generator.
        return np.sum(v,axis=0)+np.sum(np.sum(p[2::2]*u[1::2]-p[1::2]*u[2::2],axis=1)[:,None]*self.k[1::2],axis=0)
    def flowA(self,z,h):
        q,v,d,w,u,p=self.unpack(z); om=np.sqrt(self.om2)[:,None]; c=np.cos(h*om); s=np.sin(h*om)
        return self.pack(q+h*v,v,d+h*w,w,c*u+s*p/om,c*p-om*s*u)
    def flowB(self,z,h):
        q,v,d,w,u,p=self.unpack(z); a,b,F=self.force(q,d,u)
        return self.pack(q,v+h*a,d,w+h*b,u,p+h*F)
    def step(self,z,h):
        def S(x,t): return self.flowA(self.flowB(self.flowA(x,t/2),t),t/2)
        a=1/(2-2**(1/3))
        return S(S(S(z,a*h),(1-2*a)*h),a*h)
    def ref(self,T,tol=2e-12):
        s=solve_ivp(self.rhs,(0,T),self.z,method='DOP853',rtol=tol,atol=tol*.01,dense_output=True)
        assert s.success;return s

def coords(model,z):return np.concatenate(model.unpack(z)[:4],axis=1)
def moments_inverse(get,n,basis):
    # Positive moment Gram and multiplication matrices for exp(i*q_j).
    B=np.array(basis); G=np.array([[get(b-a) for b in B] for a in B])
    G=(G+G.conj().T)/2
    w,V=np.linalg.eigh(G); ix=np.argsort(w)[-n:]; w=w[ix]; V=V[:,ix]
    assert min(w)>1e-11
    W=V/np.sqrt(w)
    mats=[W.conj().T@np.array([[get(b-a+e) for b in B] for a in B])@W for e in np.eye(3,dtype=int)]
    # Generic Hermitian combination, avoids repeated eigenvalues in individual axes.
    H=sum((j+1)*(A+A.conj().T)/2+(j+.37)*(A-A.conj().T)/(2j) for j,A in enumerate(mats))
    _,Q=np.linalg.eigh(H)
    nodes=np.array([np.diag(Q.conj().T@A@Q) for A in mats]).T
    return np.angle(nodes),float(min(w)),float(max(w)/min(w))

def field_load(M,sol,t,h):
    # Use field observations only at present and past times; no q,d access.
    x=-np.arange(7,dtype=float)
    V=x[None,:]**np.arange(7)[:,None]; b=np.zeros(7);b[1]=1
    c=np.linalg.solve(V,b)/h
    P=np.array([M.unpack(sol.sol(t+j*h))[-1] for j in x])
    u=M.unpack(sol.sol(t))[-2]
    J=-(np.tensordot(c,P,axes=1)+M.om2[:,None]*u+M.local_grad(u))/M.w[:,None]
    data={tuple(M.k[0]):J[0].astype(complex)}
    for i in range(1,len(M.k),2):
        k=tuple(M.k[i]); val=(J[i]+1j*J[i+1])/np.sqrt(2)
        data[k]=val;data[tuple(-M.k[i])]=val.conj()
    return data

class LocalTensorControls(unittest.TestCase):
    def test_local_reciprocity(self):
        for n in [3,5,8]:
            M=Local(n,2,900+n); q,v,d,w,u,p=M.unpack(M.z)
            a,b,F=M.force(q,d,u); rng=np.random.default_rng(12)
            D=[rng.normal(size=z.shape) for z in [q,d,u]]
            h=1e-6
            ep=M.energy(M.pack(q+h*D[0],v,d+h*D[1],w,u+h*D[2],p))
            em=M.energy(M.pack(q-h*D[0],v,d-h*D[1],w,u-h*D[2],p))
            er=abs((ep-em)/(2*h)-(-np.sum(a*D[0])-M.mu*np.sum(b*D[1])+np.sum((M.om2[:,None]*u-F)*D[2])))
            self.assertLess(er,1e-7)
            T=.3; ref=M.ref(T).y[:,-1]; rows=[]
            for N in [8,16,32,64]:
                z=M.z.copy()
                for i in range(N):z=M.step(z,T/N)
                rows.append(float(np.max(abs(z-ref))))
            Q,V,D,W,U,P=M.unpack(z)
            angle=np.max(np.arccos(np.clip(np.sum(d*D,axis=1)/np.linalg.norm(d,axis=1)/np.linalg.norm(D,axis=1),-1,1)))
            shape=np.max(abs(np.linalg.norm(D,axis=1)-np.linalg.norm(d,axis=1)))
            print('LOCAL_TENSOR',n,'gradient',er,'errors',rows,'energy',abs(M.energy(z)-M.energy(M.z)),'momentum',np.max(abs(M.momentum(z)-M.momentum(M.z))),'rotation',angle,'deformation',shape,flush=True)
            self.assertLess(rows[-1],1e-7);self.assertLess(rows[-1],rows[0]);self.assertLess(np.max(abs(M.momentum(z)-M.momentum(M.z))),1e-10)
    def test_spatial_enrichment(self):
        for n in [3,5,8]:
            R=Local(n,3,1200+n); T=.2; ref=R.ref(T).y[:,-1]
            rows=[]
            for k in [1,2,3]:
                M=Local(n,k,1200+n); z=M.ref(T,2e-13).y[:,-1]
                e=np.max(abs(coords(M,z)-coords(R,ref))); rows.append(e)
                print('LOCAL_SPATIAL',n,k,'state_material',e,'modes',len(M.k),flush=True)
            self.assertLess(rows[-1],1e-9);self.assertLess(rows[-1],rows[0])
    def test_field_atlas_equal_mass(self):
        basis=list(product(range(2),repeat=3))
        for n in [3,5,8]:
            M=Local(n,3,3210+n); sol=M.ref(.25)
            for h in [.004,.002,.001]:
                data=field_load(M,sol,.25,h)
                get=lambda k:data[tuple(k)][0]
                q,low,cond=moments_inverse(get,n,basis)
                # recover STF signatures from all available Fourier coefficients
                K=np.array(list(data)); A=np.exp(1j*K@q.T)
                vals=np.array(list(data.values()))
                S=np.linalg.lstsq(A,vals,rcond=None)[0].real
                qr,vr,dr,wr,_,_=M.unpack(sol.sol(.25))
                distance=np.linalg.norm(np.angle(np.exp(1j*(q[:,None,:]-qr[None,:,:]))),axis=2)
                ii,jj=linear_sum_assignment(distance)
                qerr=max(distance[ii,jj]); Terr=0.
                for i,j in zip(ii,jj):
                    # STF(d*d^T) eigenvalues determine radius and axis modulo sign.
                    tensor=np.einsum('c,cij->ij',np.r_[0.,S[i,1:]],E)
                    ev,vec=np.linalg.eigh(tensor)
                    D=np.sqrt(max(0,1.5*ev[-1]))*vec[:,-1]
                    Terr=max(Terr,min(np.linalg.norm(D-dr[j]),np.linalg.norm(D+dr[j])))
                print('FIELD_EQUAL_MASS',n,h,'position',qerr,'director_mod_sign',Terr,'gram_min',low,'condition',cond,flush=True)
            self.assertLess(qerr,1e-5);self.assertLess(Terr,1e-5)
