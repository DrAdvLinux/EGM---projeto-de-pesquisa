"""Generic reciprocal tensor Fourier oscillator control on a three-torus.
Synthetic data; not Einstein evolution or private research data.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest
import numpy as np
from scipy.integrate import solve_ivp

class Model:
    def __init__(self,n,seed):
        self.n=n; rng=np.random.default_rng(seed)
        K=set()
        for i in range(3):
            a=np.eye(3,dtype=int)[i]
            for l in range(1,2*n): K.add(tuple(l*a))
            for j in range(3):
                if i!=j:
                    for l in range(n): K.add(tuple(l*a+np.eye(3,dtype=int)[j]))
        self.k=np.array(sorted(K)); self.nk=len(K); self.idx={tuple(k):i for i,k in enumerate(self.k)}
        self.om=np.sqrt(1+np.sum(self.k**2,axis=1))[:,None,None]
        self.g=.09/(1+.03*np.sum(self.k**2,axis=1))
        self.m=np.linspace(.8,1.2,n); self.A=np.c_[np.ones(n),.3*rng.normal(size=(n,5))]
        self.beta=.4
        q=np.array([rng.permutation(np.arange(n))*2*np.pi/n for _ in range(3)]).T+.08*rng.normal(size=(n,3))+.3
        v=.18*rng.normal(size=(n,3))
        u=.025*rng.normal(size=(self.nk,2,6))/self.om
        p=.04*rng.normal(size=u.shape)
        self.z=self.pack(q,v,u,p)
    def pack(self,q,v,u,p): return np.r_[q.ravel(),v.ravel(),u.ravel(),p.ravel()]
    def unpack(self,z):
        n=self.n; k=self.nk; return z[:3*n].reshape(n,3),z[3*n:6*n].reshape(n,3),z[6*n:6*n+12*k].reshape(k,2,6),z[6*n+12*k:].reshape(k,2,6)
    def force(self,q,u,mask=None):
        th=q@self.k.T; c=np.cos(th); s=np.sin(th)
        w=self.m[:,None]*self.A
        J=self.g[:,None,None]*np.stack([c.T@w,s.T@w],axis=1)
        v1=self.A@u[:,0,:].T; v2=self.A@u[:,1,:].T
        a=((s*v1-c*v2)*self.g)@self.k
        F=-self.beta*np.sum(u*u,axis=(1,2),keepdims=True)*u-J
        if mask is not None:
            a=((s*v1-c*v2)*self.g*mask)@self.k; F=F*mask[:,None,None]
        return a,F
    def rhs(self,t,z):
        q,v,u,p=self.unpack(z); a,F=self.force(q,u)
        return self.pack(v,a,p,-self.om**2*u+F)
    def energy(self,z):
        q,v,u,p=self.unpack(z); th=q@self.k.T
        J=self.g[:,None,None]*np.stack([np.cos(th).T@(self.m[:,None]*self.A),np.sin(th).T@(self.m[:,None]*self.A)],axis=1)
        return .5*np.sum(self.m[:,None]*v*v)+.5*np.sum(p*p+self.om**2*u*u)+self.beta/4*np.sum(np.sum(u*u,axis=(1,2))**2)+np.sum(J*u)
    def momentum(self,z):
        q,v,u,p=self.unpack(z)
        return np.sum(self.m[:,None]*v,axis=0)+np.sum((np.sum(p[:,1,:]*u[:,0,:]-p[:,0,:]*u[:,1,:],axis=1))[:,None]*self.k,axis=0)
    def Aflow(self,z,h):
        q,v,u,p=self.unpack(z); c=np.cos(h*self.om); s=np.sin(h*self.om)
        return self.pack(q+h*v,v,c*u+s*p/self.om,c*p-s*self.om*u)
    def Bflow(self,z,h,mask=None):
        q,v,u,p=self.unpack(z); a,F=self.force(q,u,mask)
        return self.pack(q,v+h*a,u,p+h*F)
    def S(self,z,h,mask=None): return self.Aflow(self.Bflow(self.Aflow(z,h/2),h,mask),h/2)
    def Y(self,z,h,mask=None):
        w=1/(2-2**(1/3)); return self.S(self.S(self.S(z,w*h,mask),(1-2*w)*h,mask),w*h,mask)
    def ref(self,T):
        sol=solve_ivp(self.rhs,(0,T),self.z,method='DOP853',rtol=2e-12,atol=2e-14,dense_output=True)
        assert sol.success; return sol
    def transfer(self,z,mask):
        # Separate blocks and reassemble; no hidden state is silently deleted.
        q,v,u,p=self.unpack(z); uu=np.empty_like(u); pp=np.empty_like(p)
        uu[mask]=u[mask]; uu[~mask]=u[~mask]; pp[mask]=p[mask]; pp[~mask]=p[~mask]
        return self.pack(q,v,uu,pp)
    def load_from_field(self,sol,t,h):
        # Causal derivative of field canonical momentum using seven past samples.
        # No particle data are supplied to the derivative or inverse.
        x=-np.arange(7,dtype=float)
        V=x[None,:]**np.arange(7)[:,None]
        b=np.zeros(7); b[1]=1
        d1=np.linalg.solve(V,b)/h
        b[:]=0; b[2]=2
        d2=np.linalg.solve(V,b)/h**2
        U=[]; P=[]
        for a in x:
            _,_,u,p=self.unpack(sol.sol(t+a*h)); U.append(u); P.append(p)
        u=U[0]; p=P[0]; P=np.array(P)
        pd=np.tensordot(d1,P,axes=1); pdd=np.tensordot(d2,P,axes=1)
        s=np.sum(u*u,axis=(1,2),keepdims=True); sd=2*np.sum(u*p,axis=(1,2),keepdims=True)
        J=-(pd+self.om**2*u+self.beta*s*u)/self.g[:,None,None]
        Jd=-(pdd+self.om**2*p+self.beta*(sd*u+s*p))/self.g[:,None,None]
        return J[:,0,0]+1j*J[:,1,0], Jd[:,0,0]+1j*Jd[:,1,0]
    def inverse(self,r,rd):
        n=self.n; E=np.eye(3,dtype=int); candidates=[]
        for a in range(3):
            def get(k,der=False):
                return (rd if der else r)[self.idx[tuple(k)]]
            s=np.array([sum(self.m)]+[get(l*E[a]) for l in range(1,2*n)])
            H=np.array([s[i:i+n] for i in range(n)])
            candidates.append((np.linalg.cond(H),a,s,H))
        cond,a,s,H=min(candidates,key=lambda x:x[0])
        co=np.linalg.solve(H,-s[n:]); z=np.roots(np.r_[1,co[::-1]])
        V=z[None,:]**np.arange(n)[:,None]
        m=np.linalg.solve(V,s[:n])
        z=z/abs(z); V=z[None,:]**np.arange(n)[:,None]
        m=np.linalg.solve(V,s[:n])
        Q=np.zeros((n,3)); W=np.zeros_like(Q)
        Q[:,a]=np.angle(z)
        l=np.arange(1,n+1)
        W[:,a]=np.real(np.linalg.solve(z[None,:]**l[:,None],np.array([get(i*E[a],True)/(1j*i) for i in l]))/m)
        for b in range(3):
            if b==a: continue
            y=np.linalg.solve(V,np.array([get(i*E[a]+E[b]) for i in range(n)]))/m
            Q[:,b]=np.angle(y)
            vd=np.linalg.solve(V,np.array([get(i*E[a]+E[b],True)/1j for i in range(n)]))
            # l v_a factor depends on l; subtract in observation space, then invert.
            rhs=np.array([get(i*E[a]+E[b],True)/1j for i in range(n)])-np.arange(n)*(V@(m*y*W[:,a]))
            W[:,b]=np.real(np.linalg.solve(V,rhs)/(m*y))
        order=np.argsort(m.real)
        return Q[order],W[order],m.real[order],cond,a

class IntegratedTensor(unittest.TestCase):
    def test_reciprocity_and_composition(self):
        for n in [3,5,8]:
            M=Model(n,410+n); T=.4; ref=M.ref(T).y[:,-1]
            q,v,u,p=M.unpack(M.z); a,F=M.force(q,u)
            # Test the gradient in an arbitrary common direction, independent central difference.
            rng=np.random.default_rng(12); dq=rng.normal(size=q.shape); du=rng.normal(size=u.shape)
            h=1e-6
            ep=M.energy(M.pack(q+h*dq,v,u+h*du,p)); em=M.energy(M.pack(q-h*dq,v,u-h*du,p))
            analytic=-np.sum(M.m[:,None]*a*dq)+np.sum((M.om**2*u-F)*du)
            grad=abs((ep-em)/(2*h)-analytic)
            self.assertLess(grad,1e-7)
            print('TENSOR_GRAD',n,M.nk,grad,flush=True)
            for steps in [16,32,64,128]:
                z=M.z.copy(); transfers=0; h=T/steps
                for j in range(steps):
                    # State-dependent split; keep both blocks and change membership without loss.
                    _,_,u,p=M.unpack(z)
                    mask=np.sum(p*p+M.om**2*u*u,axis=(1,2))>np.median(np.sum(p*p+M.om**2*u*u,axis=(1,2)))
                    z2=M.transfer(z,mask); transfers+=int(np.max(abs(z2-z))==0)
                    z=M.Y(z2,h)
                q,v,u,p=M.unpack(z); qr,vr,ur,pr=M.unpack(ref)
                err=np.max(abs(z-ref)); e=abs(M.energy(z)-M.energy(M.z)); mom=np.max(abs(M.momentum(z)-M.momentum(M.z)))
                print('TENSOR_COMP',n,steps,'state',err,'position',np.max(abs(q-qr)),'field',np.sqrt(np.mean((u-ur)**2)),'energy',e,'momentum',mom,'transfer',transfers,flush=True)
                self.assertEqual(transfers,steps)
            self.assertLess(err,1e-6); self.assertLess(mom,1e-10)
            # Independent ablation: remove reciprocal coupling of high spatial modes in both sectors.
            mask=np.max(abs(M.k),axis=1)<=2
            z=M.z.copy()
            for j in range(128): z=M.Y(z,T/128,mask)
            print('TENSOR_ABLATION',n,'retained',int(sum(mask)),'full',M.nk,'position',np.max(abs(M.unpack(z)[0]-qr)),flush=True)
    def test_causal_field_inverse(self):
        for n in [3,5,8]:
            M=Model(n,719+n); sol=M.ref(.4)
            for h in [.006,.003,.0015]:
                errs=[]; verr=[]; merr=[]; cond=[]
                for t in [.15,.25,.4]:
                    rho,rd=M.load_from_field(sol,t,h)
                    q,v,m,c,a=M.inverse(rho,rd)
                    qr,vr,_,_=M.unpack(sol.sol(t))
                    er=np.max(abs(np.angle(np.exp(1j*(q-qr)))))
                    errs.append(er); verr.append(np.max(abs(v-vr))); merr.append(np.max(abs(m-M.m))); cond.append(c)
                print('FIELD_INVERSE',n,h,'position',max(errs),'velocity',max(verr),'mass',max(merr),'cond',max(cond),flush=True)
            self.assertLess(max(errs),2e-5); self.assertLess(max(verr),2e-3)
    def test_projection_obstruction(self):
        # Same single-axis Fourier load; different transverse configurations.
        M=Model(3,812); q,v,u,p=M.unpack(M.z)
        b=q.copy(); b[:,1]+=[.1,-.2,.3]
        a1,F1=M.force(q,u); a2,F2=M.force(b,u)
        mask=(M.k[:,1]==0)&(M.k[:,2]==0)
        same=np.max(abs((F1-F2)[mask,:,0])); different=np.max(abs(F1-F2))
        print('FIELD_OBSTRUCTION',same,different,flush=True)
        self.assertLess(same,1e-14); self.assertGreater(different,1e-3)
