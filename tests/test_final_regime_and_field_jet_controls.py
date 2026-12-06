"""Generic multivariate moment representation of Newton/1PN and causal tensor jets."""
import unittest
import numpy as np
from itertools import product
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from test_local_tensor_director_atlas import Local,moments_inverse
from test_closed_internal_tensor_moments import recover
from test_separate_synthetic_regimes import config,exact_acc,pn

class FinalRegimeControls(unittest.TestCase):
    def test_closed_newton_pn_moments(self):
        K=np.array(list(product(range(-2,3),repeat=3))); ix={tuple(k):i for i,k in enumerate(K)}
        B=list(product(range(2),repeat=3))
        for n in [3,5]:
            q,v,m=config(n,np.random.default_rng(3910+n))
            def encode(q,v):
                A=np.exp(1j*q@K.T); return m@A,1j*np.sum(m[:,None]*A*(v@K.T),axis=0)
            def decode(r,s):
                Q,lo,cond=moments_inverse(lambda k:r[ix[tuple(k)]],n,B)
                A=np.exp(1j*K@Q.T); mass=np.linalg.lstsq(A,r,rcond=None)[0].real
                order=np.argsort(mass); Q=Q[order]; A=A[:,order]
                C=1j*np.einsum('ki,kj,i->kij',A,K,m).reshape(len(K),3*n)
                V=np.linalg.lstsq(np.r_[C.real,C.imag],np.r_[s.real,s.imag],rcond=None)[0].reshape(n,3)
                return Q,V
            for c in [np.inf,16.]:
                acc=lambda q,v:exact_acc(q,m)+(pn(q,v,m)/c**2 if np.isfinite(c) else 0.)
                def rhs(t,z):
                    Q,V=z.reshape(2,n,3);return np.r_[V.ravel(),acc(Q,V).ravel()]
                def momrhs(t,Y):
                    r,s=Y.reshape(2,-1); Q,V=decode(r,s); a=acc(Q,V)
                    D=np.sum(m[:,None]*np.exp(1j*Q@K.T)*(1j*(a@K.T)-(V@K.T)**2),axis=0)
                    return np.r_[s,D]
                T=.06; times=np.linspace(0,T,7)
                ref=solve_ivp(rhs,(0,T),np.r_[q.ravel(),v.ravel()],rtol=2e-12,atol=2e-14,method='DOP853',t_eval=times)
                s=solve_ivp(momrhs,(0,T),np.r_[encode(q,v)],rtol=2e-11,atol=2e-13,method='DOP853',t_eval=times)
                self.assertTrue(s.success and ref.success)
                err=0.
                for A,z in zip(s.y.T,ref.y.T):
                    Q,V=decode(*A.reshape(2,-1)); qr,vr=z.reshape(2,n,3)
                    err=max(err,np.max(abs(Q-qr)),np.max(abs(V-vr)))
                print('CLOSED_REGIME',n,c,err,flush=True);self.assertLess(err,1e-7)
    def test_causal_full_tensor_jets(self):
        for n in [3,5,8]:
            M=Local(n,3,7350+n); sol=M.ref(.25)
            qr,vr,dr,wr,_,_=M.unpack(sol.sol(.25))
            rows=[]
            for h in [.006,.003,.0015]:
                x=-np.arange(7,dtype=float); V=x[None,:]**np.arange(7)[:,None]
                b=np.zeros(7);b[1]=1;d1=np.linalg.solve(V,b)/h
                b[:]=0;b[2]=2;d2=np.linalg.solve(V,b)/h**2
                P=np.array([M.unpack(sol.sol(.25+j*h))[-1] for j in x])
                u=M.unpack(sol.sol(.25))[-2];p=P[0]
                f=M.B@u; fp=M.B@p
                Gd=M.beta*M.BT@(2*np.sum(f*fp,axis=1)[:,None]*f+np.sum(f*f,axis=1)[:,None]*fp)
                J=-(np.tensordot(d1,P,axes=1)+M.om2[:,None]*u+M.local_grad(u))/M.w[:,None]
                L=-(np.tensordot(d2,P,axes=1)+M.om2[:,None]*p+Gd)/M.w[:,None]
                q,v,d,w,low=recover(M,J,L)
                D=np.linalg.norm(np.angle(np.exp(1j*(q[:,None,:]-qr[None,:,:]))),axis=2)
                i,j=linear_sum_assignment(D);sign=np.where(np.sum(d[i]*dr[j],axis=1)>=0,1.,-1.)[:,None]
                errs=[max(D[i,j]),np.max(abs(v[i]-vr[j])),np.max(abs(sign*d[i]-dr[j])),np.max(abs(sign*w[i]-wr[j]))]
                rows.append(errs)
                print('FULL_FIELD_JETS',n,h,errs,low,flush=True)
            self.assertLess(max(rows[-1]),1e-4)
