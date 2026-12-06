"""Generic closed tensor-source moment dynamics on a regular quotient chart."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from itertools import product
from test_local_tensor_director_atlas import Local,E,moments_inverse

def encode(M,q,v,d,w):
    B,D=M.basis(q); theta=v@M.k.T; A=M.signatures(d)
    Ad=2*np.einsum('ni,cij,nj->nc',d,E,w);Ad[:,0]=0
    return B.T@A,(D*theta).T@A+B.T@Ad

def recover(M,J,L):
    data={tuple(M.k[0]):J[0,0]+0j}
    for i in range(1,len(M.k),2):
        val=(J[i,0]+1j*J[i+1,0])/np.sqrt(2)
        data[tuple(M.k[i])]=val;data[tuple(-M.k[i])]=val.conj()
    q,low,cond=moments_inverse(lambda k:data[tuple(k)],M.n,list(product(range(2),repeat=3)))
    B,D=M.basis(q)
    mat=np.einsum('ik,kj->kij',D,M.k).reshape(len(M.k),-1)
    v=np.linalg.lstsq(mat,L[:,0],rcond=None)[0].reshape(M.n,3)
    A=np.linalg.lstsq(B.T,J,rcond=None)[0]
    Ad=np.linalg.lstsq(B.T,L-(D*(v@M.k.T)).T@A,rcond=None)[0]
    d=[];w=[]
    for a,b in zip(A,Ad):
        S=np.einsum('c,cij->ij',np.r_[0,a[1:]],E)
        ev,Q=np.linalg.eigh(S)
        x=np.sqrt(max(1e-15,1.5*ev[-1]))*Q[:,-1]
        # STF derivative of xx^T: T*x = |x|^2*w+(x*w)*x/3.
        T=np.einsum('c,cij->ij',np.r_[0,b[1:]],E)
        y=(T@x-x*(x@T@x)/(4*(x@x)))/(x@x)
        d.append(x);w.append(y)
    return q,v,np.array(d),np.array(w),low

def evolution(M,Y):
    u,p,J,L=Y.reshape(4,len(M.k),6)
    q,v,d,w,low=recover(M,J,L)
    a,b,F=M.force(q,d,u); B,D=M.basis(q); theta=v@M.k.T
    A=M.signatures(d)
    Ad=2*np.einsum('ni,cij,nj->nc',d,E,w);Ad[:,0]=0
    Add=2*(np.einsum('ni,cij,nj->nc',w,E,w)+np.einsum('ni,cij,nj->nc',d,E,b));Add[:,0]=0
    Ld=(D*(a@M.k.T)-B*theta**2).T@A+2*(D*theta).T@Ad+B.T@Add
    return np.r_[p.ravel(),(-M.om2[:,None]*u+F).ravel(),L.ravel(),Ld.ravel()]

class InternalMomentDynamics(unittest.TestCase):
    def test_closed_internal_moments(self):
        for n in [3,5,8]:
            M=Local(n,3,8140+n); q,v,d,w,u,p=M.unpack(M.z)
            J,L=encode(M,q,v,d,w)
            T=.12; ref=M.ref(T)
            Y=np.r_[u.ravel(),p.ravel(),J.ravel(),L.ravel()]
            rows=[]
            for tol in [1e-7,1e-9,1e-11]:
                sol=solve_ivp(lambda t,y:evolution(M,y),(0,T),Y,rtol=tol,atol=tol*.01,method='DOP853',t_eval=np.linspace(0,T,7))
                self.assertTrue(sol.success)
                err=np.zeros(6)
                for t,y in zip(sol.t,sol.y.T):
                    U,P,A,B=y.reshape(4,len(M.k),6)
                    Q,V,D,W,low=recover(M,A,B)
                    qr,vr,dr,wr,ur,pr=M.unpack(ref.sol(t))
                    dist=np.linalg.norm(np.angle(np.exp(1j*(Q[:,None,:]-qr[None,:,:]))),axis=2)
                    i,j=linear_sum_assignment(dist)
                    sign=np.where(np.sum(D[i]*dr[j],axis=1)>=0,1.,-1.)[:,None]
                    A1,B1=encode(M,Q,V,D,W)
                    val=[max(dist[i,j]),np.max(abs(V[i]-vr[j])),np.max(abs(sign*D[i]-dr[j])),np.max(abs(sign*W[i]-wr[j])),max(np.max(abs(U-ur)),np.max(abs(P-pr))),max(np.max(abs(A1-A)),np.max(abs(B1-B)))]
                    err=np.maximum(err,val)
                rows.append(err.tolist())
                print('INTERNAL_CLOSED',n,tol,'q_v_d_w_field_compat',err.tolist(),'dimension',len(Y),flush=True)
            self.assertLess(max(rows[-1]),1e-6)
