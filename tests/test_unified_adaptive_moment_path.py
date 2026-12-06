"""Unified enrichment, causal replay, adaptive chart and closed-moment integration."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from test_adaptive_closed_atlas_path import K,encode,invert,pack,unpack
from test_local_tensor_director_atlas import Local,E
from test_joint_spacetime_finite_residual import embed

def start(M):
    q,v,d,w,u,p=M.unpack(M.z); J,L=encode(M,q,v,d,w)
    return pack(u,p,J,L)

def flow(M,y,choices):
    u,p,J,L=unpack(M,y);q,v,d,w,b,ratio,gap=invert(M,J,L);choices.add(b)
    a,dd,F=M.force(q,d,u);X=np.exp(1j*K@q.T); vel=K@v.T
    S=M.signatures(d)
    Sd=2*np.einsum('ni,cij,nj->nc',d,E,w);Sd[:,0]=0
    Sdd=2*(np.einsum('ni,cij,nj->nc',w,E,w)+np.einsum('ni,cij,nj->nc',d,E,dd));Sdd[:,0]=0
    Ld=(X*(1j*(K@a.T)-vel**2))@S+2*(1j*X*vel)@Sd+X@Sdd
    return pack(p,-M.om2[:,None]*u+F,L,Ld)

def advance(M,y,t,T,choices):
    s=solve_ivp(lambda t,y:flow(M,y,choices),(t,T),y,method='DOP853',rtol=2e-10,atol=2e-12)
    assert s.success
    return s.y[:,-1]

def decode(M,y):
    u,p,J,L=unpack(M,y);q,v,d,w,*_=invert(M,J,L);return M.pack(q,v,d,w,u,p)

def errors(M,z,truth):
    q,v,d,w,u,p=M.unpack(z);qr,vr,dr,wr,ur,pr=M.unpack(truth)
    D=np.linalg.norm(np.angle(np.exp(1j*(q[:,None,:]-qr[None,:,:]))),axis=2)
    i,j=linear_sum_assignment(D)
    sign=np.where(np.sum(d[i]*dr[j],axis=1)>=0,1.,-1.)[:,None]
    return np.array([max(D[i,j]),np.max(abs(v[i]-vr[j])),np.max(abs(sign*d[i]-dr[j])),np.max(abs(sign*w[i]-wr[j])),np.max(abs(u-ur)),np.max(abs(p-pr))])

class UnifiedPath(unittest.TestCase):
    def test_joint_online_path(self):
        for n in [3,8]:
            models=[Local(n,k,5600+n) for k in [1,2,3]]
            R=models[-1];T=.25;level=0;M=models[0];y=start(M);t=0.;acc=0.;events=[];choices=set(); hist=[]
            while t<T-1e-13:
                u,p,J,L=unpack(M,y)
                h=min(.04/np.sqrt(1+np.sum(p*p+M.om2[:,None]*u*u)),T-t)
                yn=advance(M,y,t,t+h,choices)
                z=decode(M,yn);full=embed(M,R,z)
                defect=np.max(abs(embed(M,R,M.rhs(t+h,z))-R.rhs(t+h,full)))
                acc+=h*defect;t+=h;y=yn
                if acc>.002 and level<2:
                    level+=1;M=models[level]
                    y=advance(M,start(M),0.,t,choices)
                    events.append((t,M.K,acc));acc=0.
                hist.append((t,embed(M,R,decode(M,y))))
            ref=R.ref(T);err=np.max([errors(R,z,ref.sol(t)) for t,z in hist],axis=0)
            final=errors(R,hist[-1][1],ref.sol(T))
            print('UNIFIED_PATH',n,'events',events,'bases',sorted(choices),'max_errors',err.tolist(),'final_errors',final.tolist(),flush=True)
            self.assertEqual(level,2);self.assertLess(max(final),2e-6)
    def test_chart_switch_in_motion(self):
        M=Local(8,1,831);q,v,d,w,u,p=M.unpack(M.z)
        from itertools import product
        q=np.array(list(product([-1.,1.],repeat=3)));v=np.zeros_like(q)
        # Approach along one edge, no coincidence; no changing initial data during integration.
        v[1]=[0,0,-4.6];M.z=M.pack(q,v,d,w,u,p)
        T=.4;Y=start(M);choices=set()
        sol=solve_ivp(lambda t,y:flow(M,y,choices),(0,T),Y,method='DOP853',rtol=2e-10,atol=2e-12,t_eval=np.linspace(0,T,21))
        self.assertTrue(sol.success)
        ref=M.ref(T);err=0.;selected=[]
        for t,y in zip(sol.t,sol.y.T):
            U,P,J,L=unpack(M,y);Q,V,D,W,b,ratio,gap=invert(M,J,L);selected.append(b)
            err=max(err,max(errors(M,M.pack(Q,V,D,W,U,P),ref.sol(t))))
        print('CHART_ONLINE_SWITCH','choices',sorted(choices),'samples',selected,'error',err,flush=True)
        self.assertIn(8,choices);self.assertIn(20,choices);self.assertLess(err,2e-6)
