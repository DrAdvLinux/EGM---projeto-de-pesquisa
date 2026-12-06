"""Finite tensor trajectory replay, interval certification and bounded physical impulses.
Target constants are frozen binary64 coefficients, not a continuum PDE.
"""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_validated_tensor_continuous_pilot import I,J,jc,sel
from test_local_tensor_director_atlas import Local,E
from test_autonomous_enrichment_replay import Weighted
from test_joint_spacetime_finite_residual import embed
def field(M,Z):
    n=M.n;k=len(M.k)
    q,v,d,w=[Z[3*n*i:3*n*(i+1)].reshape(n,3) for i in range(4)]
    u=Z[12*n:12*n+6*k].reshape(k,6);p=Z[12*n+6*k:].reshape(k,6)
    K=J(M.k);s,c=(q@K.T).sincos()
    B=sel(M.sine,s,c)*float(np.sqrt(2));D=sel(M.sine,c,-s)*float(np.sqrt(2))
    B=jc([J(np.ones((n,1))),B[:,1:]],1);D=jc([J(np.zeros((n,1))),D[:,1:]],1)
    A=jc([J(np.ones((n,1)))]+[((d@J(E[j]))*d).sum(1).reshape(n,1) for j in range(1,6)],1)
    source=(B.T@(A*M.m[:,None]))*M.w[:,None]
    a=-(((A@u.T)*D)*M.w)@K
    U=B@(u*M.w[:,None])
    internal=-M.lam*((d*d).sum(1).reshape(n,1)-1)*d
    for j in range(1,6):internal=internal-2*(d@J(E[j]))*U[:,j:j+1]
    internal=internal*(1/M.mu)
    f=J(M.B)@u
    # Reference discretization uses stored binary BT, including quadrature weights.
    grad=M.beta*(J(M.BT)@((f*f).sum(1).reshape(-1,1)*f))
    P=-u*M.om2[:,None]-grad-source
    return jc([x.reshape(-1) for x in [v,a,w,internal,p,P]])

def enclosure(M,a,b,h):
    a=I(a);b=I(b)
    # Hermite endpoints and slopes define a continuous polynomial exactly.
    f=I(M.rhs(0,a.a));g=I(M.rhs(0,b.a))
    c0=a;c1=f*h;c2=3*(b-a)-h*(2*f+g);c3=2*(a-b)+h*(f+g)
    def path(s):
        return J(c0+s*(c1+s*(c2+s*c3)),(c1+s*(2*c2+s*3*c3))/h,(2*c2+s*6*c3)/(h*h))
    mid=path(I(.5));whole=path(I(0.,1.))
    F=field(M,mid);W=field(M,whole)
    r0=mid.d-F.x;r1=mid.dd-F.d;r2=6*c3/(h*h*h)-W.dd
    R=(I(r0.mag())+I(h/2)*r1.mag()+I(h*h/8)*r2.mag()).b.item()
    box=whole.x+I(-.001,.001)
    L=field(M,J(box,I(-np.ones_like(box.a),np.ones_like(box.a)))).d.mag()
    return R,L


def propagate(e,h,R,L):
    # Subdivide only the scalar exponential majorant, not the physical step.
    # m chosen with Lh/m <= 1/4; exp(Lh) <= (1-Lh/m)^(-m).
    x=I(h)*L; m=1
    while x.b/m>.25:m*=2
    factor=I(1)/(I(1)-x/m)
    a=I(e)+I(h)*R
    for j in range(m):a=a*factor
    return a

def replay(M,R,h,N,eps):
    # Generate and validate all segments; preserve rejected paths in caller.
    z=M.z.copy();e=0.;peak=0.;limits=[];path=[embed(M,R,z)]
    for j in range(N):
        y=M.step(z,h);a=embed(M,R,z);b=embed(M,R,y)
        D,L=enclosure(R,a,b,h)
        E=propagate(e,h,D,L)
        peak=max(peak,float(E.b));limits.append((D,L,float(E.b)))
        if E.b>=.001 or E.b>eps:
            return False,peak,path,limits,j
        e=float(E.b);z=y;path.append(b)
    return True,peak,path,limits,N

class Closure(unittest.TestCase):
    def test_certified_retrospective_prospective(self):
        # Same full target throughout. Start with fewer modes, reject on certificate,
        # replay all elapsed intervals, then continue using accepted bound.
        for n,K,spread in [(3,2,1.),(5,2,2.),(8,3,1.)]:
            T=1/128;N=4;h=T/N;eps=1e-6
            R=Weighted(n,K,614+n,spread);M=Weighted(n,1,614+n,spread)
            # first segment of low-cut history
            a=embed(M,R,M.z);b=embed(M,R,M.step(M.z,h))
            D,L=enclosure(R,a,b,h);bad=float(propagate(0.,h,D,L).b)
            print('ENC_LOW_REJECT',n,K,'Lh',float((I(h)*L).b),'candidate_bound',bad,flush=True)
            self.assertGreater(bad,eps)
            # Full target replay from original data (past interval then future).
            ok,bound,path,limits,j=replay(R,R,h,N,eps)
            while not ok and N<32:
                print('ENC_REJECT',n,K,N,bound,j,flush=True)
                N*=2;h=T/N;ok,bound,path,limits,j=replay(R,R,h,N,eps)
            self.assertTrue(ok)
            ref=R.ref(T,2e-13);err=np.max(abs(np.array(path)-ref.sol(np.arange(N+1)*h).T))
            print('ENC_CERT',n,K,spread,'N',N,'rejected_low_bound',bad,'uniform',bound,'sample',err,'L',max(x[1] for x in limits),'residual',max(x[0] for x in limits),flush=True)
            self.assertLessEqual(err,bound+1e-12)
            # Physical impulse and initial uncertainty propagated separately, same tube.
            delta=1e-8; E=0.; physical=0.;tau=N//2
            for j,(D,L,_) in enumerate(limits):
                if j==tau:physical=float((I(physical)+I(delta)).b)
                physical=float(propagate(physical,h,0.,L).b)
                E=float(propagate(E,h,D,L).b)
                self.assertLess(float((I(E)+I(physical)).b),.001)
            base=ref.sol(tau*h);p=base.copy();p[3*n]+=delta
            s=solve_ivp(R.rhs,(tau*h,T),p,rtol=2e-13,atol=2e-15,method='DOP853')
            self.assertTrue(s.success)
            obs=np.max(abs(s.y[:,-1]-path[-1]))
            total=float((I(E)+I(physical)).b)
            print('ENC_PHYSICAL',n,'impulse',delta,'mat_bound',E,'phys_bound',physical,'total_bound',total,'observed',obs,flush=True)
            self.assertLessEqual(obs,total+1e-12)
    def test_defect_adversarial(self):
        M=Local(3,1,830);h=1/512
        a=M.z.copy();b=M.step(a,h)
        R,L=enclosure(M,a,b,h)
        b[0]+=.0001
        D,J=enclosure(M,a,b,h)
        bound=float(propagate(0.,h,D,J).b)
        print('ENC_ADVERSARY','baseline',R,'corrupt_residual',D,'bound',bound,flush=True)
        self.assertGreater(bound,1e-6)
