"""Exact rational Bernstein defect certificates for a reciprocal polynomial system.
Float endpoints are interpreted as exact binary rationals; certificate arithmetic is exact.
"""
from fractions import Fraction as Q
from math import comb
import unittest
import numpy as np
from scipy.integrate import solve_ivp

def add(a,b):
    c=[Q(0)]*max(len(a),len(b))
    for j,x in enumerate(a):c[j]+=x
    for j,x in enumerate(b):c[j]+=x
    return c
def scale(a,c):return [c*x for x in a]
def mul(a,b):
    c=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return c
def bern(a,d):
    return [sum((a[j]*Q(comb(i,j),comb(d,j)) for j in range(min(i+1,len(a)))),Q(0)) for i in range(d+1)]

def field(P,n):
    # q_i' = v_i; v_i'=-q_i-q_i^3/5-u/(5n)
    # u'=p; p'=-u-u^3/5-sum(q_i)/(5n).
    q=P[:n];v=P[n:2*n];u=P[-2];p=P[-1]
    def restoring(x):return scale(add(x,scale(mul(mul(x,x),x),Q(1,5))),-1)
    g=Q(1,5*n)
    a=[add(restoring(x),scale(u,-g)) for x in q]
    A=restoring(u)
    for x in q:A=add(A,scale(x,-g))
    return v+a+[p,A]

def cert(a,b,h,n):
    a=[Q(float(x)) for x in a];b=[Q(float(x)) for x in b]
    f=[x[0] for x in field([[x] for x in a],n)]
    g=[x[0] for x in field([[x] for x in b],n)]
    P=[[x,h*y,3*(z-x)-h*(2*y+w),2*(x-z)+h*(y+w)] for x,z,y,w in zip(a,b,f,g)]
    F=field(P,n)
    r=[add([Q(j)*p[j]/h for j in range(1,4)],scale(f,-1)) for p,f in zip(P,F)]
    D=max(abs(x) for z in r for x in bern(z,9))
    A=max(abs(x) for z in P for x in bern(z,3))
    return D,A

def numeric(z,n):
    q=z[:n];v=z[n:2*n];u,p=z[-2:]
    return np.r_[v,-q-q**3/5-u/(5*n),p,-u-u**3/5-sum(q)/(5*n)]

def replay(n,z0,N):
    h=Q(1,2*N);dt=float(h); z=z0.copy(); E=Q(0);M=Q(0);D=Q(0)
    # ||DF||_inf <= 1+3*4/5+1/5=18/5 on [-2,2]^(2n+2).
    L=Q(18,5); Amax=Q(0)
    states=[z.copy()]
    for i in range(N):
        a=numeric(z,n);b=numeric(z+dt*a/2,n);c=numeric(z+dt*b/2,n);d=numeric(z+dt*c,n)
        y=z+dt*(a+2*b+2*c+d)/6
        r,A=cert(z,y,h,n);D=max(D,r);Amax=max(Amax,A)
        # e^(Lh) <= 1/(1-Lh); valid for 0<Lh<1.
        # Uniform bound on the whole segment, by bootstrap into the tube.
        E=(E+h*r)/(1-L*h)
        assert A+E<2
        M=max(M,E);z=y;states.append(z.copy())
    return M,D,np.array(states),Amax

class ExactRemissiveCertificate(unittest.TestCase):
    def test_reciprocal_rational_certificate(self):
        for n in [3,5,8]:
            rng=np.random.default_rng(220+n)
            z0=rng.uniform(-.6,.6,2*n+2)
            previous=None;N=8;target=Q(1,10**7)
            while True:
                B,D,S,A=replay(n,z0,N)
                print('RATIONAL_REPLAY',n,N,'uniform_bound',float(B),'defect',float(D),'tube',float(A+B),flush=True)
                if B<=target:break
                if previous is not None: self.assertLess(B,previous)
                previous=B;N*=2;self.assertLessEqual(N,256)
            ref=solve_ivp(lambda t,z:numeric(z,n),(0,.5),z0,rtol=2e-13,atol=2e-15,method='DOP853',t_eval=np.linspace(0,.5,N+1))
            error=np.max(abs(S-ref.y.T))
            print('RATIONAL_ACCEPT',n,N,'bound',float(B),'sample_error',error,flush=True)
            self.assertLessEqual(error,float(B)+1e-13)
