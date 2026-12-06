"""Validated continuous defect for the full finite local tensor ODE, small-cut pilot.
All stored model constants are interpreted as exact binary rationals; trigonometry
is enclosed with mpmath interval arithmetic. No claim about the continuum PDE.
"""
import unittest
import numpy as np
import mpmath as mp
from test_local_tensor_director_atlas import Local,E
mp.iv.dps=40
dn=lambda x:np.nextafter(x,-np.inf)
up=lambda x:np.nextafter(x,np.inf)
class I:
    def __init__(self,a,b=None):
        self.a=np.asarray(a,dtype=float);self.b=self.a if b is None else np.asarray(b,dtype=float)
    def __add__(self,o):
        o=asI(o);return I(dn(self.a+o.a),up(self.b+o.b))
    __radd__=__add__
    def __neg__(self):return I(-self.b,-self.a)
    def __sub__(self,o):return self+-asI(o)
    def __rsub__(self,o):return asI(o)+-self
    def __mul__(self,o):
        o=asI(o);z=np.stack(np.broadcast_arrays(self.a*o.a,self.a*o.b,self.b*o.a,self.b*o.b))
        return I(dn(z.min(axis=0)),up(z.max(axis=0)))
    __rmul__=__mul__
    def __truediv__(self,o):
        o=asI(o);assert np.all((o.a>0)|(o.b<0));return self*I(dn(1/o.b),up(1/o.a))
    def __getitem__(self,i):return I(self.a[i],self.b[i])
    @property
    def T(self):return I(self.a.T,self.b.T)
    def reshape(self,*s):return I(self.a.reshape(*s),self.b.reshape(*s))
    def sum(self,axis):
        a=np.moveaxis(self.a,axis,0);b=np.moveaxis(self.b,axis,0)
        r=I(np.zeros(a.shape[1:]))
        for j in range(len(a)):r=r+I(a[j],b[j])
        return r
    def __matmul__(self,o):
        o=asI(o);assert self.a.ndim==o.a.ndim==2
        r=I(np.zeros((self.a.shape[0],o.a.shape[1])))
        for j in range(self.a.shape[1]):r=r+self[:,j:j+1]*o[j:j+1,:]
        return r
    def mag(self):return float(np.max(np.maximum(abs(self.a),abs(self.b))))
    def trig(self,fn):
        a=[];b=[]
        for lo,hi in zip(self.a.ravel(),self.b.ravel()):
            x=fn(mp.iv.mpf([float(lo),float(hi)]))
            a.append(dn(float(x.a)));b.append(up(float(x.b)))
        return I(np.array(a).reshape(self.a.shape),np.array(b).reshape(self.a.shape))
def asI(x):return x if isinstance(x,I) else I(x)
def cat(xs,axis=0):return I(np.concatenate([x.a for x in xs],axis),np.concatenate([x.b for x in xs],axis))
def choose(mask,x,y):return I(np.where(mask,x.a,y.a),np.where(mask,x.b,y.b))
class J:
    def __init__(self,x,d=None,dd=None):
        self.x=asI(x);self.d=I(np.zeros_like(self.x.a)) if d is None else asI(d);self.dd=I(np.zeros_like(self.x.a)) if dd is None else asI(dd)
    def __add__(self,o):
        o=asJ(o);return J(self.x+o.x,self.d+o.d,self.dd+o.dd)
    __radd__=__add__
    def __neg__(self):return J(-self.x,-self.d,-self.dd)
    def __sub__(self,o):return self+-asJ(o)
    def __rsub__(self,o):return asJ(o)+-self
    def __mul__(self,o):
        o=asJ(o);return J(self.x*o.x,self.d*o.x+self.x*o.d,self.dd*o.x+2*self.d*o.d+self.x*o.dd)
    __rmul__=__mul__
    def __matmul__(self,o):
        o=asJ(o);return J(self.x@o.x,self.d@o.x+self.x@o.d,self.dd@o.x+2*(self.d@o.d)+self.x@o.dd)
    def __getitem__(self,i):return J(self.x[i],self.d[i],self.dd[i])
    @property
    def T(self):return J(self.x.T,self.d.T,self.dd.T)
    def reshape(self,*s):return J(self.x.reshape(*s),self.d.reshape(*s),self.dd.reshape(*s))
    def sum(self,axis):return J(self.x.sum(axis),self.d.sum(axis),self.dd.sum(axis))
    def sincos(self):
        s=self.x.trig(mp.iv.sin);c=self.x.trig(mp.iv.cos)
        return J(s,c*self.d,c*self.dd-s*self.d*self.d),J(c,-s*self.d,-s*self.dd-c*self.d*self.d)
def asJ(x):return x if isinstance(x,J) else J(x)
def jc(xs,axis=0):return J(cat([x.x for x in xs],axis),cat([x.d for x in xs],axis),cat([x.dd for x in xs],axis))
def sel(m,x,y):return J(choose(m,x.x,y.x),choose(m,x.d,y.d),choose(m,x.dd,y.dd))

def field(M,Z):
    n=M.n;k=len(M.k)
    q,v,d,w=[Z[3*n*i:3*n*(i+1)].reshape(n,3) for i in range(4)]
    u=Z[12*n:12*n+6*k].reshape(k,6);p=Z[12*n+6*k:].reshape(k,6)
    K=J(M.k);s,c=(q@K.T).sincos()
    B=sel(M.sine,s,c)*float(np.sqrt(2));D=sel(M.sine,c,-s)*float(np.sqrt(2))
    B=jc([J(np.ones((n,1))),B[:,1:]],1);D=jc([J(np.zeros((n,1))),D[:,1:]],1)
    A=jc([J(np.ones((n,1)))]+[((d@J(E[j]))*d).sum(1).reshape(n,1) for j in range(1,6)],1)
    source=(B.T@A)*M.w[:,None]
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

class ContinuousTensorPilot(unittest.TestCase):
    def test_full_finite_tensor_defect(self):
        for n in [3]:
            M=Local(n,1,8421+n);T=1/64;previous=None
            for N in [8,16,32]:
                h=T/N;z=M.z.copy();err=I(0.);largest=0.;maxR=maxL=0.
                for i in range(N):
                    y=M.step(z,h);R,L=enclosure(M,z,y,h)
                    assert L*h<1
                    # exponential bound 1/(1-Lh) and tube bootstrap.
                    err=(I(err.b)+I(h)*R)/(I(1)-I(h)*L)
                    assert err.b<.001
                    largest=max(largest,float(err.b));maxR=max(maxR,R);maxL=max(maxL,L);z=y
                ref=M.ref(T,2e-13).y[:,-1]
                print('TENSOR_CERT_PILOT',n,N,'uniform_bound',largest,'residual_bound',maxR,'L_bound',maxL,'endpoint_check',np.max(abs(z-ref)),flush=True)
                self.assertLess(np.max(abs(z-ref)),largest+1e-13)
                if previous is not None:self.assertLess(largest,previous)
                previous=largest
                if largest<1e-6:break
            self.assertLess(largest,1e-6)
