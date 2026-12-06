"""Public generic controls: harmonic expansion error and characteristic coupling.
No private research data; no Einstein or N-body evolution.
References: Dehnen (2014), arXiv:1405.2255; classical Poisson ball formula.
"""
import unittest, numpy as np
from numpy.linalg import norm, eigvalsh

def solid_jet(x,n,p):
    # homogeneous Legendre polynomial and its first two spatial derivatives
    I=np.eye(3); a=x@n; b=x@x
    h0,g0,k0=1.,np.zeros(3),np.zeros((3,3))
    h1,g1,k1=a,n.copy(),np.zeros((3,3))
    h,g,k=h0,g0.copy(),k0.copy()
    if p==0: return h,g,k
    h+=h1; g+=g1; k+=k1
    for l in range(2,p+1):
        c=(2*l-1)/l; f=(l-1)/l
        h2=c*a*h1-f*b*h0
        g2=c*(n*h1+a*g1)-f*(2*x*h0+b*g0)
        k2=c*(np.outer(n,g1)+np.outer(g1,n)+a*k1)-f*(2*I*h0+2*np.outer(x,g0)+2*np.outer(g0,x)+b*k0)
        h+=h2;g+=g2;k+=k2
        h0,g0,k0=h1,g1,k1
        h1,g1,k1=h2,g2,k2
    return h,g,k

def expansion(x,src,weights,p):
    h=0.;g=np.zeros(3);k=np.zeros((3,3))
    for y,w in zip(src,weights):
        d=norm(y);a,b,c=solid_jet(x/d,y/d,p)
        h+=w*a/d;g+=w*b/d**2;k+=w*c/d**3
    return h,g,k

def direct(x,src,weights):
    r=src-x; d=norm(r,axis=1)
    return (sum(weights/d),np.sum(weights[:,None]*r/d[:,None]**3,axis=0),
        sum(w*(3*np.outer(z,z)/a**5-np.eye(3)/a**3) for z,a,w in zip(r,d,weights)))

def bounds(a,p):
    b=(1+a)/2; delta=b-a
    tail=lambda q:q**(p+1)/(1-q)
    return np.array([tail(a),3*tail(b)/delta,10*tail(b)/delta**2])

def errors(v,w):
    return np.array([abs(v[0]-w[0]),norm(v[1]-w[1]),max(abs(eigvalsh(v[2]-w[2])))])

class RegionalControls(unittest.TestCase):
    def test_harmonic_jets_and_bounds(self):
        rng=np.random.default_rng(271828)
        src=np.array([[1.,0.,0.],[0.,1.3,0.],[0.,0.,-1.7]])
        weights=np.array([.2,.3,.5])
        directions=rng.normal(size=(24,3))
        directions/=norm(directions,axis=1)[:,None]
        for a in [.2,.5,.8]:
            pts=a*directions
            ref=[direct(x,src,weights) for x in pts]
            for p in [2,4,8,16]:
                mx=np.max([errors(expansion(x,src,weights,p),v) for x,v in zip(pts,ref)],axis=0)
                bd=bounds(a,p)
                self.assertTrue(np.all(mx<=bd+1e-12))
                print("harmonic",a,p,"max",*mx,"bound",*bd)
            orders=[next(p for p in range(300) if bounds(a,p)[j]<=1e-4) for j in range(3)]
            p=max(orders)
            mx=np.max([errors(expansion(x,src,weights,p),v) for x,v in zip(pts,ref)],axis=0)
            self.assertTrue(np.all(mx<=1e-4))
            print("adaptive",a,"orders",*orders,"max",*mx)
            self.assertLess(abs(np.trace(expansion(pts[0],src,weights,16)[2])),1e-10)

    def test_characteristic_interface(self):
        # e_t=b_x,b_t=e_x; w+=e+b moves left, w-=e-b moves right.
        # periodic length 2*pi; two subdomains exchange incoming traces.
        previous=None
        for N in (64,128,256,512):
            dx=2*np.pi/N; x=(np.arange(N)+.5)*dx
            plus=np.sin(x)+.2*np.cos(2*x); minus=.7*np.cos(x)-.1*np.sin(3*x)
            p0,m0=plus.copy(),minus.copy()
            cut=N//2; steps=N//2; dt=dx/2; T=steps*dt
            for _ in range(steps):
                # simultaneous old-time neighbor traces
                pL,pR=plus[:cut],plus[cut:];mL,mR=minus[:cut],minus[cut:]
                pn=np.r_[.5*(pL+np.r_[pL[1:],pR[0]]),.5*(pR+np.r_[pR[1:],pL[0]])]
                mn=np.r_[.5*(mL+np.r_[mR[-1],mL[:-1]]),.5*(mR+np.r_[mL[-1],mR[:-1]])]
                self.assertTrue(np.array_equal(pn,.5*(plus+np.roll(plus,-1))))
                self.assertTrue(np.array_equal(mn,.5*(minus+np.roll(minus,1))))
                plus,minus=pn,mn
            pe=np.sin(x+T)+.2*np.cos(2*(x+T))
            me=.7*np.cos(x-T)-.1*np.sin(3*(x-T))
            err=np.sqrt(np.mean((plus-pe)**2+(minus-me)**2))
            balance=max(abs(np.mean(plus)-np.mean(p0)),abs(np.mean(minus)-np.mean(m0)))
            self.assertLess(balance,1e-14)
            if previous is not None:self.assertGreater(previous/err,1.7)
            print("interface",N,"rms",err,"mean_balance",balance,"refinement",None if previous is None else previous/err)
            previous=err

if __name__=="__main__":unittest.main()
