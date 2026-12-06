"""Public reference controls: synthetic Newtonian point masses only.
No unpublished inputs or project-specific data."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

def field(x,r,m):
    d=r-x[...,None,:]
    s=np.linalg.norm(d,axis=-1)
    g=np.sum(m[...,None]*d/s[...,None]**3,axis=-2)
    T=np.sum((m/s**3)[...,None,None]*(3*d[..., :,None]*d[...,None,:]/s[...,None,None]**2-np.eye(3)),axis=-3)
    return g,T

def evolution(z,m,t,rtol=1e-10):
    n=len(m)
    def rhs(t,y):
        r,v=y.reshape(2,n,3)
        d=r[None,:,:]-r[:,None,:]
        s=np.linalg.norm(d,axis=-1);np.fill_diagonal(s,np.inf)
        a=np.sum(m[None,:,None]*d/s[:,:,None]**3,axis=1)
        return np.stack([v,a]).ravel()
    sol=solve_ivp(rhs,(0,t[-1]),z,t_eval=t,method="DOP853",rtol=rtol,atol=rtol*.01,max_step=.025)
    assert sol.success
    return sol.y.T.reshape(-1,2,n,3)

class ReferenceControls(unittest.TestCase):
    def test_spatial_and_far_field(self):
        r=np.array([[-1.,0,0],[.8,.2,0],[.1,1.1,.4]])
        m=np.array([1.,.7,.3]); r-=np.average(r,axis=0,weights=m)
        x=np.array([[.3,-.4,.7],[10.,0,0],[100.,0,0],[1000.,0,0]])
        g,T=field(x,r,m)
        self.assertLess(np.max(abs(np.trace(T,axis1=-2,axis2=-1))),1e-12)
        slope=np.log(np.linalg.norm(T[-1])/np.linalg.norm(T[-2]))/np.log(10)
        self.assertLess(abs(slope+3),.001)
        h=1e-5
        fd=np.stack([(field(x+np.eye(3)[i]*h,r,m)[0]-field(x-np.eye(3)[i]*h,r,m)[0])/(2*h) for i in range(3)],axis=-1)
        self.assertLess(np.max(abs(fd-T)),1e-7)
        print("Spatial tidal far-field slope:",slope,"gradient discrepancy:",np.max(abs(fd-T)))
    def test_competition(self):
        r=np.array([[-.5,0,0],[.5,0,0],[0,.5,0]])
        m=np.array([1.,1.,1.])
        _,A=field(np.zeros(3),r[:2],m[:2]);_,B=field(np.zeros(3),r,m)
        self.assertLess(np.linalg.norm(B),np.linalg.norm(A))
        print("Tidal intensity before/after:",np.sum(A*A),np.sum(B*B))
    def test_temporal_reciprocity(self):
        r=np.array([[-1.,0,0],[.8,.2,0],[.1,1.1,.4]])
        m=np.array([1.,.7,.3]);v=np.array([[0,.2,0],[0,-.2,.1],[-.1,.03,-.1]])
        z=np.stack([r,v]).ravel();t=np.linspace(0,.5,51)
        y=evolution(z,m,t); yy=evolution(z,m,t,1e-12)
        self.assertLess(np.max(abs(y-yy)),1e-7)
        x=np.array([.3,-.4,.7]);Ts=np.array([field(x,a[0],m)[1] for a in y])
        self.assertGreater(np.linalg.norm(Ts[-1]-Ts[0]),1e-3)
        p=np.sum(y[:,1]*m[None,:,None],axis=1)
        self.assertLess(np.max(abs(p-p[0])),1e-9)
        z[0]+=1e-4;yp=evolution(z,m,t)
        response=np.linalg.norm(yp[-1,0,1:]-y[-1,0,1:])
        self.assertGreater(response,1e-8)
        print("Temporal tidal change:",np.linalg.norm(Ts[-1]-Ts[0]),"other-source response:",response)
