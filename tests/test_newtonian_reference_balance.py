"""Generic Newtonian three-body integration and balance smoke tests.
No project-specific data or reduced-model claims."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp, simpson

def accel(q,m):
    d=q[None,:,:]-q[:,None,:]
    d2=np.sum(d*d,axis=2)
    np.fill_diagonal(d2,np.inf)
    return np.sum(d*d2[:,:,None]**(-1.5)*m[None,:,None],axis=1)

def rhs(t,y,m):
    q,v=y[:9].reshape(3,3),y[9:].reshape(3,3)
    return np.r_[v.ravel(),accel(q,m).ravel()]

def invariants(q,v,m):
    energy=.5*np.sum(m[:,None]*v*v)
    for i in range(3):
        for j in range(i+1,3):
            energy-=m[i]*m[j]/np.linalg.norm(q[i]-q[j])
    return energy,np.sum(m[:,None]*np.cross(q,v),axis=0),np.sum(m[:,None]*v,axis=0)

class NewtonianReference(unittest.TestCase):
    def test_lagrange_equilateral(self):
        m=np.ones(3)
        theta=np.arange(3)*2*np.pi/3
        q=np.c_[np.cos(theta),np.sin(theta),np.zeros(3)]/np.sqrt(3)
        omega=np.sqrt(3)
        v=omega*np.c_[-q[:,1],q[:,0],np.zeros(3)]
        period=2*np.pi/omega
        y=np.r_[q.ravel(),v.ravel()]
        s=solve_ivp(rhs,(0,period),y,args=(m,),method="DOP853",rtol=1e-12,atol=1e-14)
        err=np.max(np.abs(s.y[:,-1]-y))
        print("equilateral_period_max_error",err,flush=True)
        self.assertTrue(s.success)
        self.assertLess(err,1e-8)

    def test_generic_pair_balance(self):
        m=np.array([1.,.8,.6])
        q=np.array([[-1.,0.,.1],[.7,.1,0.],[.2,2.,-.2]])
        v=np.array([[.1,.3,0.],[-.2,-.1,.2],[.1,.0,-.1]])
        y=np.r_[q.ravel(),v.ravel()]
        s=solve_ivp(rhs,(0,.5),y,args=(m,),method="DOP853",rtol=1e-12,atol=1e-14,dense_output=True)
        self.assertTrue(s.success)
        e0,l0,p0=invariants(q,v,m)
        e1,l1,p1=invariants(s.y[:9,-1].reshape(3,3),s.y[9:,-1].reshape(3,3),m)
        drift=max(abs(e1-e0),np.linalg.norm(l1-l0),np.linalg.norm(p1-p0))
        errors=[]
        for n in [33,129,513]:
            t=np.linspace(0,.5,n)
            z=s.sol(t).T
            Q=z[:,:9].reshape(-1,3,3); V=z[:,9:].reshape(-1,3,3)
            r=Q[:,0]-Q[:,1]; w=V[:,0]-V[:,1]
            da=Q[:,2]-Q[:,0]; db=Q[:,2]-Q[:,1]
            f=m[2]*(da/np.linalg.norm(da,axis=1)[:,None]**3-db/np.linalg.norm(db,axis=1)[:,None]**3)
            e=.5*np.sum(w*w,axis=1)-(m[0]+m[1])/np.linalg.norm(r,axis=1)
            l=np.cross(r,w)
            de=simpson(np.sum(w*f,axis=1),x=t)
            dl=simpson(np.cross(r,f),x=t,axis=0)
            err=max(abs(e[-1]-e[0]-de),np.linalg.norm(l[-1]-l[0]-dl))
            errors.append(err)
            print("pair_balance",n,"error",err,flush=True)
        print("global_invariant_drift",drift,flush=True)
        self.assertLess(drift,1e-9)
        self.assertLess(errors[-1],1e-9)
        self.assertLess(errors[-1],errors[0])

if __name__=="__main__":
    unittest.main()
