"""Generic hierarchical triple benchmark (classical Hamiltonian expansions).
No private data or proposed novel dynamics. G=1, Jacobi coordinates.
"""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

m1,m2,m3=1.3,.7,.8
M=m1+m2
mu=m1*m2/M
nu=M*m3/(M+m3)
a=m1/M;b=m2/M
c3=mu*(b-a)

def potential(q,order):
    r,R=q[:3],q[3:]
    r2=r@r;R2=R@R;d=np.sqrt(R2)
    base=-m1*m2/np.sqrt(r2)
    if order=="exact":
        u=R-b*r;v=R+a*r
        return base-m3*(m1/np.sqrt(u@u)+m2/np.sqrt(v@v))
    p=r@R
    U=base-m3*M/d
    if order>=2:U-=m3*mu*(3*p*p-r2*R2)/(2*R2**2.5)
    if order>=3:U-=m3*c3*(5*p**3-3*r2*R2*p)/(2*R2**3.5)
    return U

def accel(q,order):
    r,R=q[:3],q[3:]
    if order=="exact":
        u=R-b*r;v=R+a*r
        gu=m1*u/np.linalg.norm(u)**3;gv=m2*v/np.linalg.norm(v)**3
        return np.r_[-M*r/np.linalg.norm(r)**3+m3*(b*gu-a*gv)/mu,
            -m3*(gu+gv)/nu]
    # complex-step gradient of analytic potential in regular domain
    z=q.astype(complex)
    grad=np.array([potential(z+1e-28j*e,order).imag/1e-28 for e in np.eye(6)])
    return -grad/np.repeat([mu,nu],3)

def run(D,order):
    th=.7;inc=.55
    R=D*np.array([np.cos(th),np.sin(th)*np.cos(inc),np.sin(th)*np.sin(inc)])
    V=np.sqrt((M+m3)/D)*np.array([-np.sin(th),np.cos(th)*np.cos(inc),np.cos(th)*np.sin(inc)])
    y0=np.r_[1.,0,0,R,0,np.sqrt(M),0,V]
    times=np.linspace(0,4*np.pi/np.sqrt(M),201)
    sol=solve_ivp(lambda t,y:np.r_[y[6:],accel(y[:6],order)],(0,times[-1]),y0,t_eval=times,method="DOP853",rtol=1e-11,atol=1e-13,max_step=.08)
    if not sol.success:raise RuntimeError(sol.message)
    y=sol.y.T
    E=np.array([.5*mu*(z[6:9]@z[6:9])+.5*nu*(z[9:]@z[9:])+potential(z[:6],order) for z in y])
    J=mu*np.cross(y[:,:3],y[:,6:9])+nu*np.cross(y[:,3:6],y[:,9:])
    e=np.max(abs(E-E[0]));j=np.max(np.linalg.norm(J-J[0],axis=1))
    ratio=np.max(np.linalg.norm(y[:,:3],axis=1)/np.linalg.norm(y[:,3:6],axis=1))
    return y,e,j,ratio

class HierarchicalReference(unittest.TestCase):
    def test_reciprocal_hamiltonian_truncation(self):
        for D in [4.,8.,16.]:
            ref,ee,jj,ratio=run(D,"exact")
            self.assertLess(ee,1e-9);self.assertLess(jj,1e-9)
            print("triple_exact",D,"energy",ee,"angular",jj,"ratio",ratio)
            for p in [0,2,3]:
                y,e,j,r=run(D,p)
                err=np.sqrt(np.mean(np.sum((y[:,:3]-ref[:,:3])**2,axis=1)))
                outer=np.sqrt(np.mean(np.sum((y[:,3:6]-ref[:,3:6])**2,axis=1)))
                self.assertLess(e,1e-9);self.assertLess(j,1e-9)
                print("triple_model",D,p,"inner_rms",err,"outer_rms",outer,"energy",e,"angular",j,"ratio",r)

if __name__=="__main__":unittest.main()
