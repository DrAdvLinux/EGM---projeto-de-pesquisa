"""Generic quadrupolar Hamiltonian expressed in exterior field coefficients.
Equivalent coordinates for a single exterior point source; no reduction claim.
"""
import unittest,json
import numpy as np
from numpy.linalg import norm
from scipy.integrate import solve_ivp
from test_coupled_regional_reference import jet,force,potential

class CoefficientFeedback(unittest.TestCase):
    def test_field_coordinates_feed_back(self):
        m=np.array([1.1,.9,.7]);a,b,c=m;M=a+b;mu=a*b/M;nu=M*c/(M+c)
        t=np.linspace(0,.5,101)
        for D in [3.,5.,9.]:
            r0=np.array([1.,0,0]);R0=D*np.array([.8,.36,.48])
            v0=np.array([0,np.sqrt(M),0]);V0=np.sqrt(sum(m)/D)*np.array([-.6,.48,.64])
            C0=jet(R0,V0,c)[0]
            def recover(C):
                return c/C[0]*C[1:4]/norm(C[1:4])
            def rhs(t,y):
                r,v,V=y[:3],y[3:6],y[6:9];C=y[9:];R=recover(C);d=norm(R);I=np.eye(3)
                H=C[4:].reshape(3,3);s=R@r;z=R@V
                Krr=c*(15*R*s*s/d**7-3*(2*r*s+R*(r@r))/d**5)
                KV=c*(15*np.outer(R,R)*z/d**7-3*(np.outer(V,R)+np.outer(R,V)+I*z)/d**5)
                return np.r_[v,-M*r/norm(r)**3+H@r,-(M*C[1:4]+.5*mu*Krr)/nu,
                              -C[1:4]@V,-H@V,(-KV).ravel()]
            y=solve_ivp(rhs,(0,t[-1]),np.r_[r0,v0,V0,C0],t_eval=t,method="DOP853",rtol=2e-12,atol=2e-14,max_step=.01)
            ref=solve_ivp(lambda t,z:np.r_[z[6:],force(z[:6],2,m)],(0,t[-1]),np.r_[r0,R0,v0,V0],t_eval=t,method="DOP853",rtol=2e-12,atol=2e-14,max_step=.01)
            self.assertTrue(y.success and ref.success)
            Y=y.y.T; Z=np.array([np.r_[z[:3],recover(z[9:]),z[3:9]] for z in Y])
            err=np.max(norm(Z-ref.y.T,axis=1))
            cons=max(norm(z[9:]-jet(recover(z[9:]),z[6:9],c)[0]) for z in Y)
            H=np.array([.5*mu*(z[3:6]@z[3:6])+.5*nu*(z[6:9]@z[6:9])-a*b/norm(z[:3])-M*z[9]-.5*mu*z[:3]@z[13:].reshape(3,3)@z[:3] for z in Y])
            J=mu*np.cross(Z[:,:3],Z[:,6:9])+nu*np.cross(Z[:,3:6],Z[:,9:])
            en=np.max(abs(H-H[0]));ang=np.max(norm(J-J[0],axis=1))
            self.assertLess(max(err,cons,en,ang),1e-9)
            print("FEEDBACK",json.dumps(dict(D=D,state_error=err,constraint_error=cons,energy_drift=en,angular_drift=ang,stored_components=22,independent_components=12)))
if __name__=="__main__":unittest.main()
