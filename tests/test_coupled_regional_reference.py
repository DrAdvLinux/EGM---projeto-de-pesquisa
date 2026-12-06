"""Generic Laplace/Hamiltonian reference controls, no private data.
Short-horizon bounds for continuous ODEs; floating point checks not interval verification.
"""
import unittest, json
import numpy as np
from numpy.linalg import norm, eigh
from scipy.integrate import solve_ivp
from test_harmonic_interface_reference import expansion,direct,errors,bounds

def tails(q,p):
    # derivatives of q^(p+1)/(1-q), p>=2
    n=p+1; z=1-q
    return np.array([q**n/z,n*q**(n-1)/z+q**n/z**2,
        n*(n-1)*q**(n-2)/z+2*n*q**(n-1)/z**2+2*q**n/z**3])

def jet(R,V,m):
    d=norm(R);s=R@V;I=np.eye(3)
    C=np.r_[m/d,m*R/d**3,(m*(3*np.outer(R,R)/d**5-I/d**3)).ravel()]
    Cd=np.r_[-m*s/d**3,m*(V/d**3-3*R*s/d**5),
        (m*(3*(np.outer(V,R)+np.outer(R,V))/d**5-15*np.outer(R,R)*s/d**7+3*I*s/d**5)).ravel()]
    return C,Cd

def potential(q,p,m):
    a,b,c=m;M=a+b;r,R=q[:3],q[3:];D=np.sqrt(R@R)
    U=-a*b/np.sqrt(r@r)
    for w,k in [(a,b/M),(b,-a/M)]:
        z=k*r/D; n=R/D
        if p is None: U-=c*w/np.sqrt((R-k*r)@(R-k*r));continue
        x=z@n;y=z@z; h0=1.;h1=x;s=h0+h1
        for l in range(2,p+1):
            h2=((2*l-1)*x*h1-(l-1)*y*h0)/l
            s+=h2;h0,h1=h1,h2
        U-=c*w*s/D
    return U

def force(q,p,m):
    a,b,c=m;M=a+b;mu=a*b/M;nu=M*c/(M+c)
    if p is None:
        r,R=q[:3],q[3:];u=R-b/M*r;v=R+a/M*r
        gu=a*u/norm(u)**3;gv=b*v/norm(v)**3
        return np.r_[-M*r/norm(r)**3+c*(b/M*gu-a/M*gv)/mu,-c*(gu+gv)/nu]
    return -np.array([potential(q.astype(complex)+1e-28j*e,p,m).imag/1e-28 for e in np.eye(6)])/np.repeat([mu,nu],3)

def certificate(q0,v0,p,m,t,h=.3):
    a,b,c=m;M=a+b;mu=a*b/M;nu=M*c/(M+c);im=1/min(mu,nu)
    rmin=norm(q0[:3])-h;rmax=norm(q0[:3])+h;Dmin=norm(q0[3:])-h
    L=2*a*b/rmin**3;F=a*b/rmin**2;er=0.;eR=0.
    for w,k in [(a,b/M),(b,a/M)]:
        d=Dmin-k*rmax;z=k*rmax/Dmin
        assert d>0
        F+=c*w*np.sqrt(1+k*k)/d**2
        L+=2*c*w*(1+k*k)/d**3
        S=tails(z,p);er+=c*w*k*S[1]/Dmin**2
        eR+=c*w*(S[0]+z*S[1])/Dmin**2
    eps=norm([er/mu,eR/nu]);L*=im;F*=im
    boot=norm(v0)*t+.5*(F+eps)*t*t
    assert boot<h
    return eps,L,boot,eps/L*(np.cosh(np.sqrt(L)*t)-1),eps/np.sqrt(L)*np.sinh(np.sqrt(L)*t)

class CoupledRegionalReference(unittest.TestCase):
    def test_derivative_tail_and_directional_gap(self):
        src=np.array([[1.,0,0],[0,1.3,0],[0,0,-1.7]]);w=np.array([.2,.3,.5])
        rng=np.random.default_rng(314159);dirs=rng.normal(size=(32,3));dirs/=norm(dirs,axis=1)[:,None]
        for a in [.2,.5,.8]:
            p=next(p for p in range(2,300) if max(tails(a,p))<=1e-4)
            old=next(p for p in range(2,300) if max(bounds(a,p))<=1e-4)
            mx=np.zeros(3);angle=0.;ratio=0.;eligible=0
            for x in a*dirs:
                v=direct(x,src,w);z=expansion(x,src,w,p);err=errors(z,v);mx=np.maximum(mx,err)
                self.assertTrue(np.all(err<=tails(a,p)+1e-12))
                l,Q=eigh(v[2]);k,P=eigh(z[2]);gap=k[-1]-k[-2];e=tails(a,p)[2]
                if gap>2*e:
                    # residual in exact complementary eigenspace; Weyl shifts by e
                    sine=norm(Q[:,:-1].T@P[:,-1]);bd=e/(gap-e)
                    self.assertLessEqual(sine,bd+1e-12);angle=max(angle,sine);ratio=max(ratio,sine/bd);eligible+=1
            print("TAIL",json.dumps(dict(a=a,p=p,old=old,bound=tails(a,p).tolist(),max=mx.tolist(),eligible=eligible,max_sin=angle,max_bound_ratio=ratio)))
        # a scalar intensity or tensor norm alone cannot certify a degenerate eigendirection
        e=1e-6;A=np.diag([-2.,1.+e,1.-e]);B=np.diag([-2.,1.-e,1.+e])
        self.assertAlmostEqual(norm(A-B,2),2*e,places=12)
        self.assertAlmostEqual(abs(eigh(A)[1][:,-1]@eigh(B)[1][:,-1]),0.)

    def test_coupled_coefficients_and_orbit_bounds(self):
        m=np.array([1.1,.9,.7]);M=sum(m[:2]);mu=m[0]*m[1]/M;nu=M*m[2]/sum(m)
        t=np.linspace(0,.1,41)
        for D in [3.,5.,9.]:
            q0=np.r_[1.,0,0,D*np.array([.8,.36,.48])]
            v0=np.r_[0,np.sqrt(M),0,np.sqrt(sum(m)/D)*np.array([-.6,.48,.64])]
            C0=jet(q0[3:],v0[3:],m[2])[0];y0=np.r_[q0,v0,C0,np.zeros(4)]
            def run(p,tol):
                def rhs(t,y):
                    q=y[:6];v=y[6:12];a=force(q,p,m);r=q[:3];u=v[:3]
                    cd=jet(q[3:],v[3:],m[2])[1]
                    f=a[:3]+M*r/norm(r)**3
                    return np.r_[v,a,cd,u@f,np.cross(r,f)]
                sol=solve_ivp(rhs,(0,t[-1]),y0,t_eval=t,method="DOP853",rtol=tol,atol=tol*.01,max_step=.01)
                self.assertTrue(sol.success)
                return sol.y.T
            ref=run(None,2e-13);ref2=run(None,1e-11)
            referr=np.max(norm(ref[:,:12]-ref2[:,:12],axis=1))
            for p in [2,4,8]:
                eps,L,boot,Bq,Bv=certificate(q0,v0,p,m,t[-1])
                y=run(p,2e-13);xerr=np.max(norm(y[:,:6]-ref[:,:6],axis=1));verr=np.max(norm(y[:,6:12]-ref[:,6:12],axis=1))
                self.assertLessEqual(xerr,Bq+1e-11);self.assertLessEqual(verr,Bv+1e-11)
                self.assertLess(np.max(norm(y[:,:6]-q0,axis=1)),.3)
                ce=max(norm(z[12:25]-jet(z[3:6],z[9:12],m[2])[0]) for z in y)
                en=np.array([.5*mu*(z[6:9]@z[6:9])+.5*nu*(z[9:12]@z[9:12])+potential(z[:6],p,m) for z in y])
                J=mu*np.cross(y[:,:3],y[:,6:9])+nu*np.cross(y[:,3:6],y[:,9:12])
                E=.5*np.sum(y[:,6:9]**2,axis=1)-M/norm(y[:,:3],axis=1);ell=np.cross(y[:,:3],y[:,6:9])
                work=np.max(abs(E-E[0]-y[:,25]));torque=np.max(norm(ell-ell[0]-y[:,26:29],axis=1))
                self.assertLess(max(ce,np.max(abs(en-en[0])),np.max(norm(J-J[0],axis=1)),work,torque),1e-9)
                actual=0.;te=0.;ang=0.;eligible=0
                for z in y:
                    q=z[:6];r,R=q[:3],q[3:];actual=max(actual,norm(force(q,p,m)-force(q,None,m)))
                    # field at inner bodies, computed on common approximate trajectory
                    for x in [m[1]/M*r,-m[0]/M*r]:
                        u=direct(x,R[None,:],np.array([m[2]]));w=expansion(x,R[None,:],np.array([m[2]]),p)
                        bound=m[2]/norm(R)**3*tails(norm(x)/norm(R),p)[2]
                        er=errors(u,w)[2];self.assertLessEqual(er,bound+1e-12);te=max(te,er)
                        l,Q=eigh(u[2]);k,P=eigh(w[2]);gap=k[-1]-k[-2]
                        if gap>2*bound:
                            si=norm(Q[:,:-1].T@P[:,-1]);self.assertLessEqual(si,bound/(gap-bound)+1e-12);ang=max(ang,si);eligible+=1
                self.assertLessEqual(actual,eps+1e-12)
                print("ORBIT",json.dumps(dict(D=D,p=p,eps=eps,L=L,boot=boot,Bq=Bq,Bv=Bv,xerr=xerr,verr=verr,force_error=actual,coefficient_residual=ce,energy_drift=float(np.max(abs(en-en[0]))),angular_drift=float(np.max(norm(J-J[0],axis=1))),work_residual=work,torque_residual=torque,tidal_error=te,max_sin=ang,eligible=eligible,ref_refinement=referr)))

if __name__=="__main__":unittest.main()
