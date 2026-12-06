"""Generic autonomous harmonic moment chart evolution, regular local class."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_regional_collective_adaptive_controls import moments,invert,exact_acc

def from_moments(Y,n,E):
    s,sd,t,td=Y.reshape(4,2*n)
    z,zd,_=invert(s,sd,n); y,yd,_=invert(t,td,n)
    iz=np.argsort(z.real); iy=np.argsort(y.real)
    z,zd,y,yd=z[iz],zd[iz],y[iy],yd[iy]
    X=np.c_[z.real,z.imag,y.imag]@E
    Xd=np.c_[zd.real,zd.imag,yd.imag]@E
    h=np.sum(X*X,axis=1)
    R=X/h[:,None]
    V=Xd/h[:,None]-2*X*np.sum(X*Xd,axis=1)[:,None]/h[:,None]**2
    return R,V

def second(R,V,A,m,E):
    d=np.linalg.norm(R,axis=1); w=m/d
    f=np.sum(R*V,axis=1)/d**2
    fd=(np.sum(V*V,axis=1)+np.sum(R*A,axis=1))/d**2-2*f*f
    wd=-w*f; wdd=w*(f*f-fd)
    e=E[0]+1j*E[1]
    z=R@e/d**2
    zd=V@e/d**2-2*f*z
    zdd=A@e/d**2-4*f*(V@e)/d**2+(4*f*f-2*fd)*z
    out=[]
    for l in range(2*len(m)):
        a=np.sum(wdd*z**l)
        if l>=1: a+=np.sum(l*z**(l-1)*(2*wd*zd+w*zdd))
        if l>=2: a+=np.sum(l*(l-1)*w*z**(l-2)*zd**2)
        out.append(a)
    return np.array(out)

class MomentEvolution(unittest.TestCase):
    def test_autonomous_chart(self):
        rng=np.random.default_rng(341)
        for n in [3,5]:
            R=rng.normal(size=(n,3)); R/=np.linalg.norm(R,axis=1)[:,None]
            R*=np.linspace(1,1.8,n)[:,None]
            V=.06*rng.normal(size=(n,3)); m=np.linalg.norm(R,axis=1)
            best=None
            for k in range(96):
                E,_=np.linalg.qr(rng.normal(size=(3,3)))
                x=R@E[0]/np.sum(R*R,axis=1); gap=np.min(np.diff(np.sort(x)))
                if gap<.04: continue
                s,sd=moments(R,V,m,E[[0,1]]); t,td=moments(R,V,m,E[[0,2]])
                cond=max(np.linalg.cond(np.array([a[j:j+n] for j in range(n)])) for a in [s,t])
                if best is None or cond<best[0]: best=(cond,E,np.argsort(x),np.r_[s,sd,t,td])
            self.assertIsNotNone(best)
            cond,E,ix,Y=best; R=R[ix]; V=V[ix]; m=m[ix]
            T=.08; times=np.linspace(0,T,41)
            def rhs(t,Y):
                r,v=from_moments(Y,n,E)
                a=exact_acc(r,m)
                s,sd,t,td=Y.reshape(4,2*n)
                return np.r_[sd,second(r,v,a,m,E[[0,1]]),td,second(r,v,a,m,E[[0,2]])]
            ref=solve_ivp(lambda t,z:np.r_[z[3*n:],exact_acc(z[:3*n].reshape(n,3),m).ravel()],(0,T),np.r_[R.ravel(),V.ravel()],t_eval=times,rtol=1e-12,atol=1e-14,method='DOP853')
            sol=solve_ivp(rhs,(0,T),Y,t_eval=times,rtol=1e-11,atol=1e-13,method='DOP853')
            self.assertTrue(sol.success and ref.success)
            pos=[]; vel=[]; compat=[]
            for y,z in zip(sol.y.T,ref.y.T):
                r,v=from_moments(y,n,E)
                pos.append(np.max(np.linalg.norm(r-z[:3*n].reshape(n,3),axis=1)))
                vel.append(np.max(np.linalg.norm(v-z[3*n:].reshape(n,3),axis=1)))
                s,sd=moments(r,v,m,E[[0,1]]); t,td=moments(r,v,m,E[[0,2]])
                compat.append(np.max(abs(np.r_[s,sd,t,td]-y)))
            print('MOMENT_EVOLUTION',n,'condition',cond,'position',max(pos),'velocity',max(vel),'compat',max(compat),flush=True)
            self.assertLess(max(pos),1e-7); self.assertLess(max(vel),1e-6); self.assertLess(max(compat),1e-7)
