"""Generic regional quadrature, harmonic moment reconstruction and dynamics controls.
Synthetic data; no private project data. Units G=1.
"""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

def g(x,R,m):
    d=R-x
    return np.sum(m[:,None]*d/np.linalg.norm(d,axis=1)[:,None]**3,axis=0)
def tidal(x,R,m):
    d=R-x; s=np.linalg.norm(d,axis=1)
    return np.sum(m[:,None,None]*(3*d[:,:,None]*d[:,None,:]/s[:,None,None]**5-np.eye(3)/s[:,None,None]**3),axis=0)
def segment_dist(a,b,R):
    r=a-b
    t=np.clip((R-b)@r/(r@r),0,1)
    return np.linalg.norm(R-b-t[:,None]*r,axis=1)
def average(a,b,R,m,n,gauss=True):
    s=(np.arange(n)+.5)/n
    if gauss: s=(s[:,None]+np.array([-1,1])/(2*np.sqrt(3)*n)).ravel()
    return sum(tidal(b+t*(a-b),R,m) for t in s)/len(s)
def bound(a,b,R,m,n,gauss):
    d=segment_dist(a,b,R); l=np.linalg.norm(a-b)
    return np.sum(m/d**7)*l**4/(6*n**4) if gauss else np.sum(m/d**5)*l*l/n**2

def moments(R,V,m,axes):
    d=np.linalg.norm(R,axis=1); w=m/d; wd=-w*np.sum(R*V,axis=1)/d**2
    z=(R@axes[0]+1j*(R@axes[1]))/d**2
    zd=(V@axes[0]+1j*(V@axes[1]))/d**2-2*z*np.sum(R*V,axis=1)/d**2
    l=np.arange(2*len(m))[:,None]
    A=z[None,:]**l
    D=np.zeros_like(A); D[1:]=l[1:]*z[None,:]**(l[1:]-1)
    return A@w,A@wd+D@(w*zd)

def invert(s,sd,n):
    H=np.array([s[j:j+n] for j in range(n)])
    c=np.linalg.solve(H,-s[n:2*n]); z=np.roots(np.r_[1,c[::-1]])
    l=np.arange(2*n)[:,None]; A=z[None,:]**l
    D=np.zeros_like(A); D[1:]=l[1:]*z[None,:]**(l[1:]-1)
    w=np.linalg.solve(A[:n],s[:n])
    x=np.linalg.solve(np.c_[A,D],sd)
    return z,x[n:]/w,np.linalg.cond(H)

def recover(R,V,m,E):
    s,sd=moments(R,V,m,E[[0,1]])
    t,td=moments(R,V,m,E[[0,2]])
    z,zd,c1=invert(s,sd,len(m)); y,yd,c2=invert(t,td,len(m))
    iz=np.argsort(z.real); iy=np.argsort(y.real)
    z,zd,y,yd=z[iz],zd[iz],y[iy],yd[iy]
    assert np.max(abs(z.real-y.real))<1e-5
    X=np.c_[z.real,z.imag,y.imag]@E
    Xd=np.c_[zd.real,zd.imag,yd.imag]@E
    h=np.sum(X*X,axis=1)
    return X/h[:,None], Xd/h[:,None]-2*X*np.sum(X*Xd,axis=1)[:,None]/h[:,None]**2,max(c1,c2)

def exact_acc(q,m):
    return np.array([g(q[i],np.delete(q,i,0),np.delete(m,i)) for i in range(len(m))])

def project(q,a,m):
    # Orthogonal projection in mass metric onto zero net force and torque.
    x=q-np.average(q,axis=0,weights=m)
    a=a-np.average(a,axis=0,weights=m)
    I=sum(mi*((xi@xi)*np.eye(3)-np.outer(xi,xi)) for mi,xi in zip(m,x))
    tau=np.sum(m[:,None]*np.cross(x,a),axis=0)
    return a-np.cross(np.linalg.pinv(I,rcond=1e-13)@tau,x)

class RegionalSuite(unittest.TestCase):
    def test_1_regional(self):
        a=np.array([.6,.1,0]); b=np.array([-.6,-.1,0])
        m=np.array([.6,.9,1.1])
        for h in [.2,.5,1.,2.]:
            R=np.array([[.15,h,.13],[1.5,1.2,-.4],[-1.1,-1.,.8]])
            exact=g(a,R,m)-g(b,R,m)
            r=a-b; errors=[]
            for n in [1,2,4,8,16]:
                e=np.linalg.norm(average(a,b,R,m,n,False)@r-exact)
                f=np.linalg.norm(average(a,b,R,m,n,True)@r-exact)
                self.assertLessEqual(e,bound(a,b,R,m,n,False)*np.linalg.norm(r)+1e-12)
                self.assertLessEqual(f,bound(a,b,R,m,n,True)*np.linalg.norm(r)+1e-12)
                errors.append((n,e,f))
            tol=1e-6
            n=max(1,int(np.ceil((bound(a,b,R,m,1,True)*np.linalg.norm(r)/tol)**.25)))
            e=np.linalg.norm(average(a,b,R,m,n)@r-exact)
            print('REGIONAL',h,errors,'adaptive',n,e,flush=True)
            self.assertLessEqual(e,tol+1e-12)
    def test_2_collective(self):
        # Equal harmonic weights and a degenerate first coordinate chart.
        rng=np.random.default_rng(91)
        for n in [2,3,5]:
            R=rng.normal(size=(n,3)); R/=np.linalg.norm(R,axis=1)[:,None]
            R[0]=[0,0,1]; R[1]=[0,0,-1]
            V=rng.normal(size=(n,3))*.1
            m=np.ones(n)
            s,_=moments(R,V,m,np.eye(3)[[0,1]])
            H=np.array([s[j:j+n] for j in range(n)])
            bad=np.linalg.cond(H)
            self.assertGreater(bad,1e12)
            best=None
            for trial in range(32):
                E,_=np.linalg.qr(rng.normal(size=(3,3)))
                try:
                    rr,vv,c=recover(R,V,m,E)
                    if best is None or c<best[0]: best=(c,rr,vv)
                except (np.linalg.LinAlgError,AssertionError,FloatingPointError): pass
            self.assertIsNotNone(best)
            c,rr,vv=best
            ix=np.argmin(np.linalg.norm(rr[:,None,:]-R[None,:,:],axis=2),axis=1)
            self.assertEqual(len(set(ix)),n)
            er=np.max(np.linalg.norm(rr-R[ix],axis=1)); ev=np.max(np.linalg.norm(vv-V[ix],axis=1))
            # Compare identical even tide but opposite odd gradient under global reflection.
            T=tidal(np.zeros(3),R,m); Tm=tidal(np.zeros(3),-R,m)
            self.assertLess(np.linalg.norm(T-Tm),1e-12)
            self.assertLess(er,1e-7); self.assertLess(ev,1e-6)
            print('COLLECTIVE',n,'bad_cond',bad,'selected_cond',c,'position',er,'velocity',ev,flush=True)
    def test_3_evolution(self):
        rng=np.random.default_rng(181)
        for N in [3,5,8]:
            # Noncoplanar regular configurations, arbitrary positive masses.
            q=rng.normal(size=(N,3)); q/=np.linalg.norm(q,axis=1)[:,None]
            q*=np.linspace(1,2.5,N)[:,None]
            m=np.linspace(.5,1.3,N); v=.05*rng.normal(size=(N,3))
            q-=np.average(q,axis=0,weights=m); v-=np.average(v,axis=0,weights=m)
            sep=min(np.linalg.norm(q[i]-q[j]) for i in range(N) for j in range(i))
            # Bootstrap in max particle displacement: each <= h.
            h=sep*.08; d=sep-2*h
            F=np.sum(m)/d**2; L=4*np.sum(m)/d**3
            T=min(.15,np.sqrt(h/(F+1)))
            self.assertLess(np.max(np.linalg.norm(v,axis=1))*T+.5*(F+1)*T*T,h)
            t=np.linspace(0,T,51); z0=np.r_[q.ravel(),v.ravel()]
            def integrate(acc,rtol=2e-12):
                sol=solve_ivp(lambda t,z:np.r_[z[3*N:],acc(z[:3*N].reshape(N,3)).ravel()],(0,T),z0,t_eval=t,method='DOP853',rtol=rtol,atol=rtol*.01)
                self.assertTrue(sol.success)
                return sol.y.T.reshape(-1,2,N,3)
            ref=integrate(lambda x:exact_acc(x,m))
            fine=integrate(lambda x:exact_acc(x,m),2e-13)
            print('REF',N,'T',T,'refinement',np.max(abs(ref-fine)),flush=True)
            for tol in [1e-3,1e-5,1e-7]:
                # fixed rules from initial tube, never consult reference trajectory.
                rules=[]
                for i in range(N):
                    for j in range(i):
                        ix=np.array([k for k in range(N) if k not in (i,j)])
                        dl=segment_dist(q[i],q[j],q[ix])-2*h
                        ell=np.linalg.norm(q[i]-q[j])+2*h
                        n=int(np.ceil((np.sum(m[ix]/dl**7)*ell**5/(6*tol))**.25)) if np.min(dl)>0 else 10000
                        rules.append((i,j,ix,max(n,1)))
                def approx(x,correct=True):
                    a=np.zeros_like(x)
                    for i,j,ix,n in rules:
                        r=x[i]-x[j]
                        direct= - (m[i]+m[j])*r/np.linalg.norm(r)**3
                        if n>32 and correct:
                            diff=g(x[i],x[ix],m[ix])-g(x[j],x[ix],m[ix])
                        else:
                            diff=average(x[i],x[j],x[ix],m[ix],n if correct else 1,correct)@r
                        edge=direct+diff
                        a[i]+=m[j]*edge/np.sum(m); a[j]-=m[i]*edge/np.sum(m)
                    return project(x,a,m) if correct else a
                # Projection mass norm nonexpansive: per-particle max <= sqrt(M/mmin)*tol.
                eps=np.sqrt(np.sum(m)/np.min(m))*tol
                self.assertLess(eps,1)
                B=eps/L*(np.cosh(np.sqrt(L)*T)-1)
                sol=integrate(approx)
                err=np.max(np.linalg.norm(sol[:,0]-fine[:,0],axis=2))
                tau=max(np.linalg.norm(np.sum(m[:,None]*np.cross(z[0],approx(z[0])),axis=0)) for z in sol)
                lin=max(np.linalg.norm(np.sum(m[:,None]*approx(z[0]),axis=0)) for z in sol)
                print('EVOLUTION',N,tol,'error',err,'bound',B,'torque',tau,'force',lin,'gauss_edges',sum(n<=32 for i,j,ix,n in rules),'fallback',sum(n>32 for i,j,ix,n in rules),flush=True)
                self.assertLessEqual(err,B+1e-10)
                self.assertLess(tau,1e-10); self.assertLess(lin,1e-10)
                if tol==1e-3:
                    # Deliberately low-order comparison, not certified.
                    base=integrate(lambda x:approx(x,False))
                    base_err=np.max(np.linalg.norm(base[:,0]-fine[:,0],axis=2))
                    print('BASELINE',N,base_err,flush=True)
