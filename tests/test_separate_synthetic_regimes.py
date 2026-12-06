"""Generic synthetic numerical controls, separated by model; no private data.
All lengths, masses and times normalized. Not an astrophysical validation.
"""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_regional_collective_adaptive_controls import g, tidal, segment_dist, bound, exact_acc, average

def integrate(rhs,y,T,tol=2e-12, samples=81):
    s=solve_ivp(rhs,(0,T),y,t_eval=np.linspace(0,T,samples),method='DOP853',rtol=tol,atol=tol*.01)
    assert s.success
    return s.y.T

def run_orbit(acc,q,v,T=.18,tol=2e-12):
    n=q.size
    return integrate(lambda t,z:np.r_[z[n:],acc(t,z[:n].reshape(q.shape),z[n:].reshape(q.shape)).ravel()],np.r_[q.ravel(),v.ravel()],T,tol)

def poserr(a,b,n):
    return np.max(np.linalg.norm((a[:,:3*n]-b[:,:3*n]).reshape(-1,n,3),axis=2))

def config(n,rng):
    q=rng.normal(size=(n,3)); q/=np.linalg.norm(q,axis=1)[:,None]
    q*=np.linspace(.9,2.1,n)[:,None]; m=np.linspace(.6,1.2,n)
    q-=np.average(q,axis=0,weights=m); v=.08*rng.normal(size=q.shape)
    v-=np.average(v,axis=0,weights=m)
    return q,v,m

def adaptive(a,b,R,m,tol):
    r=a-b; ell=np.linalg.norm(r)
    stack=[(0.,1.)]; res=np.zeros((3,3)); n=0; certificate=0.
    while stack:
        lo,hi=stack.pop(); h=hi-lo
        d=segment_dist(b+hi*r,b+lo*r,R)
        B=h**5*ell**5*np.sum(m/d**7)/6
        if B>tol*h:
            mid=(lo+hi)/2; stack.extend([(lo,mid),(mid,hi)])
        else:
            mid=(lo+hi)/2; delta=h/(2*np.sqrt(3))
            res+=h/2*(tidal(b+(mid-delta)*r,R,m)+tidal(b+(mid+delta)*r,R,m))
            n+=1; certificate+=B
    return res@r,n,certificate

def hidden_basis(q,m):
    x=q-np.average(q,axis=0,weights=m)
    s=np.average(np.sum(x*x,axis=1),weights=m)
    y=np.zeros_like(q)
    for i in range(len(m)):
        for j in range(len(m)):
            if i==j: continue
            d=q[j]-q[i]; r=np.linalg.norm(d)
            y[i]+=m[j]*d/r**3*(1+r/.8)*np.exp(-r/.8)
    return np.stack([y,-s*x],axis=-1)

def alternate(q,m,aggregate):
    # Arbitrary translation/rotation-invariant polynomial Hamiltonian, not Newton.
    x=q-np.average(q,axis=0,weights=m); M=sum(m)
    s2=np.sum(m*np.sum(x*x,axis=1))
    s=s2/M
    if aggregate:
        C=x.T@(m[:,None]*x); S3=np.sum(m[:,None]*np.sum(x*x,axis=1)[:,None]*x,axis=0)
        a=-.13*M*x-.07*((M*np.sum(x*x,axis=1)+s2)[:,None]*x+2*x@C-S3)
    else:
        a=np.zeros_like(q)
        for i in range(len(m)):
            for j in range(len(m)):
                d=x[i]-x[j]
                a[i]-=m[j]*(.13+.07*(d@d))*d
    return a-.02*s*s*x

def energy_alt(q,v,m):
    x=q-np.average(q,axis=0,weights=m); M=sum(m)
    s=np.sum(m*np.sum(x*x,axis=1))/M
    return .5*np.sum(m*np.sum(v*v,axis=1)) + sum(m[i]*m[j]*(.13/2*np.sum((q[i]-q[j])**2)+.07/4*np.sum((q[i]-q[j])**2)**2) for i in range(len(m)) for j in range(i))+.02*M*s**3/6

# EIH Lagrangian at 1PN: analytic continuation uses bilinear products.
def L1(q,v,m,part):
    n=len(m); val=0j
    if part in ('all','kin'):
        val+=np.sum(m*np.sum(v*v,axis=1)**2)/8
        for i in range(n):
            for j in range(i):
                d=q[i]-q[j]; r=np.sqrt(d@d); u=d/r
                val+=m[i]*m[j]/r*(1.5*(v[i]@v[i]+v[j]@v[j])-3.5*(v[i]@v[j])-.5*(u@v[i])*(u@v[j]))
    if part in ('all','pot','pairpot'):
        for i in range(n):
            terms=np.array([m[j]/np.sqrt((q[i]-q[j])@(q[i]-q[j])) for j in range(n) if j!=i])
            val-=.5*m[i]*(np.sum(terms)**2 if part!='pairpot' else np.sum(terms**2))
    return val

def p1(q,v,m):
    p=.5*m[:,None]*np.sum(v*v,axis=1)[:,None]*v
    p=p.astype(np.result_type(q,v,complex))
    for i in range(len(m)):
        for j in range(len(m)):
            if i==j: continue
            d=q[i]-q[j]; r=np.sqrt(d@d); u=d/r
            p[i]+=m[i]*m[j]/r*(3*v[i]-3.5*v[j]-.5*u*(u@v[j]))
    return p

def pn(q,v,m,part='all'):
    h=1e-28; a=exact_acc(q,m); grad=np.zeros_like(q)
    for i in range(len(m)):
        for j in range(3):
            qc=q.astype(complex); qc[i,j]+=1j*h
            grad[i,j]=L1(qc,v,m,part).imag/h
    if part in ('all','kin'):
        grad-=p1(q+1j*h*v,v,m).imag/h+p1(q,v+1j*h*a,m).imag/h
    return grad/m[:,None]

def rk4(f,z,T,n):
    z=z.copy(); h=T/n
    for j in range(n):
        t=j*h; a=f(t,z); b=f(t+h/2,z+h*a/2); c=f(t+h/2,z+h*b/2); d=f(t+h,z+h*c)
        z+=h/6*(a+2*b+2*c+d)
    return z

class SeparateModels(unittest.TestCase):
    def test_01_adaptive_region(self):
        a=np.array([.6,.1,0]); b=np.array([-.6,-.1,0]); m=np.array([.6,.9,1.1])
        for h in [.05,.1,.2,.5,1.,2.]:
            R=np.array([[.15,h,.13],[1.5,1.2,-.4],[-1.1,-1.,.8]])
            truth=g(a,R,m)-g(b,R,m); tol=1e-6
            nu=int(np.ceil((bound(a,b,R,m,1,True)*np.linalg.norm(a-b)/tol)**.25))
            out,n,c=adaptive(a,b,R,m,tol); err=np.linalg.norm(out-truth)
            ue=np.linalg.norm(average(a,b,R,m,nu)@(a-b)-truth)
            print('ADAPT',h,nu,n,ue,err,c,flush=True)
            self.assertLessEqual(c,tol); self.assertLessEqual(err,c+1e-12)
            self.assertLessEqual(ue,tol+1e-12)
            if h<=.2: self.assertLess(n,nu)
    def test_02_hidden_synthetic(self):
        rng=np.random.default_rng(814); coeff=np.array([.16,.035]); A=[]; y=[]
        for j in range(12):
            q,v,m=config(3+j%4,rng); B=hidden_basis(q,m).reshape(-1,2)
            A.append(B); y.append(B@coeff)
        A=np.vstack(A); y=np.concatenate(y)
        for noise in [0.,1e-5,.001]:
            obs=y+rng.normal(size=len(y))*noise
            fit=np.linalg.lstsq(A,obs,rcond=None)[0]
            errs=[]; base=[]; accel=[]
            for n in [3,5,8]:
                q,v,m=config(n,np.random.default_rng(123+n))
                full=lambda t,x,w:exact_acc(x,m)+hidden_basis(x,m)@coeff
                corrected=lambda t,x,w:exact_acc(x,m)+hidden_basis(x,m)@fit
                ref=run_orbit(full,q,v); no=run_orbit(lambda t,x,w:exact_acc(x,m),q,v); yes=run_orbit(corrected,q,v)
                errs.append(poserr(yes,ref,n)); base.append(poserr(no,ref,n))
                accel.append(np.max(abs(hidden_basis(q,m)@(fit-coeff))))
            print('HIDDEN',noise,'rank',np.linalg.matrix_rank(A),'condition',np.linalg.cond(A),'fit',fit.tolist(),'base',base,'corrected',errs,'accel',accel,flush=True)
            if noise==0: self.assertLess(max(errs),1e-10)
            self.assertLess(max(errs),max(base))
    def test_03_new_law(self):
        rng=np.random.default_rng(315)
        for n in [3,8,20]:
            q,v,m=config(n,rng)
            ea=np.max(abs(alternate(q,m,True)-alternate(q,m,False)))
            ref=run_orbit(lambda t,x,w:alternate(x,m,False),q,v,.3)
            sol=run_orbit(lambda t,x,w:alternate(x,m,True),q,v,.3)
            E=[energy_alt(z[:3*n].reshape(n,3),z[3*n:].reshape(n,3),m) for z in sol]
            er=poserr(sol,ref,n)
            print('NEWLAW',n,'accel',ea,'position',er,'energy_drift',max(abs(np.array(E)-E[0])),flush=True)
            self.assertLess(ea,1e-11); self.assertLess(er,1e-10); self.assertLess(max(abs(np.array(E)-E[0])),1e-8)
    def test_04_pn_series(self):
        # Independently check harmonic relative two-body 1PN formula.
        m=np.array([1.1,.7]); q=np.array([[.7,.2,.1],[-.4,-.3,.2]])
        v=np.array([[.03,.2,-.1],[-.03,-.2,.1]])
        v-=np.average(v,axis=0,weights=m)
        r=q[0]-q[1]; R=np.linalg.norm(r); n=r/R; w=v[0]-v[1]; M=sum(m); eta=np.prod(m)/M**2; dr=n@w
        expected=M/R**2*(n*((4+2*eta)*M/R-(1+3*eta)*(w@w)+1.5*eta*dr**2)+(4-2*eta)*dr*w)
        P=pn(q,v,m)
        err=np.linalg.norm(P[0]-P[1]-expected)
        print('PN_CHECK',err,flush=True); self.assertLess(err,1e-10)
        for n in [3,5]:
            q,v,m=config(n,np.random.default_rng(54+n))
            c=12.; T=.12
            base=lambda t,x,w:exact_acc(x,m)
            full=lambda t,x,w:base(t,x,w)+pn(x,w,m)/c**2
            kin=lambda t,x,w:base(t,x,w)+pn(x,w,m,'kin')/c**2
            partial=lambda t,x,w:base(t,x,w)+(pn(x,w,m,'kin')+pn(x,w,m,'pairpot'))/c**2
            ref=run_orbit(full,q,v,T)
            fine=run_orbit(full,q,v,T,2e-13)
            results=[poserr(run_orbit(f,q,v,T),fine,n) for f in [base,kin,partial]]
            z0=np.r_[q.ravel(),v.ravel()]
            f=lambda t,z:np.r_[z[3*n:],full(t,z[:3*n].reshape(n,3),z[3*n:].reshape(n,3)).ravel()]
            errors=[]
            for steps in [4,8,16]:
                a=rk4(f,z0,T,steps); b=rk4(f,z0,T,steps*2); cor=b+(b-a)/15
                errors.append([float(np.max(abs(a-fine[-1]))),float(np.max(abs(cor-fine[-1])))])
            print('PN',n,'c',c,'omissions',results,'refinement',poserr(ref,fine,n),'richardson',errors,flush=True)
            self.assertLess(poserr(ref,fine,n),1e-9); self.assertLess(errors[0][1],errors[0][0])
            # No monotonic claim for partial terms, cancellations are possible.
    def test_05_schwarzschild(self):
        # Exact timelike Schwarzschild Binet equation; phi, not coordinate time.
        M=1.; T=2.
        for r0 in [8.,15.,40.]:
            u0=1/r0; L2=M*r0*r0/(r0-3*M)*.94
            ref=integrate(lambda t,z:[z[1],M/L2-z[0]+3*M*z[0]**2],[u0,0.],T,2e-13)
            # Picard via integral Green function of d^2/dphi^2+1.
            phi=np.linspace(0,T,4001); u=M/L2+(u0-M/L2)*np.cos(phi)
            indices=np.arange(0,4001,50); errs=[float(np.max(abs(1/u[indices]-1/ref[:,0])))]
            from scipy.signal import fftconvolve
            from scipy.integrate import cumulative_trapezoid
            # sin(phi-s) convolution, cumulative trapezoidal implementation.
            for k in range(12):
                f=3*M*u*u
                u=M/L2+(u0-M/L2)*np.cos(phi)+np.sin(phi)*cumulative_trapezoid(np.cos(phi)*f,phi,initial=0)-np.cos(phi)*cumulative_trapezoid(np.sin(phi)*f,phi,initial=0)
                if k in [0,2,5,11]: errs.append(float(np.max(abs(1/u[indices]-1/ref[:,0]))))
            z0=np.array([u0,0.]); f=lambda t,z:np.array([z[1],M/L2-z[0]+3*M*z[0]**2])
            e=[]
            for n in [8,16,32]:
                a=rk4(f,z0,T,n); b=rk4(f,z0,T,n*2); e.append([float(np.max(abs(a-ref[-1]))),float(np.max(abs(b+(b-a)/15-ref[-1])))])
            print('SCHWARZ',r0,'picard_radius',errs,'richardson',e,flush=True)
            self.assertLess(errs[-1],errs[0]/1000); self.assertLess(e[0][1],e[0][0])
    def test_06_ltb_matter(self):
        q=np.array([.32,.59,.83]); F=.08*(1+.08*np.exp(-((q*q-.36)/.04)**2)); M=q**3*F; T=.6
        truth=q*(1-1.5*T*np.sqrt(2*F))**(2/3)
        z0=np.r_[q,-np.sqrt(2*M/q)]
        f=lambda t,z:np.r_[z[3:],-M/z[:3]**2]
        for n in [4,8,16,32]:
            out=rk4(f,z0,T,n); half=rk4(f,z0,T,2*n)
            cor=half+(half-out)/15
            # Exact change of variable S=R^(3/2), first integral preserved on collapsing branch.
            R=(q**1.5-1.5*T*np.sqrt(2*M))**(2/3)
            vel=-np.sqrt(2*M/R)
            print('LTB',n,'raw',np.max(abs(out[:3]-truth)),'richardson',np.max(abs(cor[:3]-truth)),'constraint_coordinate',np.max(abs(R-truth)),'constraint',np.max(abs(vel**2-2*M/R)),flush=True)
            self.assertLess(np.max(abs(R-truth)),1e-13)
    def test_07_cosmology_uncorrected(self):
        # Separate synthetic weak-field contributions: no fit or correction.
        for n in [3,5,8]:
            q,v,m=config(n,np.random.default_rng(220+n))
            ref=run_orbit(lambda t,x,w:exact_acc(x,m),q,v,.3)
            for strength in [.001,.03]:
                terms=[('dust_expansion',lambda t,x:-2*strength/(9*(1+t)**2)*x),
                       ('lambda',lambda t,x:strength*x),
                       ('halo',lambda t,x:-strength*x/(1+np.sum(x*x,axis=1))[:,None]**1.5)]
                for name,term in terms:
                    out=run_orbit(lambda t,x,w:exact_acc(x,m)+term(t,x),q,v,.3)
                    print('COSMO',n,strength,name,poserr(out,ref,n),flush=True)
            # Homogeneous isotropic term has exact quadrature, independent of Newtonian field.
            a,b=q[:2]; C=.03
            r=a-b; quad=np.mean([C*np.eye(3) for _ in range(4)],axis=0)@r
            self.assertLess(np.linalg.norm(quad-C*r),1e-15)
        # Exact Kottler: static Lambda, test-particle proper time, no halo.
        r=12.; M=1.; L2=M*r*r/(r-3*M); T=4.
        for lam in [0.,1e-5,1e-4]:
            f=lambda t,z:[z[1],-M/z[0]**2+L2/z[0]**3-3*M*L2/z[0]**4+lam*z[0]/3,L2**.5/z[0]**2]
            s=integrate(f,[r,0.,0.],T)
            E=s[:,1]**2+(1-2*M/s[:,0]-lam*s[:,0]**2/3)*(1+L2/s[:,0]**2)
            print('KOTTLER',lam,'radial_shift',s[-1,0]-r,'energy',np.max(abs(E-E[0])),flush=True)
            self.assertLess(np.max(abs(E-E[0])),1e-10)
