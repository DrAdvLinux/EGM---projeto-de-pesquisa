"""Generic controls: geometry-dependent time, noncommuting flows, dynamic inverse charts.
Synthetic data only. No private hypothesis or physical validation."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from test_regional_collective_adaptive_controls import exact_acc, moments
from test_harmonic_moment_evolution_controls import from_moments, second

def rk(f,y,h):
    a=f(y); b=f(y+h*a/2); c=f(y+h*b/2); d=f(y+h*c)
    return y+h*(a+2*b+2*c+d)/6

def clock_integrate(f,monitor,y,T,tol):
    t=0.; h=.08; count=reject=0; steps=[]; errs=[]
    while t<T-1e-14:
        dt=min(h/monitor(y),T-t)
        a=rk(f,y,dt); b=rk(f,rk(f,y,dt/2),dt/2)
        e=np.max(abs(b-a))/15
        scale=tol*(1+np.max(abs(b)))
        if e<=scale:
            y=b+(b-a)/15; t+=dt; count+=1; steps.append(dt); errs.append(e)
        else: reject+=1
        h*=min(2.,max(.2,.9*(scale/max(e,1e-300))**.2))
        h=min(h,.2)
        assert count+reject<200000
    return y,count,reject,min(steps),max(steps),max(errs)

def flow_model(N):
    rng=np.random.default_rng(119+N)
    m=np.linspace(.6,1.4,N); g=np.linspace(-.15,.15,N); g-=g.mean()
    q=.4*rng.normal(size=(N,3)); v=.1*rng.normal(size=(N,3))
    u=np.array([.2,-.1,.3]); p=np.array([.07,.15,-.08])
    z=np.r_[q.ravel(),v.ravel(),u,p]; M=sum(m); k=.4; w=1.3; b=.12
    def unpack(z): return z[:3*N].reshape(N,3),z[3*N:6*N].reshape(N,3),z[-6:-3],z[-3:]
    def forces(z):
        q,v,u,p=unpack(z); x=q-np.average(q,axis=0,weights=m)
        S=np.sum(m*np.sum(x*x,axis=1))/M
        return -(k+b*S)*x-g[:,None]*u/m[:,None],-g@q
    def A(z,h):
        q,v,u,p=unpack(z); c=np.cos(w*h); s=np.sin(w*h)
        return np.r_[(q+h*v).ravel(),v.ravel(),c*u+s*p/w,c*p-w*s*u]
    def B(z,h):
        q,v,u,p=unpack(z); a,F=forces(z)
        return np.r_[q.ravel(),(v+h*a).ravel(),u,p+h*F]
    def f(t,z):
        q,v,u,p=unpack(z); a,F=forces(z)
        return np.r_[v.ravel(),a.ravel(),p,F-w*w*u]
    def invariants(z):
        q,v,u,p=unpack(z); x=q-np.average(q,axis=0,weights=m)
        S=np.sum(m*np.sum(x*x,axis=1))/M
        E=.5*np.sum(m*np.sum(v*v,axis=1))+.5*(p@p+w*w*(u@u))+M*(k*S/2+b*S*S/4)+u@(g@q)
        return np.r_[E,np.sum(m[:,None]*v,axis=0),np.sum(m[:,None]*np.cross(q,v),axis=0)+np.cross(u,p)]
    return z,A,B,f,invariants

def pack(r,v,m,E):
    s,sd=moments(r,v,m,E[[0,1]]); t,td=moments(r,v,m,E[[0,2]])
    return np.r_[s,sd,t,td]

def gap(r,E):
    x=r@E[0]/np.sum(r*r,axis=1)
    return np.min(np.diff(np.sort(x)))

def frames():
    for t in np.linspace(0,np.pi,48,endpoint=False):
        e=np.array([np.cos(t),np.sin(t),0]); d=np.array([-np.sin(t),np.cos(t),0]); z=np.array([0,0,1.])
        yield np.array([e,(d+z)/np.sqrt(2),(-d+z)/np.sqrt(2)])

def chart_evolve(q,v,m,acc,T,dt,origins):
    n=len(m); Elist=list(frames()); o=origins[0]
    E=max(Elist,key=lambda e:gap(q-o,e))
    Y=pack(q-o,v,m,E); switches=0; origin_switches=0; compat=0.; mingap=1e9
    states=[np.r_[q.ravel(),v.ravel()]]; times=[0.]
    for t in np.arange(0,T-1e-12,dt):
        h=min(dt,T-t)
        if np.min(np.linalg.norm(q-o,axis=1))<.38:
            new=max(origins,key=lambda a:np.min(np.linalg.norm(q-a,axis=1)))
            if np.linalg.norm(new-o)>0:
                o=new; E=max(Elist,key=lambda e:gap(q-o,e)); Y=pack(q-o,v,m,E)
                origin_switches+=1
        if gap(q-o,E)<.13:
            new=max(Elist,key=lambda e:gap(q-o,e))
            if np.linalg.norm(new-E)>1e-10:
                E=new; Y=pack(q-o,v,m,E); switches+=1
        mingap=min(mingap,gap(q-o,E))
        def f(t,y):
            r,w=from_moments(y,n,E)
            a=acc(r+o,m)
            s,sd,u,ud=y.reshape(4,2*n)
            return np.r_[sd,second(r,w,a,m,E[[0,1]]),ud,second(r,w,a,m,E[[0,2]])]
        sol=solve_ivp(f,(0,h),Y,rtol=3e-12,atol=3e-14,method='DOP853')
        assert sol.success
        Y=sol.y[:,-1]
        r,w=from_moments(Y,n,E); r+=o
        # Match to causal one-step prediction; reference trajectory not supplied.
        pred=q+h*v
        ii,jj=linear_sum_assignment(np.linalg.norm(pred[:,None,:]-r[None,:,:],axis=2))
        q=r[jj]; v=w[jj]
        compat=max(compat,np.max(abs(pack(q-o,v,m,E)-Y)))
        # Project redundant coefficients back to compatible moment manifold.
        Y=pack(q-o,v,m,E)
        states.append(np.r_[q.ravel(),v.ravel()]); times.append(t+h)
    return np.array(times),np.array(states),switches,origin_switches,compat,mingap

class PendingControls(unittest.TestCase):
    def test_01_geometry_time(self):
        # Kepler pericentre reached after half a period, known analytic endpoints.
        for e in [.5,.9,.97]:
            y0=np.array([1+e,0.,0.,np.sqrt((1-e)/(1+e))])
            ref=np.array([-(1-e),0.,0.,-np.sqrt((1+e)/(1-e))])
            f=lambda y:np.r_[y[2:],-y[:2]/np.linalg.norm(y[:2])**3]
            mon=lambda y:np.sqrt(1+np.linalg.norm(y[:2])**-3)
            data=[]
            for tol in [1e-5,1e-7,1e-9,1e-11]:
                out,n,r,lo,hi,est=clock_integrate(f,mon,y0,np.pi,tol)
                er=np.max(abs(out-ref)); data.append(er)
                print('CLOCK_KEPLER',e,tol,er,n,r,lo,hi,est,flush=True)
            self.assertLess(data[-1],data[0]); self.assertLess(data[-1],2e-6)
        rng=np.random.default_rng(172)
        for n in [3,5,8]:
            q=rng.normal(size=(n,3)); q/=np.linalg.norm(q,axis=1)[:,None]; q*=np.linspace(1,2,n)[:,None]
            m=np.linspace(.5,1,n); v=.05*rng.normal(size=q.shape); z=np.r_[q.ravel(),v.ravel()]
            f=lambda y:np.r_[y[3*n:],exact_acc(y[:3*n].reshape(n,3),m).ravel()]
            def mon(y):
                x=y[:3*n].reshape(n,3)
                return np.sqrt(1+max(sum(m[j]/np.linalg.norm(x[i]-x[j])**3 for j in range(n) if j!=i) for i in range(n)))
            T=.2
            ref=solve_ivp(lambda t,y:f(y),(0,T),z,rtol=3e-13,atol=3e-15,method='DOP853').y[:,-1]
            data=[]
            for tol in [1e-5,1e-8,1e-11]:
                out,k,r,lo,hi,est=clock_integrate(f,mon,z,T,tol)
                er=np.max(abs(out-ref)); data.append(er)
                print('CLOCK_N',n,tol,er,k,r,lo,hi,flush=True)
            self.assertLess(data[-1],1e-8)
    def test_02_composition(self):
        for N in [3,5,8]:
            z,A,B,f,inv=flow_model(N); T=1.2
            ref=solve_ivp(f,(0,T),z,rtol=2e-13,atol=2e-15,method='DOP853').y[:,-1]
            comm=np.linalg.norm(A(B(z,.1),.1)-B(A(z,.1),.1))
            def S(z,h): return A(B(A(z,h/2),h),h/2)
            w=1/(2-2**(1/3)); w0=1-2*w
            def Y(z,h): return S(S(S(z,w*h),w0*h),w*h)
            print('COMPOSITION_COMM',N,comm,flush=True); self.assertGreater(comm,1e-5)
            rows=[]
            for n in [8,16,32,64,128]:
                h=T/n; values=[]
                for method in [lambda z,h:A(B(z,h),h),S,Y]:
                    x=z.copy()
                    for j in range(n): x=method(x,h)
                    er=np.max(abs(x-ref)); d=abs(inv(x)-inv(z))
                    values.append([float(er),float(d[0]),float(np.max(d[1:]))])
                rows.append(values)
                print('COMPOSITION',N,n,values,flush=True)
            self.assertLess(rows[-1][2][0],1e-8)
            self.assertLess(rows[-1][2][0],rows[-1][1][0])
            self.assertLess(max(r[2][2] for r in rows),1e-10)
    def test_03_dynamic_chart(self):
        for n in [3,5]:
            theta=2*np.pi*np.arange(n)/n+.12; q=np.c_[np.cos(theta),np.sin(theta),np.zeros(n)]
            m=np.ones(n); omega=np.sqrt(-q[0]@exact_acc(q,m)[0]); v=omega*np.c_[-np.sin(theta),np.cos(theta),np.zeros(n)]
            T=1.4; t,s,k,j,c,gg=chart_evolve(q,v,m,exact_acc,T,.025,[np.zeros(3)])
            angles=theta[None,:]+omega*t[:,None]
            truth=np.stack([np.cos(angles),np.sin(angles),np.zeros_like(angles)],axis=-1)
            vel=omega*np.stack([-np.sin(angles),np.cos(angles),np.zeros_like(angles)],axis=-1)
            er=np.max(np.linalg.norm(s[:,:3*n].reshape(-1,n,3)-truth,axis=2))
            ev=np.max(np.linalg.norm(s[:,3*n:].reshape(-1,n,3)-vel,axis=2))
            print('CHART_ROTATION',n,k,j,c,gg,er,ev,flush=True)
            self.assertGreater(k,0); self.assertLess(er,2e-6); self.assertLess(ev,2e-5)
        q=np.array([[-.7,0,0],[.8,.7,.3],[-.5,-.8,.4]]); v=np.array([[1.,0,0],[.04,.03,0],[.02,-.05,0]])
        m=np.ones(3); T=1.4
        t,s,k,j,c,gg=chart_evolve(q,v,m,lambda x,m:np.zeros_like(x),T,.025,[np.zeros(3),np.array([0.,0.,1.5]),np.array([0.,1.5,0.])])
        truth=q[None,:,:]+t[:,None,None]*v[None,:,:]
        er=np.max(np.linalg.norm(s[:,:9].reshape(-1,3,3)-truth,axis=2))
        ev=np.max(np.linalg.norm(s[:,9:].reshape(-1,3,3)-v,axis=2))
        print('CHART_ORIGIN',k,j,c,gg,er,ev,flush=True)
        self.assertGreater(j,0); self.assertLess(er,2e-6); self.assertLess(ev,2e-5)
