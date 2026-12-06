"""Independent numerical refinement and synthetic model selection controls."""
import unittest, heapq
import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from test_separate_synthetic_regimes import integrate, config, hidden_basis, run_orbit, poserr, exact_acc
from test_regional_collective_adaptive_controls import g,tidal,segment_dist,bound,average

def global_adaptive(a,b,R,m,tol):
    r=a-b; ell=np.linalg.norm(r)
    def cost(lo,hi):
        d=segment_dist(b+hi*r,b+lo*r,R)
        return (hi-lo)**5*ell**5*np.sum(m/d**7)/6
    total=cost(0,1); heap=[(-total,0.,1.)]
    while total>tol:
        neg,lo,hi=heapq.heappop(heap); mid=(lo+hi)/2
        c1=cost(lo,mid); c2=cost(mid,hi)
        total+=neg+c1+c2
        heapq.heappush(heap,(-c1,lo,mid)); heapq.heappush(heap,(-c2,mid,hi))
    cert=-sum(x[0] for x in heap)
    out=np.zeros((3,3))
    for _,lo,hi in heap:
        mid=(lo+hi)/2; h=hi-lo; shift=h/(2*np.sqrt(3))
        out+=h/2*(tidal(b+(mid-shift)*r,R,m)+tidal(b+(mid+shift)*r,R,m))
    return out@r,len(heap),cert

def dictionary(q,m,length):
    x=q-np.average(q,axis=0,weights=m)
    s=np.average(np.sum(x*x,axis=1),weights=m)
    y=np.zeros_like(q)
    for i in range(len(m)):
        for j in range(len(m)):
            if i==j: continue
            d=q[j]-q[i]; r=np.linalg.norm(d)
            y[i]+=m[j]*d/r**3*(1+r/length)*np.exp(-r/length)
    return np.stack([y,-s*x],axis=-1)

class Refinements(unittest.TestCase):
    def test_13_global_error_budget(self):
        a=np.array([.6,.1,0]); b=np.array([-.6,-.1,0]); m=np.array([.6,.9,1.1])
        for h in [.05,.1,.2,.5,1.,2.]:
            R=np.array([[.15,h,.13],[1.5,1.2,-.4],[-1.1,-1.,.8]])
            truth=g(a,R,m)-g(b,R,m); tol=1e-6
            nu=int(np.ceil((bound(a,b,R,m,1,True)*np.linalg.norm(a-b)/tol)**.25))
            out,n,c=global_adaptive(a,b,R,m,tol); er=np.linalg.norm(out-truth)
            print('GLOBAL_ADAPT',h,nu,n,er,c,flush=True)
            self.assertLessEqual(c,tol+1e-14); self.assertLessEqual(er,c+1e-12)
    def test_14_picard_quadrature_refinement(self):
        for r0 in [8.,15.,40.]:
            M=1.; T=2.; u0=1/r0; L2=M*r0*r0/(r0-3*M)*.94
            ref=integrate(lambda t,z:[z[1],M/L2-z[0]+3*M*z[0]**2],[u0,0.],T,2e-13)
            data=[]
            for N in [1000,2000,4000,8000]:
                phi=np.linspace(0,T,N+1); u=M/L2+(u0-M/L2)*np.cos(phi); inds=np.arange(0,N+1,N//80) if N%80==0 else None
                # compare at end; also maximum over common 40 evenly spaced samples
                inds=np.arange(0,N+1,N//40); truth=ref[::2,0]
                for k in range(20):
                    f=3*M*u*u
                    u=M/L2+(u0-M/L2)*np.cos(phi)+np.sin(phi)*cumulative_simpson(np.cos(phi)*f,x=phi,initial=0)-np.cos(phi)*cumulative_simpson(np.sin(phi)*f,x=phi,initial=0)
                err=np.max(abs(1/u[inds]-1/truth)); data.append(float(err))
            print('PICARD_SIMPSON',r0,data,flush=True)
            self.assertLess(data[-1],1e-10)
    def test_15_unknown_scale_discrimination(self):
        rng=np.random.default_rng(871)
        cases=[config(3+j%5,rng) for j in range(20)]
        # Training and validation independent configurations. Search scale via validation.
        coeff=np.array([.16,.035])
        train=cases[:12]; val=cases[12:]
        def design(cases,l):
            return np.vstack([dictionary(q,m,l).reshape(-1,2) for q,v,m in cases])
        for injected in [False,True]:
            ya=design(train,.83)@coeff if injected else np.zeros( sum(q.size for q,v,m in train))
            yb=design(val,.83)@coeff if injected else np.zeros(sum(q.size for q,v,m in val))
            ya=ya+1e-5*rng.normal(size=len(ya)); yb=yb+1e-5*rng.normal(size=len(yb))
            scores=[]
            for l in np.linspace(.3,1.5,121):
                A=design(train,l); B=design(val,l)
                fit=np.linalg.lstsq(A,ya,rcond=None)[0]
                scores.append((np.sqrt(np.mean((B@fit-yb)**2)),l,fit))
            score,l,fit=min(scores,key=lambda x:x[0]); null=np.sqrt(np.mean(yb**2))
            accept=score<.1*null
            print('MODEL_SELECTION',injected,'scale',l,'coeff',fit.tolist(),'null',null,'validation',score,'accepted',accept,flush=True)
            self.assertEqual(accept,injected)
            if injected: self.assertLess(abs(l-.83),.015)
