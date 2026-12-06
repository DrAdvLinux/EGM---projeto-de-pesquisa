"""Generic regularized temporal chart and finite atlas controls."""
import unittest
import numpy as np
from scipy.optimize import brentq
from test_adaptive_clock_composition_atlas import rk
from test_mixed_moment_joint_constraints import encode,decode

class RegularizedControls(unittest.TestCase):
    def test_06_regularized_clock(self):
        # Planar Kepler energy -1/2, z=w^2, dt/ds=|w|^2.
        # w''=-w/4; starting at apocentre, t=s+e*sin(s).
        for e in [.9,.97,.9999]:
            w0=np.sqrt(1+e)+0j; d0=.5j*np.sqrt(1-e)
            wexact=lambda s:w0*np.cos(s/2)+2*d0*np.sin(s/2)
            dexact=lambda s:-.5*w0*np.sin(s/2)+d0*np.cos(s/2)
            tgrid=np.linspace(0,np.pi,9)
            # use analytic time map for evaluation, not future orbital positions
            sgrid=[brentq(lambda s:s+e*np.sin(s)-t,0,np.pi) for t in tgrid]
            def f(y): return np.array([y[1],-y[0]/4])
            rows=[]
            for n in [16,32,64,128,256]:
                err=0.
                for s in sgrid:
                    if s==0: continue
                    def solve(k):
                        y=np.array([w0,d0])
                        for j in range(k): y=rk(f,y,s/k)
                        return y
                    a=solve(n); b=solve(2*n); w,d=b+(b-a)/15
                    exact=wexact(s); dref=dexact(s)
                    err=max(err,abs(w*w-exact*exact),abs(2*w*d/abs(w)**2-2*exact*dref/abs(exact)**2))
                rows.append(float(err))
            # Exact harmonic propagator independently checked against analytic apocentre-to-pericentre state.
            w=wexact(np.pi); d=dexact(np.pi); z=w*w; v=2*w*d/abs(w)**2
            endpoint=max(abs(z+(1-e)),abs(v+1j*np.sqrt((1+e)/(1-e))))
            print('REG_CLOCK',e,'errors',rows,'exact_endpoint',endpoint,flush=True)
            self.assertLess(rows[-1],rows[0]); self.assertLess(rows[-1],2e-7)
            self.assertLess(endpoint,1e-8)
    def test_07_finite_atlas(self):
        rng=np.random.default_rng(827)
        for n in [3,5,8]:
            # At most n(n-1)/2 distinct unoriented difference directions.
            # Each pair excludes at most one of these distinct normals.
            # At most n of n+1 origins can coincide with sources.
            origins=np.c_[np.arange(n+1)*.25,np.zeros((n+1,2))]
            normals=np.array([[np.cos(t),np.sin(t),.5] for t in np.linspace(0,2*np.pi,n*(n-1)//2+1,endpoint=False)])
            normals/=np.linalg.norm(normals,axis=1)[:,None]
            Elist=[]
            for k in normals:
                e=np.cross(k,[0.,0.,1.]); e/=np.linalg.norm(e)
                Elist.append(np.array([e,np.cross(k,e),k]))
            errors=[]; gaps=[]; conds=[]
            for j in range(12):
                q=rng.normal(size=(n,3))
                q[0]=origins[0]; v=.04*rng.normal(size=q.shape); m=np.linspace(.6,1.4,n)
                o=max(origins,key=lambda x:np.min(np.linalg.norm(q-x,axis=1)))
                r=q-o; X=r/np.sum(r*r,axis=1)[:,None]
                def gap(E):
                    z=X@E[0]+1j*(X@E[1])
                    return min(abs(z[i]-z[j]) for i in range(n) for j in range(i))
                # select by measured conditioning among admissible charts, not reference error.
                options=[]
                for E in Elist:
                    if gap(E)<1e-9: continue
                    data=encode(r,v,m,E); s=data[0]
                    H=np.array([s[k:k+n] for k in range(n)])
                    options.append((np.linalg.cond(H),E,data))
                c,E,data=min(options,key=lambda x:x[0]); a,b,mm,cc,imag=decode(*data,E)
                ix=np.argsort(mm); a,b,mm=a[ix]+o,b[ix],mm[ix]
                er=max(np.max(abs(a-q)),np.max(abs(b-v)),np.max(abs(mm-m)))
                errors.append(er); gaps.append(gap(E)); conds.append(c)
            print('ATLAS',n,'cases',len(errors),'max_error',max(errors),'min_gap',min(gaps),'max_cond',max(conds),flush=True)
            self.assertLess(max(errors),1e-4)
