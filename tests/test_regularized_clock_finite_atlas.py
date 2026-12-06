"""Generic regularized temporal chart and finite atlas controls."""
import unittest
import numpy as np
from scipy.optimize import brentq
from test_adaptive_clock_composition_atlas import rk
from test_mixed_moment_joint_constraints import encode,decode

import mpmath as mp

def encode_mp(q,v,m,E):
    # Generate the synthetic observations in the requested arithmetic precision.
    # No future state and no Cartesian state passed to the inverse.
    q=[[mp.mpf(float(x)) for x in row] for row in q]
    v=[[mp.mpf(float(x)) for x in row] for row in v]
    m=[mp.mpf(float(x)) for x in m]
    E=mp.matrix([[mp.mpf(float(x)) for x in row] for row in E])
    n=len(m); z=[]; zd=[]; eta=[]; ed=[]; w=[]; wd=[]
    for x,y,mi in zip(q,v,m):
        d2=sum(t*t for t in x); d=mp.sqrt(d2); f=sum(a*b for a,b in zip(x,y))/d2
        X=E*mp.matrix([t/d2 for t in x])
        V=E*mp.matrix([(b-2*f*a)/d2 for a,b in zip(x,y)])
        z.append(X[0]+1j*X[1]); zd.append(V[0]+1j*V[1])
        eta.append(X[2]); ed.append(V[2]); w.append(mi/d); wd.append(-mi*f/d)
    def term(l,j): return l*z[j]**(l-1)*zd[j] if l else 0
    s=[sum(w[j]*z[j]**l for j in range(n)) for l in range(2*n)]
    sd=[sum(wd[j]*z[j]**l+w[j]*term(l,j) for j in range(n)) for l in range(2*n)]
    p=[sum(w[j]*eta[j]*z[j]**l for j in range(n)) for l in range(n)]
    pd=[sum((wd[j]*eta[j]+w[j]*ed[j])*z[j]**l+w[j]*eta[j]*term(l,j) for j in range(n)) for l in range(n)]
    return s,sd,p,pd,E

def decode_mp(data):
    s,sd,p,pd,E=data; n=len(p)
    H=mp.matrix([[s[i+j] for j in range(n)] for i in range(n)])
    c=mp.lu_solve(H,mp.matrix([-s[n+i] for i in range(n)]))
    poly=[mp.mpc(1)]+[c[j] for j in range(n-1,-1,-1)]
    # Double-precision roots are merely initial guesses, not observations.
    guess=np.roots(np.array([complex(x) for x in poly]))
    roots=[mp.findroot(lambda z:mp.polyval(poly,z),mp.mpc(complex(g)),solver='newton',df=lambda z:mp.polyval([poly[i]*(n-i) for i in range(n)],z),tol=mp.mpf('1e-60'),maxsteps=100) for g in guess]
    if min(abs(roots[i]-roots[j]) for i in range(n) for j in range(i))<mp.mpf('1e-40'):
        roots=mp.polyroots(poly,maxsteps=2000,extraprec=100)
    A=mp.matrix([[z**l for z in roots] for l in range(n)])
    w=mp.lu_solve(A,mp.matrix(s[:n]))
    B=mp.matrix([[z**l for z in roots]+[(l*z**(l-1) if l else 0) for z in roots] for l in range(2*n)])
    wv=mp.lu_solve(B,mp.matrix(sd))
    zd=[wv[n+j]/w[j] for j in range(n)]
    eta0=mp.lu_solve(A,mp.matrix(p)); eta=[eta0[j]/w[j] for j in range(n)]
    rhs=[pd[l]-sum((l*roots[j]**(l-1) if l else 0)*w[j]*eta[j]*zd[j] for j in range(n)) for l in range(n)]
    ed0=mp.lu_solve(A,mp.matrix(rhs)); ed=[(ed0[j]-wv[j]*eta[j])/w[j] for j in range(n)]
    qs=[]; vs=[]; ms=[]
    for j in range(n):
        X=mp.lu_solve(E,mp.matrix([roots[j].real,roots[j].imag,eta[j].real]))
        V=mp.lu_solve(E,mp.matrix([zd[j].real,zd[j].imag,ed[j].real]))
        d2=sum(x*x for x in X); f=sum(x*y for x,y in zip(X,V))/d2
        qs.append([float(x/d2) for x in X])
        vs.append([float((y-2*f*x)/d2) for x,y in zip(X,V)])
        ms.append(float(w[j].real/mp.sqrt(d2)))
    return np.array(qs),np.array(vs),np.array(ms)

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
            errors=[]; baseline=[]; gaps=[]; conds=[]; promoted=0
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
                baseline.append(er)
                if c>1e8:
                    with mp.workdps(70):
                        aa,bb,mm=decode_mp(encode_mp(r,v,m,E))
                    ix=np.argsort(mm); aa,bb,mm=aa[ix]+o,bb[ix],mm[ix]
                    er=max(np.max(abs(aa-q)),np.max(abs(bb-v)),np.max(abs(mm-m)))
                    promoted+=1
                errors.append(er); gaps.append(gap(E)); conds.append(c)
            print('ATLAS',n,'cases',len(errors),'baseline',max(baseline),'promoted',promoted,'max_error',max(errors),'min_gap',min(gaps),'max_cond',max(conds),flush=True)
            self.assertLess(max(errors),1e-4)
            if n==8: self.assertGreater(max(baseline),1e-4)
