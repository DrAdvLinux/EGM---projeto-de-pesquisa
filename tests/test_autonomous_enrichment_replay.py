"""Causal model-enrichment replay and adaptive integration on a fixed finite target.
Generic synthetic model; no private data or physical calibration.
"""
import unittest
import numpy as np
from test_local_tensor_director_atlas import Local,E
from test_joint_spacetime_finite_residual import embed

class Weighted(Local):
    def __init__(self,n,K,seed,spread=1.):
        super().__init__(n,K,seed)
        self.m=np.geomspace(1.,spread,n)
        q,v,d,w,u,p=self.unpack(self.z)
        # A concentrated initial pair; the force is smooth, not a point singularity.
        q[1]=q[0]+[.015,.025,.035]
        d[:,1:]*=.18
        self.z=self.pack(q,v,d,w,u,p)
    def force(self,q,d,u):
        b,db=self.basis(q); A=self.signatures(d)
        J=self.w[:,None]*(b.T@(self.m[:,None]*A))
        a=-((A@u.T)*db*self.w)@self.k
        U=b@(self.w[:,None]*u); U[:,0]=0
        dd=-self.lam*(np.sum(d*d,axis=1)-1)[:,None]*d-2*np.einsum('nc,cij,nj->ni',U,E,d)
        return a,dd/self.mu,-self.local_grad(u)-J
    def energy(self,z):
        q,v,d,w,u,p=self.unpack(z); B,_=self.basis(q); f=self.B@u
        return .5*np.sum(self.m[:,None]*v*v)+self.mu/2*np.sum(self.m[:,None]*w*w)+self.lam/4*np.sum(self.m*(np.sum(d*d,axis=1)-1)**2)+.5*np.sum(p*p+self.om2[:,None]*u*u)+self.beta/4*np.mean(np.sum(f*f,axis=1)**2)+np.sum(self.w[:,None]*(B.T@(self.m[:,None]*self.signatures(d)))*u)
    def momentum(self,z):
        q,v,d,w,u,p=self.unpack(z)
        return np.sum(self.m[:,None]*v,axis=0)+np.sum(np.sum(p[2::2]*u[1::2]-p[1::2]*u[2::2],axis=1)[:,None]*self.k[1::2],axis=0)

def march(M,T,tol,z=None,t0=0.):
    z=M.z.copy() if z is None else z.copy()
    t=t0; h=.04; hist=[]; rejects=0
    while t<T-1e-13:
        dt=min(h,T-t)
        a=M.step(z,dt); b=M.step(M.step(z,dt/2),dt/2)
        err=np.max(abs(a-b))/15; scale=tol*(1+np.max(abs(b)))
        if err<=scale:
            t+=dt; z=b; hist.append((t,z.copy()))
        else:rejects+=1
        h=min(.1,h*min(2.,max(.2,.9*(scale/max(err,1e-300))**.2)))
        assert len(hist)+rejects<10000
    return z,hist,rejects

def adapt(models,T,tol,budget):
    # Full target operator is known, but its solution is NOT available.
    # Defect monitor is sampled, not a rigorous integral enclosure.
    R=models[-1]; level=0; M=models[level]; z=M.z.copy(); t=0.; h=.035
    accum=0.; promotions=[]; hist=[(0.,embed(M,R,z))]; steps=rejects=0; jumps=[]
    while t<T-1e-13:
        dt=min(h,T-t)
        a=M.step(z,dt); b=M.step(M.step(z,dt/2),dt/2)
        err=np.max(abs(a-b))/15; scale=tol*(1+np.max(abs(b)))
        if err>scale:
            rejects+=1; h*=max(.2,.9*(scale/max(err,1e-300))**.2);continue
        F=embed(M,R,b); defect=np.max(abs(embed(M,R,M.rhs(t+dt,b))-R.rhs(t+dt,F)))
        accum+=dt*defect
        t+=dt;z=b;steps+=1
        # Promote by causal replay from initial data, not zero filling missing history.
        if accum>budget and level<len(models)-1:
            old=F; level+=1;M=models[level]
            z,replay,r=march(M,t,tol)
            new=embed(M,R,z)
            jumps.append(float(np.max(abs(new-old))))
            promotions.append((float(t),M.K,float(accum),len(replay)))
            accum=0.;rejects+=r
        hist.append((t,embed(M,R,z)))
        h=min(.1,h*min(2.,max(.2,.9*(scale/max(err,1e-300))**.2)))
        assert steps+rejects<10000
    return hist,promotions,jumps,steps,rejects

class AutonomousControls(unittest.TestCase):
    def test_adaptive_replay(self):
        for n,spread in [(3,1.),(8,10.),(12,30.)]:
            models=[Weighted(n,k,8730+n,spread) for k in [1,2,3]]
            R=models[-1];T=.6
            ref=R.ref(T)
            hist,events,jumps,steps,rejects=adapt(models,T,1e-10,.003)
            self.assertGreaterEqual(len(events),1)
            self.assertTrue(all(0<t<T for t,k,d,s in events))
            err=max(np.max(abs(z-ref.sol(t))) for t,z in hist)
            end=np.max(abs(hist[-1][1]-ref.sol(T)))
            qerr=np.max(abs(R.unpack(hist[-1][1])[0]-R.unpack(ref.sol(T))[0]))
            mom=np.max(abs(R.momentum(hist[-1][1])-R.momentum(R.z)))
            print('AUTONOMOUS_REPLAY',n,spread,'events',events,'jumps',jumps,'steps',steps,'rejects',rejects,'max_state',err,'final_state',end,'final_q',qerr,'momentum',mom,flush=True)
            self.assertEqual(events[-1][1],3);self.assertLess(end,2e-7);self.assertLess(mom,1e-9)
    def test_long_weighted(self):
        for n,spread in [(5,20.),(16,50.)]:
            M=Weighted(n,2,1950+n,spread);T=3.
            ref=M.ref(T); rows=[]
            for tol in [1e-6,1e-9,1e-11]:
                z,hist,r=march(M,T,tol)
                er=max(np.max(abs(y-ref.sol(t))) for t,y in hist)
                ee=max(abs(M.energy(y)-M.energy(M.z)) for t,y in hist)
                mom=max(np.max(abs(M.momentum(y)-M.momentum(M.z))) for t,y in hist)
                rows.append(er)
                print('LONG_WEIGHTED',n,spread,tol,'state',er,'energy',ee,'momentum',mom,'steps',len(hist),'rejects',r,flush=True)
            self.assertLess(rows[-1],rows[0]);self.assertLess(rows[-1],1e-6);self.assertLess(mom,1e-8)
