"""Generic block composition and adaptive reciprocal field tracking."""
import unittest
import numpy as np
from test_integrated_tensor_field_controls import Model

def block_step(M,z,h,mask):
    # Exact linear flow; reciprocal kick split into disjoint modal Hamiltonians.
    def S(x,d):
        x=M.Aflow(x,d/2)
        x=M.Bflow(x,d,mask)
        x=M.Bflow(x,d,~mask)
        return M.Aflow(x,d/2)
    w=1/(2-2**(1/3))
    return S(S(S(z,w*h),(1-2*w)*h),w*h)

def evolve(M,T,tol):
    t=0.; z=M.z.copy(); h=.025; accepted=reject=changes=0; prev=None; jumps=0.; history=[]
    while t<T-1e-13:
        q,v,u,p=M.unpack(z)
        en=np.sum(p*p+M.om**2*u*u,axis=(1,2))
        mask=en>np.median(en)
        # Monitor has inverse-time scaling in normalized model.
        monitor=np.sqrt(1+np.sum(en)+max(np.sum(v*v,axis=1)))
        dt=min(h/monitor,T-t)
        a=block_step(M,z,dt,mask)
        b=block_step(M,block_step(M,z,dt/2,mask),dt/2,mask)
        err=np.max(abs(b-a))/15
        scale=tol*(1+np.max(abs(b)))
        if err<=scale:
            if prev is not None: changes+=int(np.any(mask!=prev))
            zt=M.transfer(z,mask)
            jumps+=np.max(abs(zt-z)); prev=mask.copy()
            # Accept the symmetric two-half-step flow, not Richardson extrapolation.
            z=b; t+=dt; accepted+=1; history.append(dt)
        else: reject+=1
        h*=min(2.,max(.25,.9*(scale/max(err,1e-300))**.2)); h=min(h,.15)
        assert accepted+reject<20000
    return z,accepted,reject,changes,jumps,min(history),max(history)

class BlockTracking(unittest.TestCase):
    def test_adaptive_joint_refinement(self):
        for n in [3,5,8]:
            M=Model(n,960+n); T=.4; sol=M.ref(T); truth=sol.y[:,-1]
            q,v,u,p=M.unpack(M.z); mask=np.arange(M.nk)%2==0
            mismatch=np.max(abs(M.Bflow(M.Bflow(M.z,.03,mask),.03,~mask)-M.Bflow(M.z,.03)))
            self.assertLess(mismatch,1e-13)
            rows=[]
            for tol in [1e-5,1e-7,1e-9,1e-11]:
                z,steps,reject,changes,jumps,lo,hi=evolve(M,T,tol)
                e=np.max(abs(z-truth)); pe=np.max(abs(M.unpack(z)[0]-M.unpack(truth)[0])); rows.append(e)
                print('JOINT_REFINE',n,tol,'state',e,'position',pe,'energy',abs(M.energy(z)-M.energy(M.z)),'steps',steps,'rejections',reject,'membership_changes',changes,'transfer_residual',jumps,'step_range',lo,hi,'kick_identity',mismatch,flush=True)
            self.assertLess(rows[-1],rows[0]); self.assertLess(rows[-1],1e-7)
    def test_observability_integrated_flow(self):
        # Observation adapter exposes just u,p of the numerical field to the inverse.
        for n in [3,5,8]:
            M=Model(n,1811+n); T=.30
            class Samples:
                def __init__(self,dt):
                    self.dt=dt; z=M.z.copy(); self.data=[z.copy()]
                    for i in range(round(T/dt)):
                        q,v,u,p=M.unpack(z); en=np.sum(p*p+M.om**2*u*u,axis=(1,2))
                        z=block_step(M,z,dt,en>np.median(en)); self.data.append(z.copy())
                def sol(self,t):
                    # Particle coordinates and velocities explicitly inaccessible to inverse.
                    x=self.data[round(t/self.dt)].copy(); x[:6*n]=np.nan; return x
            ref=M.ref(T).y[:,-1]
            errors=[]
            for h in [.003,.0015,.00075]:
                obs=Samples(h); r,rd=M.load_from_field(obs,T,h); q,v,m,c,a=M.inverse(r,rd)
                qr,vr,_,_=M.unpack(ref)
                e=np.max(abs(np.angle(np.exp(1j*(q-qr))))); ev=np.max(abs(v-vr)); em=np.max(abs(m-M.m))
                errors.append((e,ev))
                print('TRACK_FROM_COMPOSED_FIELD',n,h,'position',e,'velocity',ev,'mass',em,'cond',c,'axis',a,flush=True)
            self.assertLess(errors[-1][0],2e-5); self.assertLess(errors[-1][1],2e-3)
