"""Cross-mode nonlinearity and finite spatial enrichment controls.
Generic synthetic Hamiltonian; no private data.
"""
import unittest
import numpy as np
from test_integrated_tensor_field_controls import Model
from test_tensor_adaptive_block_tracking import block_step,evolve
from test_closed_tensor_moment_evolution import encode,pack,unpack,rhs
from scipy.integrate import solve_ivp

class CrossModel(Model):
    def __init__(self,n,seed):
        super().__init__(n,seed); self.beta=8.
    def force(self,q,u,mask=None):
        a,F=super().force(q,u)
        # replace independent quartics by one global quartic
        F+=self.beta*np.sum(u*u,axis=(1,2),keepdims=True)*u
        F-=self.beta*np.sum(u*u)*u
        if mask is not None:
            a,F0=super().force(q,u,mask)
            F=F*mask[:,None,None]
        return a,F
    def energy(self,z):
        q,v,u,p=self.unpack(z)
        return super().energy(z)-self.beta/4*np.sum(np.sum(u*u,axis=(1,2))**2)+self.beta/4*np.sum(u*u)**2

class CrossModeControls(unittest.TestCase):
    def test_cross_modes_and_enrichment(self):
        for n in [3,5,8]:
            M=CrossModel(n,3401+n); T=.3; ref=M.ref(T)
            zref=ref.y[:,-1]; q,v,u,p=M.unpack(M.z)
            mask=np.max(abs(M.k),axis=1)<=2
            u2=u.copy(); u2[~mask]*=2
            a,F=M.force(q,u); a2,F2=M.force(q,u2)
            effect=np.max(abs((F2-F)[mask]))
            self.assertGreater(effect,1e-6)
            full=block_step(M,M.z,.03,mask)
            identity=np.max(abs(full-M.Y(M.z,.03)))
            self.assertLess(identity,1e-13)
            z,steps,rejections,changes,jumps,lo,hi=evolve(M,T,1e-11)
            err=np.max(abs(z-zref)); energy=abs(M.energy(z)-M.energy(M.z))
            print('CROSS_MODE',n,'feedback',effect,'split_identity',identity,'state',err,'energy',energy,'changes',changes,'transfer',jumps,flush=True)
            self.assertLess(err,1e-7)
            data=[]
            for cut in sorted(set([1,2,4,8,2*n-1])):
                mask=np.max(abs(M.k),axis=1)<=cut
                y=M.z.copy()
                for j in range(128): y=M.Y(y,T/128,mask)
                pe=np.max(abs(M.unpack(y)[0]-M.unpack(zref)[0]))
                ee=np.max(abs(y-zref))
                data.append(ee)
                print('SPATIAL_ENRICH',n,cut,int(sum(mask)),pe,ee,flush=True)
            self.assertLess(data[-1],1e-7); self.assertLess(data[-1],data[0])
    def test_cross_mode_closed_state(self):
        for n in [3,5,8]:
            M=CrossModel(n,3601+n); q,v,u,p=M.unpack(M.z)
            rho,sig=encode(M,q,v); Y=pack(u,p,rho,sig)
            T=.2; ref=M.ref(T)
            sol=solve_ivp(lambda t,z:rhs(M,z),(0,T),Y,rtol=1e-11,atol=1e-13,method='DOP853')
            self.assertTrue(sol.success)
            U,P,R,S=unpack(M,sol.y[:,-1]); Q,V,mm,c,a=M.inverse(R,S)
            q0,v0,u0,p0=M.unpack(ref.y[:,-1])
            ep=np.max(abs(np.angle(np.exp(1j*(Q-q0)))))
            ev=np.max(abs(V-v0)); ef=max(np.max(abs(U-u0)),np.max(abs(P-p0)))
            print('CROSS_CLOSED',n,ep,ev,ef,flush=True)
            self.assertLess(max(ep,ev,ef),1e-7)
