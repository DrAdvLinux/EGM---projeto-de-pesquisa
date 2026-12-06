"""Generic target-oriented comparison bound for a smooth reciprocal oscillator system.
Independent numerical control; no private project data."""
import unittest
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp

class GoalComparison(unittest.TestCase):
    def test_block_bound(self):
        # Two field oscillators, one retained and one omitted.
        # q'=v, v'=g1*a1+g2*a2, a'=omega*b, b'=-omega*a-g*q.
        # Use opposite coupling signs in particle and oscillator sector consistently
        # via H= v^2/2 + sum(a^2+b^2)/2 + q*sum(g*a/omega).
        g=np.array([.12,.015]); w=np.array([1.3,2.7]); T=.9
        def rhs(t,z,g,w):
            q,v=z[:2]; a=z[2:2+len(g)]; b=z[2+len(g):]
            return np.r_[v,-np.dot(g/w,a),w*b,-w*a-g*q]
        t=np.linspace(0,T,101)
        z0=np.array([.2,.03,.1,0.,.02,0.])
        ref=solve_ivp(rhs,(0,T),z0,args=(g,w),t_eval=t,method='DOP853',rtol=1e-12,atol=1e-14)
        red=solve_ivp(rhs,(0,T),z0[[0,1,2,4]],args=(g[:1],w[:1]),t_eval=t,method='DOP853',rtol=1e-12,atol=1e-14)
        self.assertTrue(ref.success and red.success)
        # Comparison on q,v, retained oscillator error, omitted oscillator norm.
        # Omitted forcing depends on full q, bounded using full-system Lipschitz.
        # Linear full system matrix yields independent a priori norm estimate.
        A=np.column_stack([rhs(0,np.eye(6)[:,j],g,w) for j in range(6)])
        Qmax=np.linalg.norm(z0)*np.exp(np.linalg.norm(A,2)*T)
        C=np.array([[0,1,0,0,0],[0,0,g[0]/w[0],g[1]/w[1],0],
                    [g[0],0,0,0,0],[0,0,0,0,g[1]*Qmax],[0,0,0,0,0]])
        b=(expm(T*C)@np.array([0.,0.,0.,0.,1.]))[0]
        err=max(abs(ref.y[0]-red.y[0]))
        print('target_error',err,'comparison_bound',b,flush=True)
        self.assertLessEqual(err,b+1e-12)
        self.assertGreater(err,0)

    def test_exact_memory_identity(self):
        w=2.; T=1.; t=np.linspace(0,T,1001)
        # q(t)=sin(t) prescribed solely as a kernel verification.
        from scipy.integrate import simpson
        ref=solve_ivp(lambda t,z:[z[1],-w*w*z[0]+np.sin(t)],(0,T),[.2,.1],rtol=1e-12,atol=1e-14,method='DOP853')
        value=.2*np.cos(w*T)+.1*np.sin(w*T)/w+simpson(np.sin(w*(T-t))/w*np.sin(t),x=t)
        err=abs(value-ref.y[0,-1])
        print('memory_kernel_error',err,flush=True)
        self.assertLess(err,1e-10)
