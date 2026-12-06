"""Generic spectral continuum approach, action perturbation and radiation balances."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_local_tensor_director_atlas import Local
from test_joint_spacetime_finite_residual import embed
from test_autonomous_enrichment_replay import march

class GradientAction(Local):
    def __init__(self,n,K,seed,gamma):
        super().__init__(n,K,seed);self.gamma=gamma
        # derivative matrix in real Fourier basis
        self.DB=[]
        for j in range(3):
            D=np.zeros_like(self.B)
            D[:,1::2]=-self.B[:,2::2]*self.k[1::2,j]
            D[:,2::2]=self.B[:,1::2]*self.k[2::2,j]
            self.DB.append(D)
    def extra(self,u):
        du=[D@u for D in self.DB]; r=sum(np.sum(x*x,axis=1) for x in du)
        return self.gamma/4*np.mean(r*r),self.gamma*sum(D.T@(r[:,None]*x) for D,x in zip(self.DB,du))/len(r)
    def local_grad(self,u):
        return super().local_grad(u)+self.extra(u)[1]
    def energy(self,z):
        return super().energy(z)+self.extra(self.unpack(z)[-2])[0]

class ContinuumAction(unittest.TestCase):
    def test_nested_galerkin(self):
        # Smooth low-mode data, same projected local action at each K.
        for n in [3,8]:
            T=.18; levels=[Local(n,k,2201+n) for k in [2,3,4]]
            R=levels[-1]; ref=R.ref(T,1e-12).y[:,-1]
            rows=[]
            for M in levels:
                z=M.ref(T,2e-12).y[:,-1]
                q,v,d,w,u,p=R.unpack(embed(M,R,z));qr,vr,dr,wr,ur,pr=R.unpack(ref)
                H1=np.sqrt(np.sum(R.om2[:,None]*(u-ur)**2)+np.sum((p-pr)**2))
                residual=np.linalg.norm(embed(M,R,M.rhs(T,z))-R.rhs(T,embed(M,R,z)))
                rows.append(H1)
                print('GALERKIN_NESTED',n,M.K,len(M.k),'field_energy_norm',H1,'position',np.max(abs(q-qr)),'instant_defect',residual,flush=True)
            self.assertLess(rows[-1],1e-8);self.assertLess(rows[1],rows[0])
    def test_alternative_gradient_action(self):
        for n in [3,5]:
            M=GradientAction(n,2,771+n,0.);T=.25
            ref=M.ref(T).y[:,-1];rows=[]
            for g in [.1,.03,.01,0.]:
                A=GradientAction(n,2,771+n,g)
                q,v,d,w,u,p=A.unpack(A.z); rng=np.random.default_rng(41);h=1e-6;D=rng.normal(size=u.shape)
                ep=A.energy(A.pack(q,v,d,w,u+h*D,p));em=A.energy(A.pack(q,v,d,w,u-h*D,p))
                a,b,F=A.force(q,d,u); grad=abs((ep-em)/(2*h)-np.sum((A.om2[:,None]*u-F)*D))
                z,hist,r=march(A,T,1e-11); truth=A.ref(T).y[:,-1]
                err=np.max(abs(z-truth));shift=np.max(abs(truth-ref));rows.append(shift)
                print('GRADIENT_ACTION',n,g,'gradient_error',grad,'integration_error',err,'model_shift',shift,'energy',abs(A.energy(z)-A.energy(A.z)),flush=True)
                self.assertLess(grad,1e-7);self.assertLess(err,1e-7)
            self.assertGreater(rows[0],rows[1]);self.assertLess(rows[-1],1e-12)

class RadiationLimits(unittest.TestCase):
    def test_peters_balance(self):
        # G=c=M=1, reduced mass .2; orbit averaged leading radiation reaction.
        mu=.2; B=64*mu/5; a0=30.;T=2e4
        for e0 in [0.,.3,.7]:
            def f(t,z):
                a,e,Erad=z
                da=-B/a**3*(1+73/24*e*e+37/96*e**4)/(1-e*e)**3.5
                de=-304*mu/15*e/a**4*(1+121/304*e*e)/(1-e*e)**2.5
                return [da,de,-mu/(2*a*a)*da]
            def stop(t,z): return z[0]*(1-z[1])-8.
            stop.terminal=True; stop.direction=-1
            ref=solve_ivp(f,(0,T),[a0,e0,0.],rtol=2e-12,atol=2e-14,method='DOP853',t_eval=np.linspace(0,T,101),events=stop)
            end=ref.t_events[0][0] if len(ref.t_events[0]) else T
            print('RADIATION_DOMAIN',e0,'end',end,'stop_pericentre',8.,flush=True)
            self.assertTrue(ref.success)
            a,e,E=ref.y; balance=np.max(abs(-mu/(2*a)+E+mu/(2*a0)))
            # Alternative variable x=a^4, retaining emitted energy.
            def g(t,z):
                x,e,E=z;a=x**.25;da,de,p=f(t,[a,e,E]);return [4*a**3*da,de,p]
            sol=solve_ivp(g,(0,end),[a0**4,e0,0.],rtol=2e-12,atol=2e-14,method='DOP853',t_eval=ref.t)
            self.assertTrue(sol.success)
            err=np.max(abs(sol.y[0]**.25-a))
            if e0==0.: invariant=np.max(abs(a**4-(a0**4-4*B*ref.t)))/a0**4
            else:
                C=lambda a,e:a*(1-e*e)*e**(-12/19)*(1+121/304*e*e)**(-870/2299)
                invariant=np.max(abs(C(a,e)/C(a0,e0)-1))
            print('RADIATION_BALANCE',e0,'a_final',a[-1],'e_final',e[-1],'balance',balance,'representation',err,'analytic_invariant',invariant,flush=True)
            self.assertLess(max(balance,err,invariant),1e-7)
    def test_coherent_quadrupole(self):
        # Exact Newtonian equal-mass rotating regular polygon. Leading quadrupole only.
        for n in [2,3,4,8]:
            q=np.c_[np.cos(2*np.pi*np.arange(n)/n),np.sin(2*np.pi*np.arange(n)/n),np.zeros(n)]
            d=q[None,:,:]-q[:,None,:];r=np.linalg.norm(d,axis=2);np.fill_diagonal(r,np.inf)
            a=np.sum(d/r[:,:,None]**3,axis=1);omega=np.sqrt(-a[0]@q[0])
            v=omega*np.c_[-q[:,1],q[:,0],q[:,2]];j=-omega**2*v
            outer=lambda x,y:np.einsum('ni,nj->nij',x,y)
            Q=outer(j,q)+outer(q,j)+3*(outer(a,v)+outer(v,a))
            Q-=np.trace(Q,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
            total=np.sum(np.sum(Q,axis=0)**2)/5; incoherent=np.sum(Q*Q)/5
            print('COHERENT_QUAD',n,total,incoherent,flush=True)
            if n>2:self.assertLess(total,1e-20);self.assertGreater(incoherent,0)
            else:self.assertGreater(total,0)
    def test_schwarzschild_2pn_circular(self):
        # Exact geodesic specific binding energy in terms of x=M/r.
        for x in [.01,.025,.05,.1]:
            exact=(1-2*x)/np.sqrt(1-3*x)-1
            series=[-x/2,-x/2+3*x*x/8,-x/2+3*x*x/8+27*x**3/16]
            e=[abs(a-exact) for a in series]
            print('TEST_MASS_2PN',x,exact,e,flush=True);self.assertLess(e[2],e[1]);self.assertLess(e[1],e[0])
