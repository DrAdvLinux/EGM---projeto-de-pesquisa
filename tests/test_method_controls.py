"""Finite, public mathematical controls. Synthetic examples; no MDGE physical validation."""
import json
import math
import unittest
import numpy as np
import sympy as s
from scipy.linalg import expm, toeplitz
from scipy.integrate import quad

def report(name, value):
    print("RESULT", name, json.dumps(value, sort_keys=True, allow_nan=False), flush=True)

class MethodControls(unittest.TestCase):
    def test_01_temporal_symbolic(self):
        t, e0, e2, e4, e6, e8, e10, n0, n1, n2, de = s.symbols(
            "t e0 e2 e4 e6 e8 e10 n0 n1 n2 de", real=True)
        e = e0+e2*t**2/2+e4*t**4/24+e6*t**6/720+e8*t**8/40320+e10*t**10/3628800
        a = s.expand(24*(e-e0-e2*t*t/2)/t**4)
        b = s.expand((4*a-a.subs(t,2*t))/3)
        da=24*(n1-n0)/t**4-12*de/t**2
        db=s.expand((4*da-(24*(n2-n0)/(2*t)**4-12*de/(2*t)**2))/3)
        checks = [s.simplify(a-e4-e6*t**2/30-e8*t**4/1680-e10*t**6/151200)==0,
                  s.simplify(b-e4+e8*t**4/420+e10*t**6/7560)==0,
                  s.simplify(db-(64*n1-n2-63*n0)/(2*t**4)+15*de/t**2)==0]
        m6,m8,eps=s.symbols("m6 m8 eps", positive=True)
        checks += [s.simplify(s.diff(m6*t**2/30+24*eps/t**4,t).subs(t,(1440*eps/m6)**s.Rational(1,6)))==0,
                   s.simplify(s.diff(m8*t**4/420+65*eps/(2*t**4),t).subs(t,(13650*eps/m8)**s.Rational(1,8)))==0]
        self.assertTrue(all(checks))
        report("temporal_symbolic", {"checks":len(checks),"simple":str(a),"richardson":str(b),"noise":str(db),
               "rms_noise_ratio_exact_initial":math.sqrt(4097)/48})

    def test_02_stf_propagation(self):
        a,b,c,d,e,p,q,r,u,v=s.symbols("a b c d e p q r u v")
        E=s.Matrix([[a,b,c],[b,d,e],[c,e,-a-d]])
        H=s.Matrix([[p,q,r],[q,u,v],[r,v,-p-u]])
        stf=lambda M: M-s.trace(M)*s.eye(3)/3
        D=-3*stf((E+H)**2-E**2)
        residual=D+3*stf(E*H+H*E+H**2)
        self.assertTrue(all(s.expand(x)==0 for x in residual))
        self.assertEqual(s.expand(s.trace(D)),0)
        report("stf",{"matrix_entries_verified":9,"trace_verified":True})

    def test_03_temporal_estimators(self):
        # Exact initial value and second derivative; independent equal-variance
        # observation errors. All methods use the same 4 samples. No simulation noise
        # needed: exact expected squared error = bias^2 + sigma^2||w||^2.
        # Calibration profiles and held-out profiles are declared in advance.
        from math import factorial
        profiles={"cal_cos":("cos",1.0),"cal_cosh":("cosh",1.0),
                  "held_cos":("cos",1.7),"held_cosh":("cosh",0.7)}
        sigma=1e-9
        grid=np.geomspace(0.012,0.35,80)
        methods=[1,2,3]
        def calc(h,degree,profile):
            typ,k=profiles[profile]; ts=h*np.arange(1,5,dtype=float)
            # Scale design to avoid powers of h in the pseudoinverse.
            X=np.column_stack([(ts/h)**(4+2*j)/factorial(4+2*j) for j in range(degree)])
            w=np.linalg.pinv(X)[0]/h**4
            f=np.cos(k*ts) if typ=="cos" else np.cosh(k*ts)
            e2=(-1 if typ=="cos" else 1)*k*k
            y=f-1-e2*ts*ts/2
            err=float(w@y-k**4)
            gain=float(np.linalg.norm(w))
            return math.hypot(err,sigma*gain),err,gain
        rows=[]
        for degree in methods:
            h=min(grid,key=lambda t:max(calc(t,degree,p)[0] for p in ("cal_cos","cal_cosh")))
            held={p:calc(h,degree,p) for p in ("held_cos","held_cosh")}
            rows.append({"fitted_jets":degree,"h":float(h),"cal_max_rmse":max(calc(h,degree,p)[0] for p in ("cal_cos","cal_cosh")),
                         "held":{p:{"rmse":v[0],"bias":v[1],"noise_gain":v[2]} for p,v in held.items()}})
        self.assertTrue(all(math.isfinite(v["rmse"]) for row in rows for v in row["held"].values()))
        report("temporal_fit",{"sigma":sigma,"grid_points":len(grid),"rows":rows,
               "limitation":"analytic scalar profiles, exact initial jets, no empirical noise"})

    def test_04_functional_observability(self):
        A=np.diag([0.5,0.8,1.0]); H=np.array([[1.,1.,0.]])
        C=np.array([[1.,0.,0.]])
        S=np.array([[1.,0.,0.],[0.,1.,0.]])
        rows=[]
        for rho in (0.,0.6):
            for L in (1,2,4,8,16):
                O=np.vstack([H@np.linalg.matrix_power(A,k) for k in range(L)])
                R=toeplitz(rho**np.arange(L))
                W=np.linalg.solve(np.linalg.cholesky(R),O)
                rank=int(np.linalg.matrix_rank(W))
                defect=float(np.linalg.norm(C@(np.eye(3)-np.linalg.pinv(W)@W)))
                gain=float(np.linalg.norm(C@np.linalg.pinv(W),2)) if defect<1e-10 else None
                I=W.T@W
                if gain is not None:
                    self.assertAlmostEqual(gain**2,float((C@np.linalg.pinv(I)@C.T)[0,0]),places=9)
                rows.append({"rho":rho,"L":L,"rank":rank,"target_gain":gain,"kernel_defect":defect})
        self.assertTrue(all(r["rank"]==min(r["L"],2) for r in rows))
        self.assertTrue(all(r["target_gain"] is None for r in rows if r["L"]==1))
        self.assertTrue(all(r["target_gain"] is not None for r in rows if r["L"]>=2))
        self.assertTrue(np.all(H@np.array([0.,0.,1.])==0))
        report("functional_observability",{"rows":rows,"spatial_reference_gain":float(np.linalg.norm(C@np.linalg.pinv(S),2)),
               "permanently_hidden_dimension":1,"hidden_target_obstructed":True})

    def test_05_memory_exact(self):
        # Independent matrix exponential and scalar quadrature, with known hidden initial condition.
        # D=0 includes persistent memory; D<0 decays. No fitted gravitational dynamics.
        rows=[]
        for D in (0.,-0.3):
            M=np.array([[-0.1,1.],[-2.,D]])
            z0=np.array([1.,0.4])
            errs=[]; omitted=[]
            for t in np.linspace(0,4,41):
                z=expm(M*t)@z0
                memory=quad(lambda u:-2*math.exp(D*(t-u))*(expm(M*u)@z0)[0],0,t,epsabs=1e-12)[0]
                rhs=-0.1*z[0]+math.exp(D*t)*z0[1]+memory
                errs.append(abs((M@z)[0]-rhs))
                omitted.append(abs((M@z)[0]+0.1*z[0]))
            alt=expm(M*0.5)@np.array([1.,-0.4])
            ref=expm(M*0.5)@z0
            row={"D":D,"max_identity_residual":max(errs),"max_omitted_term":max(omitted),
                 "different_hidden_initial_x_gap_at_half":abs(float(ref[0]-alt[0]))}
            self.assertLess(row["max_identity_residual"],1e-10)
            self.assertGreater(row["different_hidden_initial_x_gap_at_half"],1e-2)
            rows.append(row)
        report("memory",{"rows":rows,"conclusion":"exact identity does not eliminate unknown initial hidden state"})

if __name__ == "__main__":
    unittest.main()
