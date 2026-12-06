"""Generic symmetric-hyperbolic wave/region-balance reference checks.
These are elementary PDE identities, not a gravitational simulation.
"""
import unittest
import sympy as s

class RegionalWaveReference(unittest.TestCase):
    def test_mean_needs_boundary_flux(self):
        x,t=s.symbols("x t", real=True)
        e=s.cos(x)*s.sin(t)
        b=s.sin(x)*s.cos(t)
        self.assertEqual(s.simplify(s.diff(e,t)-s.diff(b,x)),0)
        self.assertEqual(s.simplify(s.diff(b,t)-s.diff(e,x)),0)
        lo,hi=-s.pi/2,s.pi/2
        mean=lambda f:s.simplify(s.integrate(f,(x,lo,hi))/(hi-lo))
        self.assertEqual(mean(e.subs(t,0)),0)
        self.assertEqual(mean(b.subs(t,0)),0)
        self.assertEqual(s.simplify(s.diff(mean(e),t).subs(t,0)),2/s.pi)
        self.assertEqual(s.simplify(s.diff(mean(e),t)-(b.subs(x,hi)-b.subs(x,lo))/(hi-lo)),0)
        print("regional_mean_initial_derivative",2/s.pi,"vs zero field: 0")

    def test_quadratic_energy_and_interface_flux(self):
        x,t=s.symbols("x t", real=True)
        e=s.cos(x)*s.sin(t)
        b=s.sin(x)*s.cos(t)
        q=e**2+b**2
        flux=-2*e*b
        self.assertEqual(s.trigsimp(s.diff(q,t)+s.diff(flux,x)),0)
        lo,mid,hi=0,s.pi/4,s.pi/2
        energy=lambda a,c:s.integrate(q,(x,a,c))
        residual=lambda a,c:s.trigsimp(s.diff(energy(a,c),t)+flux.subs(x,c)-flux.subs(x,a))
        self.assertEqual(residual(lo,mid),0)
        self.assertEqual(residual(mid,hi),0)
        self.assertEqual(s.trigsimp(energy(lo,mid)+energy(mid,hi)-energy(lo,hi)),0)
        print("regional_energy_exact_residuals",0,0)

if __name__=="__main__":
    unittest.main()
