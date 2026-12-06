"""Generic simultaneous moment diagonalization with adaptive spectral chart."""
import unittest
import numpy as np
from itertools import product
from scipy.optimize import linear_sum_assignment

def chart(data,n,B):
    B=np.array(B); G=np.array([[data(b-a) for b in B] for a in B]); G=(G+G.conj().T)/2
    e,V=np.linalg.eigh(G); w=e[-n:]; W=V[:,-n:]/np.sqrt(w)
    A=[W.conj().T@np.array([[data(b-a+k) for b in B] for a in B])@W for k in np.eye(3,dtype=int)]
    H=[X for a in A for X in [(a+a.conj().T)/2,(a-a.conj().T)/(2j)]]
    def get(c):
        Z=sum(x*y for x,y in zip(c,H)); z,Q=np.linalg.eigh(Z)
        return np.min(np.diff(z)),np.angle(np.array([np.diag(Q.conj().T@a@Q) for a in A]).T)
    fixed=get([1,.37,2,1.37,3,2.37])
    # A polynomial of degree <=5 has at most five roots unless identically zero.
    # Each distinct pair of complex 3-tuples forbids at most five real parameters.
    count=5*n*(n-1)//2+1
    candidates=[]
    for t in np.linspace(-1,1,count):
        c=t**np.arange(6);c/=np.linalg.norm(c)
        candidates.append(get(c))
    best=max(candidates,key=lambda z:z[0])
    return fixed,best

class SpectralAtlas(unittest.TestCase):
    def test_degenerate_diagonalization(self):
        for n in [3,5,8]:
            rng=np.random.default_rng(481+n)
            q=rng.uniform(-2,2,(n,3))
            q[0]=[np.arctan(.37)-.6,.2,-.4];q[1]=[np.arctan(.37)+.6,.2,-.4]
            B=list(product(range(2),repeat=3))
            def data(k):return np.sum(np.exp(1j*q@k))
            base_fixed,base_best=chart(data,n,B)
            # Redundant degree-three moment basis improves numerical representation.
            B=[k for k in product(range(4),repeat=3) if sum(k)<=3]
            fixed,best=chart(data,n,B)
            def error(x):
                d=np.linalg.norm(np.angle(np.exp(1j*(x[:,None,:]-q[None,:,:]))),axis=2)
                i,j=linear_sum_assignment(d);return max(d[i,j])
            err0,err=error(fixed[1]),error(best[1])
            print('SPECTRAL_ATLAS',n,'baseline_gap',base_fixed[0],'baseline_error',error(base_fixed[1]),'fixed_gap',fixed[0],'fixed_error',err0,'adaptive_gap',best[0],'adaptive_error',err,flush=True)
            self.assertLess(fixed[0],1e-10);self.assertGreater(best[0],1e-5);self.assertLess(err,1e-8)
    def test_unobservable_coincidence(self):
        q=np.array([[.2,.3,.4],[.2,.3,.4],[-.1,.5,.2]])
        B=np.array(list(product(range(2),repeat=3))); A=np.exp(1j*q@B.T)
        G=A.conj().T@A
        rank=np.linalg.matrix_rank(G,tol=1e-10)
        print('COINCIDENT_RANK',rank,'nominal_sources',len(q),flush=True)
        self.assertEqual(rank,2)
