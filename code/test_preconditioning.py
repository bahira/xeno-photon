#!/usr/bin/env python3
"""Synthetic check for diagonal preconditioning; uses only ctypes/stdlib.

Build: gcc -O3 -march=native -fopenmp -fPIC -shared code/libxpv4.c -o /tmp/libxpv4.so -lm
Run: OMP_NUM_THREADS=2 python3 code/test_preconditioning.py /tmp/libxpv4.so
The preconditioner is experimental, not a guaranteed accuracy improvement.
"""
import ctypes as c
import math
import random
import sys

D, T = 64, 512
F = c.c_float
FP = c.POINTER(F)
lib = c.CDLL(sys.argv[1] if len(sys.argv) > 1 else '/tmp/libxpv4.so')
lib.xpv4_init.argtypes = [FP, FP, c.c_int, c.c_int]; lib.xpv4_init.restype = c.c_void_p
lib.xpv4_query.argtypes = [c.c_void_p, FP, F, FP, FP, c.POINTER(c.c_int), c.POINTER(c.c_int)]
lib.xpv4_destroy.argtypes = [c.c_void_p]

def vec(x): return (F * len(x))(*x)
def decode(K, V, Q, mode):
    h = lib.xpv4_init(K, V, T, mode)
    if not h: raise RuntimeError('init failed')
    try:
        o = (F * D)(); m = F(); a = c.c_int(); n = c.c_int()
        lib.xpv4_query(h, Q, F(5), o, c.byref(m), c.byref(a), c.byref(n))
        return list(o), n.value
    finally: lib.xpv4_destroy(h)
def ref(K, V, Q):
    s = [sum(K[t*D+d]*Q[d] for d in range(D))/8 for t in range(T)]
    mx = max(s); w = [math.exp(x-mx) for x in s]; z = sum(w)
    return [sum(w[t]*V[t*D+d] for t in range(T))/z for d in range(D)]
def rel(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))) / max(math.sqrt(sum(x*x for x in a)), 1e-30)
for seed in (2, 7, 19):
    rng = random.Random(seed)
    K = vec([rng.gauss(0, 1) * (10 if d == 0 else 1) for t in range(T) for d in range(D)])
    V = vec([rng.gauss(0, 1) * (10 if d == 1 else 1) for t in range(T) for d in range(D)])
    Q = vec([rng.gauss(0, 1) * (0.1 if d == 0 else 1) for d in range(D)])
    ks = [max(max(abs(K[t*D+d]) for t in range(T)), 1e-12) for d in range(D)]
    vs = [max(max(abs(V[t*D+d]) for t in range(T)), 1e-12) for d in range(D)]
    Kp = vec([K[t*D+d]/ks[d] for t in range(T) for d in range(D)])
    Vp = vec([V[t*D+d]/vs[d] for t in range(T) for d in range(D)])
    Qp = vec([Q[d]*ks[d] for d in range(D)])
    r = ref(K,V,Q); transformed = [x*s for x,s in zip(ref(Kp,Vp,Qp),vs)]
    invariant = rel(r,transformed)
    assert invariant < 1e-5, invariant
    for mode in (0,1):
        raw, n = decode(K,V,Q,mode); norm, nn = decode(Kp,Vp,Qp,mode)
        norm = [x*s for x,s in zip(norm,vs)]
        print(f'seed={seed} int{4 if mode else 8} invariant={invariant:.3g} raw_rel={rel(r,raw):.5f} scaled_rel={rel(r,norm):.5f} chunks={n}/{nn}', flush=True)
print('PASS: algebraic equivalence checked within tolerance; no improvement guarantee')
