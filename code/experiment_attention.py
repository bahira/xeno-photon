#!/usr/bin/env python3
"""Compare XPv4 to unquantized scaled dot-product attention, on synthetic data.

Build: gcc -O3 -march=native -fopenmp -fPIC -shared code/libxpv4.c -o /tmp/libxpv4.so -lm
Run:   OMP_NUM_THREADS=2 python3 code/experiment_attention.py /tmp/libxpv4.so
This is NOT a Qwen test. Reference arithmetic uses Python double precision on
float32 inputs; XPv4 uses quantization and hierarchical approximation.
"""
import ctypes as c
import math
import random
import sys

D = 64
T = 4096
F = c.c_float
FP = c.POINTER(F)
lib = c.CDLL(sys.argv[1] if len(sys.argv) > 1 else '/tmp/libxpv4.so')
lib.xpv4_init.argtypes = [FP, FP, c.c_int, c.c_int]
lib.xpv4_init.restype = c.c_void_p
lib.xpv4_query.argtypes = [c.c_void_p, FP, F, FP, FP, c.POINTER(c.c_int), c.POINTER(c.c_int)]
lib.xpv4_destroy.argtypes = [c.c_void_p]


def reference(K, V, q):
    scores = [sum(q[j] * K[i * D + j] for j in range(D)) / 8 for i in range(T)]
    maximum = max(scores)
    weights = [math.exp(s - maximum) for s in scores]
    z = sum(weights)
    out = [sum(weights[i] * V[i * D + j] for i in range(T)) / z for j in range(D)]
    return out, scores.index(maximum)


def compare(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b))) / max(na, 1e-30), dot / max(na*nb, 1e-30)


print('Synthetic attention: T=4096, D=64; FP32 inputs, double-precision reference')
print('seed q_scale mode cutoff arg_ref arg_xp chunks/256 relative_L2 cosine')
for seed in (11, 29, 47):
    rng = random.Random(seed)
    K = (F * (T * D))(*(rng.gauss(0, 1) for _ in range(T * D)))
    V = (F * (T * D))(*(rng.gauss(0, 1) for _ in range(T * D)))
    q0 = [rng.gauss(0, 1) for _ in range(D)]
    for scale in (1.0, 4.0):
        q = (F * D)(*(x * scale for x in q0))
        ref, arg_ref = reference(K, V, q)
        for use_int4 in (0, 1):
            h = lib.xpv4_init(K, V, T, use_int4)
            if not h:
                raise RuntimeError('xpv4_init failed')
            try:
                for cutoff in (5.0, 20.0):
                    out = (F * D)(); mx = F(); arg = c.c_int(); chunks = c.c_int()
                    lib.xpv4_query(h, q, cutoff, out, c.byref(mx), c.byref(arg), c.byref(chunks))
                    rel, cosine = compare(ref, out)
                    print(f'{seed:4d} {scale:7.1f} {"int4" if use_int4 else "int8":>4} {cutoff:6.1f} {arg_ref:7d} {arg.value:6d} {chunks.value:3d}/256 {rel:11.6f} {cosine:8.5f}', flush=True)
            finally:
                lib.xpv4_destroy(h)
