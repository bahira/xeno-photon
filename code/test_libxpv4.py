#!/usr/bin/env python3
"""ctypes client for libxpv4: build a small KV set, query it, and compare the
argmax against a brute-force dot product in Python."""
import ctypes, math, os, sys

here = os.path.dirname(os.path.abspath(__file__))
name = "libxpv4.dll" if os.name == "nt" else "libxpv4.so"
if os.name == "nt":
    # MinGW OpenMP runtime, needed by the .dll; PATH is not searched for deps.
    for d in (r"C:\ProgramData\mingw64\mingw64\bin",):
        if os.path.isdir(d):
            os.add_dll_directory(d)
lib = ctypes.CDLL(os.path.join(here, name))

D, T = 64, 4096
F = ctypes.c_float
FP = ctypes.POINTER(F)

lib.xpv4_init.restype = ctypes.c_void_p
lib.xpv4_init.argtypes = [FP, FP, ctypes.c_int, ctypes.c_int]
lib.xpv4_query.argtypes = [ctypes.c_void_p, FP, F, FP, FP, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.xpv4_query_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, FP, F, FP, FP, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.xpv4_destroy.argtypes = [ctypes.c_void_p]
lib.xpv4_dim.restype = ctypes.c_int

assert lib.xpv4_dim() == D, lib.xpv4_dim()

s = 12345
def rnd():
    global s
    s = (s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    return (s >> 11) / float(1 << 53)
def nr():
    u1 = max(rnd(), 1e-7); u2 = rnd()
    return math.sqrt(-2 * math.log(u1)) * math.cos(6.283185307 * u2)

Kf = [nr() for _ in range(T * D)]
Vf = [nr() for _ in range(T * D)]
Q = [nr() for _ in range(D)]
needle = 1234
qn = math.sqrt(sum(x * x for x in Q)) or 1.0
for d in range(D):
    Kf[needle * D + d] = Q[d] / qn * 20.0

K = (F * (T * D))(*Kf)
V = (F * (T * D))(*Vf)
h = lib.xpv4_init(K, V, T, 0)
assert h, "xpv4_init returned NULL"

qa = (F * D)(*Q)
out = (F * D)(); mx = F(); arg = ctypes.c_int(); ck = ctypes.c_int()
lib.xpv4_query(h, qa, 5.0, out, ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))

best, bi = -1e30, 0
for t in range(T):
    sc = sum(Q[d] * Kf[t * D + d] for d in range(D))
    if sc > best: best, bi = sc, t
print(f"single: brute={bi} xpv4={arg.value} ck={ck.value} -> {'MATCH' if bi == arg.value else 'MISMATCH'}")

B = 4
Qs = (F * (B * D))(*(Q * B))
ob = (F * (B * D))(); mb = (F * B)(); ab = (ctypes.c_int * B)(); ckb = ctypes.c_int()
lib.xpv4_query_batch(h, B, Qs, 5.0, ob, mb, ab, ctypes.byref(ckb))
batch_ok = all(ab[b] == arg.value for b in range(B))
print(f"batch B={B}: args={list(ab)} ck={ckb.value} -> {'CONSISTENT' if batch_ok else 'INCONSISTENT'}")

lib.xpv4_destroy(h)
ok = (bi == arg.value) and batch_ok
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
