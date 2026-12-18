import ctypes
import os

import torch

_D = 64
_MIN_T = 256


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    name = os.environ.get("XPV4_LIB") or ("libxpv4.dll" if os.name == "nt" else "libxpv4.so")
    if os.name == "nt":
        # MinGW OpenMP runtime, needed by the .dll; PATH is not searched for deps.
        for d in (r"C:\ProgramData\mingw64\mingw64\bin",):
            if os.path.isdir(d):
                os.add_dll_directory(d)
    lib = ctypes.CDLL(os.path.join(here, name))
    F = ctypes.c_float
    FP = ctypes.POINTER(F)
    lib.xpv4_init.restype = ctypes.c_void_p
    lib.xpv4_init.argtypes = [FP, FP, ctypes.c_int, ctypes.c_int]
    lib.xpv4_query.argtypes = [ctypes.c_void_p, FP, F, FP, FP,
                              ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.xpv4_query_lnz.argtypes = [ctypes.c_void_p, FP, F, FP, FP,
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), FP]
    lib.xpv4_query_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, FP, F, FP, FP,
                                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.xpv4_destroy.argtypes = [ctypes.c_void_p]
    lib.xpv4_dim.restype = ctypes.c_int
    return lib


_lib = _load()
assert _lib.xpv4_dim() == _D, _lib.xpv4_dim()


def _fptr(t):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


def init(K, V, use_int4=False):
    """K, V: float32 tensors of shape (T, 64), T a positive multiple of 256."""
    if K.dtype != torch.float32 or V.dtype != torch.float32:
        raise TypeError("K and V must be float32")
    if K.dim() != 2 or K.shape != V.shape or K.shape[1] != _D:
        raise ValueError(f"K and V must both be (T, {_D})")
    T = K.shape[0]
    if T <= 0 or T % _MIN_T:
        raise ValueError("T must be a positive multiple of 256")
    K = K.contiguous()
    V = V.contiguous()
    h = _lib.xpv4_init(_fptr(K), _fptr(V), T, 1 if use_int4 else 0)
    if not h:
        raise RuntimeError("xpv4_init failed")
    return h


def query(h, q, delta_cut=5.0):
    """Returns (out[64], out_max, out_arg, chunks)."""
    if q.dtype != torch.float32 or q.numel() != _D:
        raise ValueError(f"q must be a float32 tensor of {_D} elements")
    q = q.contiguous()
    out = torch.empty(_D, dtype=torch.float32)
    mx = ctypes.c_float()
    arg = ctypes.c_int()
    ck = ctypes.c_int()
    _lib.xpv4_query(h, _fptr(q), ctypes.c_float(delta_cut), _fptr(out),
                    ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))
    return out, mx.value, arg.value, ck.value


def query_lnz(h, q, delta_cut=5.0):
    """Returns (out[64], out_max, out_arg, chunks, lnZ)."""
    if q.dtype != torch.float32 or q.numel() != _D:
        raise ValueError(f"q must be a float32 tensor of {_D} elements")
    q = q.contiguous()
    out = torch.empty(_D, dtype=torch.float32)
    mx = ctypes.c_float()
    arg = ctypes.c_int()
    ck = ctypes.c_int()
    lnz = ctypes.c_float()
    _lib.xpv4_query_lnz(h, _fptr(q), ctypes.c_float(delta_cut), _fptr(out),
                        ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck),
                        ctypes.byref(lnz))
    return out, mx.value, arg.value, ck.value, lnz.value


def destroy(h):
    if h:
        _lib.xpv4_destroy(h)


if __name__ == "__main__":
    torch.manual_seed(0)
    T, needle = 4096, 1234
    K = torch.randn(T, _D)
    V = torch.randn(T, _D)
    Q = torch.randn(_D)
    K[needle] = Q / Q.norm() * 20.0
    h = init(K, V)
    out, mx, arg, ck = query(h, Q)
    barg = int(torch.argmax(K @ Q).item())
    print(f"torch brute arg={barg} xpv4 arg={arg} ck={ck} -> {'MATCH' if barg == arg else 'MISMATCH'}")
    print("out finite:", bool(torch.isfinite(out).all()))
    destroy(h)
    assert barg == arg
    print("RESULT: PASS")
