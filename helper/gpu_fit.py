"""Build native kernels on the host, use the installed NVIDIA driver on the worker."""
import ctypes as c
import os
from pathlib import Path

ptr, num = c.c_void_p, c.c_int


def checked(func, *args):
    rc = func(*args)
    if rc:
        raise RuntimeError(f"{func.__name__} returned {rc}")


def compile_kernel(libdir, target, dest):
    with os.add_dll_directory(str(libdir)):
        builtins = c.WinDLL(str(libdir / "nvrtc-builtins64_128.dll"))
        nv = c.WinDLL(str(libdir / "nvrtc64_120_0.dll"))
        src = Path(__file__).with_name("shop.cu").read_bytes()
        p = ptr()
        checked(nv.nvrtcCreateProgram, c.byref(p), src, b"shop.cu", 0, None, None)
        try:
            flags = (c.c_char_p * 1)(f"--gpu-architecture=sm_{target}".encode())
            rc = nv.nvrtcCompileProgram(p, 1, flags)
            size = c.c_size_t()
            if rc:
                checked(nv.nvrtcGetProgramLogSize, p, c.byref(size))
                buf = c.create_string_buffer(size.value)
                checked(nv.nvrtcGetProgramLog, p, buf)
                raise RuntimeError(buf.value.decode(errors="replace"))
            checked(nv.nvrtcGetCUBINSize, p, c.byref(size))
            buf = c.create_string_buffer(size.value)
            checked(nv.nvrtcGetCUBIN, p, buf)
            dest.write_bytes(buf.raw)
        finally:
            checked(nv.nvrtcDestroyProgram, c.byref(p))


def fit(z, weights, kernel_dir):
    import numpy as np
    cu = c.WinDLL("nvcuda.dll", winmode=0x800)
    checked(cu.cuInit, 0)
    dev, major, minor = num(), num(), num()
    checked(cu.cuDeviceGet, c.byref(dev), 0)
    checked(cu.cuDeviceComputeCapability, c.byref(major), c.byref(minor), dev)
    sm = f"{major.value}{minor.value}"
    binary = (kernel_dir / f"shop-{sm}.cubin").read_bytes()
    b, n = weights.shape
    d = z.shape[0] - 1
    if n != z.shape[1] or not 1 < d < 32 or not 0 < b < 2048 or not 0 < n < 100000:
        raise ValueError("Unexpected regression shape")
    z, weights = [np.ascontiguousarray(x, dtype=np.float32) for x in (z, weights)]
    out = np.empty((b, d), dtype=np.float32)
    context, mod, gram, solve = ptr(), ptr(), ptr(), ptr()
    checked(cu.cuCtxCreate_v2, c.byref(context), 0, dev)
    try:
        checked(cu.cuModuleLoadData, c.byref(mod), binary)
        checked(cu.cuModuleGetFunction, c.byref(gram), mod, b"gram")
        checked(cu.cuModuleGetFunction, c.byref(solve), mod, b"fit")

        def alloc(size, data=None):
            result = c.c_uint64()
            checked(cu.cuMemAlloc_v2, c.byref(result), c.c_size_t(size))
            if data is not None:
                checked(cu.cuMemcpyHtoD_v2, result, ptr(data.ctypes.data), c.c_size_t(size))
            return result

        def launch(f, x, y, threads, *args):
            params = (ptr * len(args))(*(c.addressof(k) for k in args))
            checked(cu.cuLaunchKernel, f, x, y, 1, threads, 1, 1, 0, None, params, None)
            checked(cu.cuCtxSynchronize)

        xx, ww = alloc(z.nbytes, z), alloc(weights.nbytes, weights)
        aa, oo = alloc(out.nbytes * (d + 1)), alloc(out.nbytes)
        launch(gram, d*(d+1), b, 128, xx, ww, aa, num(n), num(d))
        launch(solve, b, 1, 32, aa, oo, num(d))
        checked(cu.cuMemcpyDtoH_v2, ptr(out.ctypes.data), oo, c.c_size_t(out.nbytes))
        return out, "CUDA-sm" + sm
    finally:
        checked(cu.cuCtxDestroy_v2, context)
