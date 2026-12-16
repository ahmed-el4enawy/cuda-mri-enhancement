"""
gpu_backend.py - thin host-side CUDA driver layer (Team 12).

All image processing on the GPU is done by OUR OWN CUDA C kernels in
kernels/*.cu. This module only provides the host-side plumbing every CUDA
program needs: compile kernels, allocate device memory, copy host<->device,
launch a kernel with an explicit grid/block/shared-memory configuration,
and time work with CUDA events.

Two interchangeable drivers implement the same small interface:

  * PyCudaBackend - PyCUDA + NVCC  (primary; used on Google Colab, as
                    suggested by the course statement)
  * CupyBackend   - CuPy RawModule + NVRTC, used ONLY as a driver API
                    (compile/launch/memcpy/events). No CuPy array maths is
                    used for the algorithms. This lets the very same .cu
                    kernels run on machines without the CUDA toolkit/nvcc.

get_backend() picks PyCUDA when it is importable and falls back to CuPy.
Set the environment variable MRI_CUDA_BACKEND=pycuda|cupy to force one.
"""

import os
import platform
import subprocess

import numpy as np

KERNEL_FILES = ("histogram", "equalization", "gaussian", "sobel")
KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels") \
    if "__file__" in globals() else "cuda_kernels"


def load_kernel_source(name, kernel_dir=None):
    """Read kernels/<name>.cu and return the CUDA C source text."""
    path = os.path.join(kernel_dir or KERNEL_DIR, f"{name}.cu")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _nvcc_version():
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=30)
        lines = [l for l in out.stdout.splitlines() if "release" in l]
        return lines[0].strip() if lines else None
    except Exception:
        return None


def _cpu_name():
    """Best-effort CPU model string (used in the benchmark metadata)."""
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=30)
            if out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


class KernelHandle:
    """A compiled kernel plus its resource usage (registers, static smem)."""

    def __init__(self, name, fn, attributes):
        self.name = name
        self.fn = fn
        self.attributes = attributes  # dict: num_regs, shared_size_bytes, ...


# =============================================================================
# PyCUDA driver (primary - Google Colab)
# =============================================================================
class PyCudaBackend:
    name = "pycuda"

    def __init__(self):
        import pycuda.autoinit  # noqa: F401  (creates a context on GPU 0)
        import pycuda.driver as cuda
        from pycuda.compiler import SourceModule
        self.cuda = cuda
        self._SourceModule = SourceModule
        self.device = cuda.Context.get_device()

    # ---- compilation -------------------------------------------------------
    def compile(self, source):
        # no_extern_c=True: our kernels already declare extern "C".
        # -O3 is nvcc's default for device code; no fast-math, so arithmetic
        # stays IEEE-exact and matches the CPU reference.
        return self._SourceModule(source, no_extern_c=True, options=["-O3"])

    def _fn_attr(self, fn, enum_name, prop_name):
        """Read a function attribute via the driver enum (portable across PyCUDA
        versions), falling back to the Python property, then to 0."""
        try:
            return int(fn.get_attribute(getattr(self.cuda.function_attribute, enum_name)))
        except Exception:
            try:
                return int(getattr(fn, prop_name))
            except Exception:
                return 0

    def get_kernel(self, module, name):
        fn = module.get_function(name)
        attrs = {
            "num_regs": self._fn_attr(fn, "NUM_REGS", "num_regs"),
            "shared_size_bytes": self._fn_attr(fn, "SHARED_SIZE_BYTES", "shared_size_bytes"),
            "local_size_bytes": self._fn_attr(fn, "LOCAL_SIZE_BYTES", "local_size_bytes"),
            "max_threads_per_block": self._fn_attr(fn, "MAX_THREADS_PER_BLOCK",
                                                   "max_threads_per_block"),
        }
        return KernelHandle(name, fn, attrs)

    # ---- memory ------------------------------------------------------------
    def empty(self, shape, dtype):
        import pycuda.gpuarray as gpuarray
        return gpuarray.empty(shape, dtype=dtype)

    def to_device(self, host):
        import pycuda.gpuarray as gpuarray
        return gpuarray.to_gpu(np.ascontiguousarray(host))

    def copy_htod(self, dev, host):
        self.cuda.memcpy_htod(dev.gpudata, np.ascontiguousarray(host))

    def copy_dtoh(self, host, dev):
        self.cuda.memcpy_dtoh(host, dev.gpudata)
        return host

    def to_host(self, dev):
        return dev.get()

    def memset_zero(self, dev):
        self.cuda.memset_d8(dev.gpudata, 0, dev.nbytes)

    def pinned_empty(self, shape, dtype):
        return self.cuda.pagelocked_empty(shape, dtype)

    # ---- execution ---------------------------------------------------------
    @staticmethod
    def _arg(a):
        return a.gpudata if hasattr(a, "gpudata") else a

    def launch(self, kernel, grid, block, args, shared_mem=0):
        grid = tuple(int(g) for g in grid) + (1,) * (2 - len(grid))     # (gx, gy)
        block = tuple(int(b) for b in block) + (1,) * (3 - len(block))  # (bx, by, bz)
        kernel.fn(*[self._arg(a) for a in args], grid=grid, block=block,
                  shared=int(shared_mem))

    def synchronize(self):
        self.cuda.Context.synchronize()

    def event(self):
        return self.cuda.Event()

    @staticmethod
    def record(ev):
        ev.record()

    @staticmethod
    def elapsed_ms(start, end):
        end.synchronize()
        return start.time_till(end)

    # ---- information -------------------------------------------------------
    def device_info(self):
        cuda = self.cuda
        d = self.device
        a = d.get_attributes()
        A = cuda.device_attribute

        def attr(name, default=0):
            """Device attribute by enum name; `default` if this PyCUDA/CUDA lacks it."""
            enum = getattr(A, name, None)
            return a.get(enum, default) if enum is not None else default
        cc = d.compute_capability()
        drv = cuda.get_driver_version()
        info = {
            "backend": "PyCUDA + NVCC",
            "gpu_name": d.name(),
            "compute_capability": f"{cc[0]}.{cc[1]}",
            "total_memory_gb": round(d.total_memory() / 1024 ** 3, 2),
            "multiprocessors": attr("MULTIPROCESSOR_COUNT"),
            "warp_size": attr("WARP_SIZE", 32),
            "max_threads_per_block": attr("MAX_THREADS_PER_BLOCK"),
            "max_threads_per_sm": attr("MAX_THREADS_PER_MULTIPROCESSOR"),
            "max_shared_mem_per_block_kb": attr("MAX_SHARED_MEMORY_PER_BLOCK") / 1024,
            "max_shared_mem_per_sm_kb": attr("MAX_SHARED_MEMORY_PER_MULTIPROCESSOR") / 1024,
            "registers_per_sm": attr("MAX_REGISTERS_PER_MULTIPROCESSOR"),
            "max_blocks_per_sm": attr("MAX_BLOCKS_PER_MULTIPROCESSOR"),
            "clock_mhz": attr("CLOCK_RATE") / 1000,
            "memory_clock_mhz": attr("MEMORY_CLOCK_RATE") / 1000,
            "memory_bus_width_bits": attr("GLOBAL_MEMORY_BUS_WIDTH"),
            "l2_cache_kb": attr("L2_CACHE_SIZE") / 1024,
            "driver_cuda_version": f"{drv // 1000}.{(drv % 1000) // 10}",
            "toolkit_cuda_version": ".".join(str(v) for v in cuda.get_version()),
            "compiler": _nvcc_version() or "nvcc (version unavailable)",
        }
        return _finish_info(info)


# =============================================================================
# CuPy driver (fallback - same kernels compiled with NVRTC)
# =============================================================================
class CupyBackend:
    name = "cupy"

    def __init__(self):
        import cupy as cp
        self.cp = cp
        cp.cuda.Device(0).use()

    def compile(self, source):
        # NVRTC compiles the identical CUDA C source at run time.
        return self.cp.RawModule(code=source, backend="nvrtc")

    def get_kernel(self, module, name):
        fn = module.get_function(name)
        raw = fn.attributes if hasattr(fn, "attributes") else {}
        attrs = {
            "num_regs": raw.get("num_regs"),
            "shared_size_bytes": raw.get("shared_size_bytes"),
            "local_size_bytes": raw.get("local_size_bytes"),
            "max_threads_per_block": raw.get("max_threads_per_block"),
        }
        return KernelHandle(name, fn, attrs)

    def empty(self, shape, dtype):
        return self.cp.empty(shape, dtype=dtype)

    def to_device(self, host):
        return self.cp.asarray(np.ascontiguousarray(host))

    def copy_htod(self, dev, host):
        dev.set(np.ascontiguousarray(host))

    def copy_dtoh(self, host, dev):
        dev.get(out=host)
        return host

    def to_host(self, dev):
        return dev.get()

    def memset_zero(self, dev):
        dev.data.memset_async(0, dev.nbytes)

    def pinned_empty(self, shape, dtype):
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        mem = self.cp.cuda.alloc_pinned_memory(n)
        return np.frombuffer(mem, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    def launch(self, kernel, grid, block, args, shared_mem=0):
        grid = tuple(int(g) for g in grid) + (1,) * (3 - len(grid))
        block = tuple(int(b) for b in block) + (1,) * (3 - len(block))
        kernel.fn(grid, block, tuple(args), shared_mem=int(shared_mem))

    def synchronize(self):
        self.cp.cuda.Device().synchronize()

    def event(self):
        return self.cp.cuda.Event()

    @staticmethod
    def record(ev):
        ev.record()

    def elapsed_ms(self, start, end):
        end.synchronize()
        return self.cp.cuda.get_elapsed_time(start, end)

    def device_info(self):
        cp = self.cp
        rt = cp.cuda.runtime
        p = rt.getDeviceProperties(0)
        name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
        drv, rtv = rt.driverGetVersion(), rt.runtimeGetVersion()
        nv = cp.cuda.nvrtc.getVersion()
        info = {
            "backend": "CuPy RawModule + NVRTC (driver API only)",
            "gpu_name": name,
            "compute_capability": f"{p['major']}.{p['minor']}",
            "total_memory_gb": round(p["totalGlobalMem"] / 1024 ** 3, 2),
            "multiprocessors": p["multiProcessorCount"],
            "warp_size": p["warpSize"],
            "max_threads_per_block": p["maxThreadsPerBlock"],
            "max_threads_per_sm": p["maxThreadsPerMultiProcessor"],
            "max_shared_mem_per_block_kb": p["sharedMemPerBlock"] / 1024,
            "max_shared_mem_per_sm_kb": p.get("sharedMemPerMultiprocessor", 0) / 1024,
            "registers_per_sm": p.get("regsPerMultiprocessor", 0),
            "max_blocks_per_sm": p.get("maxBlocksPerMultiProcessor", 0),
            "clock_mhz": p["clockRate"] / 1000,
            "memory_clock_mhz": p["memoryClockRate"] / 1000,
            "memory_bus_width_bits": p["memoryBusWidth"],
            "l2_cache_kb": p["l2CacheSize"] / 1024,
            "driver_cuda_version": f"{drv // 1000}.{(drv % 1000) // 10}",
            "toolkit_cuda_version": f"{rtv // 1000}.{(rtv % 1000) // 10} (CuPy runtime)",
            "compiler": f"NVRTC {nv[0]}.{nv[1]}",
        }
        return _finish_info(info)


def _finish_info(info):
    """Add derived quantities and host information."""
    # Peak DRAM bandwidth = 2 (DDR) * memory clock * bus width / 8.
    # (For GDDR6/6X the reported clock already accounts for the data rate
    #  multiplier used by this formula; treat the value as a nominal peak.)
    if info.get("memory_clock_mhz") and info.get("memory_bus_width_bits"):
        info["peak_bandwidth_gbs"] = round(
            2 * info["memory_clock_mhz"] * 1e6 * info["memory_bus_width_bits"] / 8 / 1e9, 1)
    info["cpu_name"] = _cpu_name()
    info["cpu_logical_cores"] = os.cpu_count()
    info["os"] = f"{platform.system()} {platform.release()}"
    info["python"] = platform.python_version()
    return info


_BACKEND = None

_SELF_TEST_SRC = r'''
extern "C" __global__ void add_one(int* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += 1;
}
'''


def _self_test(be):
    """Compile and run a 3-line kernel so a broken toolchain is detected
    immediately (and the next backend can be tried) instead of mid-notebook."""
    k = be.get_kernel(be.compile(_SELF_TEST_SRC), "add_one")
    host = np.arange(100, dtype=np.int32)
    dev = be.to_device(host)
    be.launch(k, (1,), (128,), (dev, np.int32(100)))
    if not np.array_equal(be.to_host(dev), host + 1):
        raise RuntimeError("self-test kernel produced wrong results")


def get_backend(preferred=None):
    """Return a (cached) backend instance. PyCUDA first, then CuPy."""
    global _BACKEND
    if _BACKEND is not None and preferred in (None, _BACKEND.name):
        return _BACKEND
    preferred = preferred or os.environ.get("MRI_CUDA_BACKEND")
    order = [preferred] if preferred else ["pycuda", "cupy"]
    errors = []
    for name in order:
        try:
            be = PyCudaBackend() if name == "pycuda" else CupyBackend()
            _self_test(be)              # compile + run a trivial kernel
            _BACKEND = be
            return _BACKEND
        except Exception as exc:  # ImportError, no GPU, no nvcc, ...
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No usable CUDA backend found.\n  " + "\n  ".join(errors) +
                       "\nOn Google Colab choose Runtime > Change runtime type > GPU, "
                       "then run the installation cell.")


# =============================================================================
# Theoretical occupancy (simplified CUDA occupancy calculator)
# =============================================================================
def theoretical_occupancy(info, threads_per_block, regs_per_thread, smem_per_block):
    """Fraction of the SM's maximum resident warps that can be active.

    Limits considered: max threads/SM, max blocks/SM, registers/SM (allocated
    per warp in units of 256), shared memory/SM. This is the same reasoning as
    NVIDIA's occupancy calculator, slightly simplified (ignores the per-block
    shared-memory reservation of recent GPUs)."""
    warp = info["warp_size"]
    max_warps = info["max_threads_per_sm"] // warp
    warps_per_block = -(-threads_per_block // warp)
    limits = {"threads": info["max_threads_per_sm"] // (warps_per_block * warp)}
    if info.get("max_blocks_per_sm"):
        limits["blocks"] = info["max_blocks_per_sm"]
    if regs_per_thread and info.get("registers_per_sm"):
        regs_per_warp = -(-(regs_per_thread * warp) // 256) * 256
        limits["registers"] = info["registers_per_sm"] // (regs_per_warp * warps_per_block)
    if smem_per_block and info.get("max_shared_mem_per_sm_kb"):
        limits["shared_memory"] = int(info["max_shared_mem_per_sm_kb"] * 1024 // smem_per_block)
    blocks = max(0, min(limits.values()))
    limiter = min(limits, key=limits.get)
    return min(1.0, blocks * warps_per_block / max_warps), blocks, limiter
