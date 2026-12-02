"""Checkpointing, statistics, environment and reference data (atomic writes; completion markers; no double counting)."""
import hashlib, json, os, platform, sys, time, uuid
from fractions import Fraction
from math import gcd
from pathlib import Path
import numpy as np
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_bytes(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name + ".tmp" + uuid.uuid4().hex[:8])
    with open(t, "wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)
def atomic_json(p, obj): atomic_bytes(p, (json.dumps(obj, indent=1, default=float) + "\n").encode())
def save_unit(d, uid, arrays, meta):
    """npz first, then the json marker holding its hash: a unit is complete iff the marker exists and the hash matches."""
    import io
    buf = io.BytesIO(); np.savez(buf, **arrays); atomic_bytes(Path(d) / f"{uid}.npz", buf.getvalue())
    meta = dict(meta, npz_sha256=sha(Path(d) / f"{uid}.npz"), completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(Path(d) / f"{uid}.json", meta)
def load_unit(d, uid):
    m, z = Path(d) / f"{uid}.json", Path(d) / f"{uid}.npz"
    if not (m.exists() and z.exists()): return None
    meta = json.loads(m.read_text())
    if meta.get("npz_sha256") != sha(z): return None
    with np.load(z) as f: return meta, {k: f[k] for k in f.files}
def wmean(sums, n):
    """mean and s.e. of (1/N) sum w x from (sum wx, sum (wx)^2)."""
    m = sums[0] / n; return m, np.sqrt(np.maximum(sums[1] / n - m * m, 0) / n)
def choose_h(times, hmax=1.0):
    fr = [Fraction(t).limit_denominator(64) for t in times]; den = 1
    for f in fr: den = den * f.denominator // gcd(den, f.denominator)
    G = 0
    for f in fr: G = gcd(G, int(f * den))
    G = G / den; k = int(np.ceil(G / hmax - 1e-12)); return G / k
def peak_rss_mb():
    """Peak resident memory of this process in MB (Linux/macOS: ru_maxrss; Windows: PeakWorkingSetSize); None if unavailable.
    S20261116-05: the Windows branch now declares HANDLE/argument types (the untyped pseudo-handle failed on 64-bit Windows and returned 0)."""
    try:
        import resource; r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; return r / 1024 if sys.platform != "darwin" else r / 2**20
    except ImportError: pass
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure): _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32, ps = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype, k32.GetCurrentProcess.argtypes = wintypes.HANDLE, []
        ps.GetProcessMemoryInfo.restype, ps.GetProcessMemoryInfo.argtypes = wintypes.BOOL, [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        return c.PeakWorkingSetSize / 2**20 if ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
    except Exception: return None
def total_ram_gb():
    try:
        if sys.platform.startswith("win"):
            import ctypes
            class MS(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")]
            s = MS(); s.l = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return s.tp / 2**30
        return int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 2**20
    except Exception: return None
def environment():
    import importlib
    pk = {}
    for m in ("numpy", "scipy", "sympy", "matplotlib", "yaml", "h5py"):
        try: pk[m] = importlib.import_module(m).__version__
        except Exception as e: pk[m] = f"MISSING ({type(e).__name__})"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "ram_gb": total_ram_gb(), "packages": pk, "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
class TullyReference:
    """QCLE (07 coefficient propagation, h5) and projected PBME (11 json) at saved times."""
    def __init__(self, raw, P0):
        import h5py
        self.files = {"qcle": Path(raw) / f"07_coefficient_propagation_P{P0}.h5", "pbme": Path(raw) / f"11_pbme_projected_P{P0}.json"}
        with h5py.File(self.files["qcle"], "r") as f:
            self.qt = f["coef_t"][:]; self.q = {"p2": f["coef_populations"][:, 1], "re_c12": f["coef_coherence_re"][:], "im_c12": f["coef_coherence_im"][:],
                                                 "trace": f["coef_trace"][:], "meanP": f["coef_mean_P"][:], "quantum_p2": f["se_populations"][:, 1]}
        r = json.loads(self.files["pbme"].read_text()); r = r.get("results", r); self.pt = np.array(r["times"])
        cv, re, im = r["diabatic"]["cv"], r["coherence"]["re"], r["coherence"]["im"]
        self.p = {"p2": (np.array(cv["mean"])[:, 1], np.array(cv["sem"])[:, 1]), "re_c12": (np.array(re["mean"]), np.array(re["sem"])), "im_c12": (np.array(im["mean"]), np.array(im["sem"]))}
    def qcle(self, name, t):
        i = int(np.argmin(abs(self.qt - t)));  assert abs(self.qt[i] - t) < 1e-6, f"t={t} not a saved QCLE time"
        return float(self.q[name][i])
    def pbme(self, name, t):
        if name not in self.p: return None
        i = int(np.argmin(abs(self.pt - t))); assert abs(self.pt[i] - t) < 1e-6, f"t={t} not a saved PBME time"
        return float(self.p[name][0][i]), float(self.p[name][1][i])
