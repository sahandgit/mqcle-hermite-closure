"""Native hardware detection and the worker plan.  No total runtime limit is imposed; memory use and CPU
oversubscription are capped (workers <= physical cores, 1 numerical thread per worker, RAM budget / unit size)."""
import math, os, sys
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
def _win_physical_cores():
    import ctypes
    from ctypes import wintypes
    class CACHE(ctypes.Structure): _fields_ = [("Level", ctypes.c_ubyte), ("Assoc", ctypes.c_ubyte), ("Line", wintypes.WORD), ("Size", wintypes.DWORD), ("Type", ctypes.c_int)]
    class U(ctypes.Union): _fields_ = [("Flags", ctypes.c_ubyte), ("Node", wintypes.DWORD), ("Cache", CACHE), ("Reserved", ctypes.c_ulonglong * 2)]
    class SLPI(ctypes.Structure): _fields_ = [("Mask", ctypes.c_size_t), ("Relationship", ctypes.c_int), ("u", U)]
    k32 = ctypes.windll.kernel32; n = wintypes.DWORD(0); k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
    buf = (SLPI * (n.value // ctypes.sizeof(SLPI)))()
    if not k32.GetLogicalProcessorInformation(buf, ctypes.byref(n)): return None
    return sum(1 for s in buf if s.Relationship == 0) or None          # RelationProcessorCore
def physical_cores():
    try:
        if sys.platform.startswith("win"): return _win_physical_cores()
        cores, phys = set(), "0"
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"): phys = line.split(":")[1].strip()
            elif line.startswith("core id"): cores.add((phys, line.split(":")[1].strip()))
        return len(cores) or None
    except Exception: return None
def usable_cpus():
    n = os.cpu_count() or 1
    try: n = len(os.sched_getaffinity(0))
    except Exception: pass
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max": n = min(n, max(1, int(int(q) // int(p))))
    except Exception: pass
    return n
def memory_gb():
    """(total, available) physical memory in GB, honouring a cgroup v2 limit on Linux."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            class MS(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")]
            s = MS(); s.l = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return s.tp / 2 ** 30, s.ap / 2 ** 30
        mi = {l.split(":")[0]: int(l.split()[1]) / 2 ** 20 for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}
        tot, av = mi["MemTotal"], mi.get("MemAvailable", mi["MemTotal"])
        try:
            lim = open("/sys/fs/cgroup/memory.max").read().strip()
            if lim != "max":
                lim = int(lim) / 2 ** 30; cur = int(open("/sys/fs/cgroup/memory.current").read()) / 2 ** 30; tot, av = min(tot, lim), min(av, lim - cur)
        except Exception: pass
        return tot, av
    except Exception: return None, None
def current_mem_mb():
    """Current memory of this process in MB: Linux VmRSS, Windows PrivateUsage (committed private bytes); None if unavailable."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes
            class PMCX(ctypes.Structure): _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
            k32, ps = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype, k32.GetCurrentProcess.argtypes = wintypes.HANDLE, []
            ps.GetProcessMemoryInfo.restype, ps.GetProcessMemoryInfo.argtypes = wintypes.BOOL, [wintypes.HANDLE, ctypes.POINTER(PMCX), wintypes.DWORD]
            c = PMCX(); c.cb = ctypes.sizeof(PMCX)
            return c.PrivateUsage / 2 ** 20 if ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
        return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 1024
    except Exception: return None
def detect():
    tot, av = memory_gb()
    return {"platform": sys.platform, "native_windows": sys.platform.startswith("win"), "logical_cpus": os.cpu_count(), "usable_cpus": usable_cpus(),
            "physical_cores": physical_cores(), "ram_total_gb": tot, "ram_available_gb": av}
def unit_ram_gb(n_steps, B, n_out, n_state=6, n_obs=5):
    """Conservative per-worker memory model (calibrated in S20261116-05 T-mem): baseline + stored forward states,
    midpoints and adjoint integrands, x2 safety."""
    return 0.25 + 2.0 * 8.0 * B * n_steps * (2 * n_state + n_obs + 2) / 2 ** 30
def plan(res_cfg, unit_gb, workers=None, max_ram_gb=None, reserve_ram_gb=None):
    hw = detect(); notes = []; cores = min(v for v in (hw["usable_cpus"], hw["physical_cores"] or hw["usable_cpus"]) if v)
    req = workers if workers else res_cfg.get("workers", "auto")
    w_cpu = cores if str(req) == "auto" else int(req)
    if w_cpu > cores: notes.append(f"requested {w_cpu} workers > {cores} usable physical cores: capped (no oversubscription)"); w_cpu = cores
    tot, av = hw["ram_total_gb"], hw["ram_available_gb"]; reserve = float(reserve_ram_gb if reserve_ram_gb is not None else res_cfg.get("reserve_ram_gb", 2.0))
    cap = max_ram_gb if max_ram_gb else res_cfg.get("max_ram_gb", "auto")
    if str(cap) == "auto": budget = min(0.5 * tot, av - reserve) if tot and av else 2.0
    else:
        budget = float(cap)
        if av and budget > av - reserve: notes.append(f"max_ram_gb {budget:.1f} exceeds available-reserve {av - reserve:.1f}: lowered"); budget = av - reserve
    k = max(1, int(math.floor(max(budget, unit_gb) / unit_gb)))
    if k < w_cpu: notes.append(f"memory budget {budget:.2f} GB holds {k} of the largest units (model {unit_gb:.2f} GB) at once; units are admitted by estimated memory "
                               f"(refined from measured peaks), so the budget is never exceeded; free RAM or lower --reserve-ram-gb (now {reserve:g} GB) to allow more")
    return {"hardware": hw, "workers": max(1, w_cpu), "memory_concurrency_largest_units": k, "threads_per_worker": 1, "ram_budget_gb": round(budget, 3), "reserve_ram_gb": reserve,
            "unit_ram_gb_max": round(unit_gb, 3), "low_priority": bool(res_cfg.get("low_priority", True)), "notes": notes}
