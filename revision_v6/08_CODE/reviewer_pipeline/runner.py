"""Resumable parallel execution of registered work units (spawn processes, 1 numerical thread each).
A unit is complete iff util.load_unit validates its marker and npz hash.  Corrupt units and stale temporary files
are moved to <units>/_quarantine (never deleted).  Ctrl+C terminates the workers (completed units are kept);
a file STOP in the stage directory finishes running units and stops gracefully.  No total runtime limit unless
max_seconds > 0 (used only for the VM tests)."""
import concurrent.futures as cf, importlib, json, multiprocessing as mp, os, shutil, signal, sys, time, traceback
from pathlib import Path
from .resources import THREAD_VARS, memory_gb
from .util import load_unit, atomic_json
class Interrupted(Exception): pass
def _init(low_priority):
    signal.signal(signal.SIGINT, signal.SIG_IGN)          # the parent handles Ctrl+C and terminates workers
    if low_priority:
        try:
            if sys.platform.startswith("win"):
                import ctypes
                from ctypes import wintypes
                k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype, k.GetCurrentProcess.argtypes = wintypes.HANDLE, []
                k.SetPriorityClass.restype, k.SetPriorityClass.argtypes = wintypes.BOOL, [wintypes.HANDLE, wintypes.DWORD]
                k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)                                        # BELOW_NORMAL
            else: os.nice(5)
        except Exception: pass
def _call(fn_path, u, out):
    try:
        mod, fn = fn_path.rsplit(".", 1); return getattr(importlib.import_module(mod), fn)(u, out)
    except Exception:
        return {"uid": u["uid"], "status": "error", "traceback": traceback.format_exc(limit=6)}
def quarantine(units_dir, uid=None, older_than_s=3600.0):
    """Move a corrupt unit (marker without matching npz) or stale *.tmp* files to _quarantine; returns moved names."""
    d = Path(units_dir); q = d / "_quarantine"; moved = []; ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    cands = [d / f"{uid}.json", d / f"{uid}.npz"] if uid else [p for p in d.glob("*.tmp*") if time.time() - p.stat().st_mtime > older_than_s]
    for p in cands:
        if p.exists():
            q.mkdir(exist_ok=True); dst = q / f"{p.name}.{ts}"; shutil.move(str(p), str(dst)); moved.append(dst.name)
    return moved
def pending(units, units_dir, log):
    d = Path(units_dir); d.mkdir(parents=True, exist_ok=True); todo = []
    for p in quarantine(d): log(f"  moved stale temporary file to _quarantine: {p}")
    for u in units:
        if load_unit(d, u["uid"]) is not None: continue
        if (d / f"{u['uid']}.json").exists():
            log(f"  unit {u['uid']}: marker present but npz missing or hash mismatch -> quarantined, will recompute: {quarantine(d, u['uid'])}")
        todo.append(u)
    return todo
def _alive(pid):
    """True if a process with this pid exists on this machine (Windows: OpenProcess/WaitForSingleObject; never os.kill)."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32"); k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.WaitForSingleObject.restype, k.WaitForSingleObject.argtypes = wintypes.DWORD, [wintypes.HANDLE, wintypes.DWORD]
            k.CloseHandle.argtypes = [wintypes.HANDLE]; h = k.OpenProcess(0x00100000, False, int(pid))
            if not h: return False
            r = k.WaitForSingleObject(h, 0); k.CloseHandle(h); return r == 0x102
        os.kill(int(pid), 0); return True
    except PermissionError: return True
    except Exception: return False
class Lock:
    """Refuses a second concurrent run on the same stage directory.  A lock is stale (taken over, with a log line) if its
    heartbeat is older than 2 min or, on the same host, its process no longer exists (e.g. after a crash or power loss)."""
    def __init__(self, d, log=print): self.p, self.log = Path(d) / ".run_lock.json", log
    def acquire(self):
        import platform
        if self.p.exists():
            try: L = json.loads(self.p.read_text())
            except Exception: L = {}
            age = time.time() - self.p.stat().st_mtime; same = L.get("host") == platform.node()
            if age < 120 and (not same or _alive(L.get("pid", -1))) and L.get("pid") != os.getpid():
                raise RuntimeError(f"another pipeline run appears active ({self.p}: host {L.get('host')}, pid {L.get('pid')}, heartbeat {age:.0f} s ago); "
                                   "wait for it, or delete the file if no run is active")
            self.log(f"  stale run lock taken over (host {L.get('host')}, pid {L.get('pid')}, heartbeat {age:.0f} s ago)")
        self.beat()
    def beat(self):
        import platform; atomic_json(self.p, {"pid": os.getpid(), "host": platform.node(), "utc": time.time()})
    def release(self):
        try: self.p.unlink()
        except Exception:
            try: shutil.move(str(self.p), str(self.p.with_name(".run_lock.released")))
            except Exception: pass
def execute(units, units_dir, fn_path, workers, log, est=None, max_seconds=0.0, t_start=None, stop_file=None, low_priority=True, failures=None, on_done=None, mem=None, mem_budget=None, reserve=None):
    """Run every incomplete unit (longest first).  Returns {'done','failed','skipped_budget','stopped'}; raises Interrupted on Ctrl+C.
    Memory: a unit starts only if the estimated memory of the running units plus its own stays within mem_budget (GB); the
    estimate is the planning model mem(u), replaced by 1.3 x the largest measured peak of its unit class once one exists (Python >= 3.11:
    one fresh process per unit, so peaks are per unit; older Pythons reuse workers, whose cumulative peaks only overestimate).  A unit
    also waits while free physical RAM minus its estimate would fall below `reserve`.  A unit larger than the budget runs alone."""
    est = est or (lambda u: 1.0); t_start = t_start or time.time(); d = Path(units_dir); lock = Lock(d, log); lock.acquire()
    for k in THREAD_VARS: os.environ[k] = "1"                       # inherited by spawned workers
    todo = sorted(pending(units, d, log), key=est, reverse=True); res = {"done": [], "failed": [], "skipped_budget": [], "stopped": False}
    log(f"  {len(units)} registered units, {len(units) - len(todo)} complete, {len(todo)} to run on {workers} worker(s); estimated {sum(map(est, todo)) / 3600:.2f} CPU-h")
    if not todo: lock.release(); return res
    ctx = mp.get_context("spawn"); crashes = 0; run = {}; last_beat = time.time(); waiting = False; peaks = {}
    cls = lambda u: (u.get("P0"), u.get("kind"), u.get("B"), len(u.get("times", ())), max(u.get("times", (0,))))
    def memf(u):
        m = float(mem(u)) if mem else 0.0; pk = peaks.get(cls(u)); return 1.3 * pk / 1024 if pk else m
    recycle = sys.version_info >= (3, 11)      # a fresh worker process per unit: bounded memory, exact per-unit peaks
    def new_pool(): return cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init, initargs=(low_priority,), **({"max_tasks_per_child": 1} if recycle else {}))
    ex = new_pool()
    try:
        while todo or run:
            if time.time() - last_beat > 20: lock.beat(); last_beat = time.time()
            stop = bool(stop_file and Path(stop_file).exists())
            if stop and not res["stopped"]: log(f"  STOP file found ({stop_file}): finishing {len(run)} running unit(s), not starting new ones"); res["stopped"] = True
            while todo and len(run) < workers and not stop:
                used = sum(memf(x) for x, _ in run.values())
                i = next((j for j, x in enumerate(todo) if not mem_budget or not run or used + memf(x) <= mem_budget), None); why = f"estimated {used:.2f} of {mem_budget or 0:.2f} GB budget"
                if i is not None and run and reserve is not None:
                    av = memory_gb()[1]
                    if av is not None and av - memf(todo[i]) < reserve: i = None; why = f"free RAM {av:.2f} GB - next unit would leave < {reserve:g} GB"
                if i is None:
                    if not waiting: log(f"  memory: {len(run)} unit(s) running ({why}); next unit waits"); waiting = True
                    break
                waiting = False; u = todo.pop(i)
                if max_seconds and time.time() - t_start + est(u) > max_seconds: res["skipped_budget"].append(u["uid"]); continue
                if mem_budget and not run and memf(u) > mem_budget: log(f"  unit {u['uid']} (estimated {memf(u):.2f} GB) exceeds the memory budget {mem_budget:.2f} GB: running it alone")
                run[ex.submit(_call, fn_path, u, str(d))] = (u, time.time())
            if not run: break
            fin, _ = cf.wait(list(run), timeout=1.0, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                u, ts = run.pop(f)
                try: r = f.result()
                except cf.BrokenExecutor as e: r = {"uid": u["uid"], "status": "error", "traceback": f"worker process died ({e!r}); possible memory exhaustion"}
                if r.get("status") in ("done", "nonfinite"):
                    res["done"].append(u["uid"]); pk = r.get("peak_rss_mb")
                    if pk and pk > 1: peaks[cls(u)] = max(peaks.get(cls(u), 0.0), float(pk))
                    if on_done: on_done(u, r)
                    log(f"  unit {u['uid']} {r['status']} in {r.get('seconds', time.time() - ts):.1f} s (peak RSS {r.get('peak_rss_mb') or 0:.0f} MB)")
                else:
                    res["failed"].append(u["uid"]); log(f"  unit {u['uid']} FAILED: {r.get('traceback', r)}")
                    if failures:
                        with open(failures, "a", encoding="utf-8") as fh: fh.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r}) + "\n")
                    if "worker process died" in r.get("traceback", ""):
                        crashes += 1; ex.shutdown(wait=False, cancel_futures=True)
                        for f2, (u2, _) in list(run.items()): todo.insert(0, u2); run.pop(f2)
                        if crashes >= 3: raise RuntimeError("worker processes died 3 times; reduce --workers or --max-ram-gb")
                        ex = new_pool(); break
    except KeyboardInterrupt:
        log(f"  interrupted: terminating {len(run)} running unit(s); completed units are kept.  A 'KeyboardInterrupt' traceback printed by a "
            "worker process that was just starting is expected and harmless; rerun the same command to resume")
        for p in list(getattr(ex, "_processes", {}).values()):
            try: p.terminate()
            except Exception: pass
        ex.shutdown(wait=False, cancel_futures=True); lock.release(); raise Interrupted()
    ex.shutdown(wait=True); lock.release()
    if res["skipped_budget"]: log(f"  budget: skipped {len(res['skipped_budget'])} unit(s) (--max-seconds {max_seconds:g})")
    return res
