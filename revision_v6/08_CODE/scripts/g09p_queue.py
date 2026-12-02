#!/usr/bin/env python3
"""G09-P queue runner: executes the registered logged runs of a queue file (skipping any run directory that exists), at
most W concurrently, starting a run only if elapsed + est*scale <= budget.  Usage: g09p_queue.py QUEUE BUDGET [W] [SCALE]"""
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def st(rid):
    d = ROOT / "runs" / rid; m = d / "manifest.json"
    if not d.exists(): return None
    try: j = json.loads(m.read_text()); return f'{j.get("state")}/{j.get("exit_code")}/{j.get("wall_seconds")}'
    except Exception: return "INCOMPLETE"
def main():
    q = json.loads(Path(sys.argv[1]).read_text()); budget = float(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    sc = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; t0 = time.time()
    todo = [r for r in q["runs"] if st(r["id"]) is None]; run, done = [], []
    while todo or run:
        for p, r in list(run):
            if p.poll() is not None: run.remove((p, r)); done.append(r["id"].replace("S20261115-04_G09P_", "") + ":" + str(st(r["id"])))
        while todo and len(run) < W and time.time() - t0 + sc * todo[0]["est"] <= budget:
            r = todo.pop(0); cmd = ["python3", "-B", "06_LOCAL_EXECUTION/run_logged.py", "--id", r["id"]]
            for f in r["inputs"]: cmd += ["--input", f]
            run.append((subprocess.Popen(cmd + ["--", "timeout", "120", "python3", "-B"] + r["argv"], cwd=ROOT,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), r))
        if not run: break
        time.sleep(0.5)
    print(json.dumps({"done": done, "remaining": sum(st(r["id"]) is None for r in q["runs"]), "elapsed": round(time.time() - t0, 1)}))
if __name__ == "__main__": main()
