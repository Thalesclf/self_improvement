import json, os, sys, pickle, itertools, time
import numpy as np
from multiprocessing import Pool
from core import *

R = "results"
SEEDS = [0, 1, 2]
_G = None
def G():
    global _G
    if _G is None: _G = eval_grid(DEFAULT)
    return _G

def get_base(seed):
    os.makedirs(R, exist_ok=True)
    f = f"{R}/base_{seed}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    b = base_model(DEFAULT, seed)
    pickle.dump(b, open(f, "wb"))
    return b

def tasks():
    T = []
    # E1: phase diagram (fixed step) ---------------------------------------
    for al in [0.0, 0.01, 0.02, 0.05, 0.1]:
        for d in [0.025, 0.05, 0.1, 0.15, 0.2, 0.325]:
            for s in SEEDS:
                T.append(("E1", f"E1_a{al}_d{d}_s{s}", dict(kind="fixed", over=dict(alpha=al), d=d, seed=s)))
    # E2: baselines ----------------------------------------------------------
    for lab in ["oracle", "greedy", "accept_all"]:
        for d in [0.05, 0.2]:
            for s in SEEDS:
                T.append(("E2", f"E2_{lab}_d{d}_s{s}", dict(kind="fixed", over=dict(labels=lab), d=d, seed=s)))
    # E3: perturbation (verifier-noise pulse at round 3), paired with control --
    for al in [0.0, 0.02, 0.05, 0.1]:
        for s in range(6):
            T.append(("E3", f"E3_pulse_a{al}_s{s}", dict(kind="fixed", over=dict(alpha=al, pulse=(3, al + 0.3)), d=0.05, seed=s, max_rounds=9)))
            T.append(("E3", f"E3_ctrl_a{al}_s{s}", dict(kind="fixed", over=dict(alpha=al), d=0.05, seed=s, max_rounds=9)))
    # E4: adaptive controller --------------------------------------------------
    for al in [0.0, 0.01, 0.02, 0.05, 0.1]:
        for s in SEEDS:
            T.append(("E4", f"E4_adapt_a{al}_s{s}", dict(kind="adaptive", over=dict(alpha=al), seed=s)))
            T.append(("E4", f"E4_norej_a{al}_s{s}", dict(kind="adaptive", over=dict(alpha=al), seed=s, reject=False)))
    for (et, ka) in [(0.01, 0.15), (0.04, 0.5)]:
        for s in SEEDS:
            T.append(("E4", f"E4_tol{et}_{ka}_a0.05_s{s}", dict(kind="adaptive", over=dict(alpha=0.05), seed=s, eps_tol=et, kappa=ka)))
    return T

def run(task):
    grp, name, a = task
    f = f"{R}/{name}.json"
    if os.path.exists(f): return name, "cached"
    t = time.time()
    base = get_base(a["seed"])
    if a["kind"] == "fixed":
        out = run_fixed(a["over"], a["d"], a["seed"], G=G(), base=base, max_rounds=a.get("max_rounds", 200))
    else:
        kw = {k: a[k] for k in ["eps_tol", "kappa", "reject"] if k in a}
        out = run_adaptive(a["over"], a["seed"], G=G(), base=base, **kw)
    json.dump(out, open(f, "w"), default=float)
    return name, round(time.time() - t, 1)

if __name__ == "__main__":
    os.makedirs(R, exist_ok=True)
    groups = sys.argv[1:] or ["E1", "E2", "E3", "E4"]
    T = [t for t in tasks() if t[0] in groups and not os.path.exists(f"{R}/{t[1]}.json")]
    # Build only required bases, serially, so workers do not race.
    for s in sorted({t[2]["seed"] for t in T}): get_base(s)
    print(len(T), "tasks", flush=True)
    with Pool(2) as p:
        for i, (n, dt) in enumerate(p.imap_unordered(run, T)):
            print(i, n, dt, flush=True)
    print("DONE", flush=True)
