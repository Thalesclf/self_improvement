# E4b: ablation -- controller driven by acceptance-rate (success-rate) drop only, no noise-aware error term
import json, os, time
from multiprocessing import Pool
from core import *
from experiments import get_base, G, R
def tasks():
    return [(f"E4_rateonly_a{al}_s{s}", al, s) for al in [0.0, 0.01, 0.02, 0.05, 0.1] for s in range(3)]
def run(t):
    name, al, s = t
    f = f"{R}/{name}.json"
    if os.path.exists(f): return name, "cached"
    t0 = time.time()
    out = run_adaptive(dict(alpha=al), s, G=G(), base=get_base(s), use_eps=False)
    json.dump(out, open(f, "w"), default=float)
    return name, round(time.time() - t0, 1)
if __name__ == "__main__":
    T = [t for t in tasks() if not os.path.exists(f"{R}/{t[0]}.json")]
    for s in sorted({t[-1] for t in T}): get_base(s)
    with Pool(2) as p:
        for i, (n, dt) in enumerate(p.imap_unordered(run, T)): print(i, n, dt, flush=True)
    print("DONE", flush=True)
