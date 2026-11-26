# E3b: susceptibility A as a function of the step size (pulse at round 2)
import json, os, time
from multiprocessing import Pool
from core import *
from experiments import get_base, G, R
def tasks():
    T = []
    for d, al in [(0.1, 0.02), (0.15, 0.02), (0.2, 0.02), (0.1, 0.05), (0.05, 0.02)]:
        for s in range(6):
            T.append((f"E3b_pulse_d{d}_a{al}_s{s}", dict(alpha=al, pulse=(2, al + 0.3)), d, s))
            T.append((f"E3b_ctrl_d{d}_a{al}_s{s}", dict(alpha=al), d, s))
    return T
def run(t):
    name, over, d, s = t
    f = f"{R}/{name}.json"
    if os.path.exists(f): return name, "cached"
    t0 = time.time()
    out = run_fixed(over, d, s, G=G(), base=get_base(s), max_rounds=4)
    json.dump(out, open(f, "w"), default=float)
    return name, round(time.time() - t0, 1)
if __name__ == "__main__":
    T = [t for t in tasks() if not os.path.exists(f"{R}/{t[0]}.json")]
    for s in sorted({t[-1] for t in T}): get_base(s)
    with Pool(2) as p:
        for i, (n, dt) in enumerate(p.imap_unordered(run, T)): print(i, n, dt, flush=True)
    print("DONE", flush=True)
