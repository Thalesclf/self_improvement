"""Final figures + numbers for the paper (run after analyze.py)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = "results", "figs"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "font.family": "serif", "axes.titlesize": 8.5})
C = ["#2a6f97", "#e07a1f", "#3a9e5f", "#b5425b", "#7b5ea7", "#8a8a8a"]
ALPHAS = [0.0, 0.01, 0.02, 0.05, 0.1]
DS = [0.025, 0.05, 0.1, 0.15, 0.2, 0.325]
S = json.load(open(f"{R}/summary.json"))
out = {}

def L(n):
    f = f"{R}/{n}.json"
    return json.load(open(f)) if os.path.exists(f) else None

def final(r):
    h = r["hist"][-1]
    return h["reach"], float(np.mean(h["acc"][8:26]))

def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf"); fig.savefig(f"{F}/{name}.png", dpi=170); plt.close(fig)

# ------------------------------------------------------------------ phase diagram
reach = np.array(S["E1"]["reach"]); hacc = np.array(S["E1"]["hard_acc"]); pe = np.array(S["E1"]["peak_label_err"])
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35))
for ax, Z, title, cmap in [(axs[0], reach, "(a) final reach (acc $\\geq$0.8)", "viridis"),
                           (axs[1], hacc, "(b) mean accuracy, $e\\in[0.3,0.95]$", "viridis"),
                           (axs[2], pe, "(c) peak label error $\\max_k\\varepsilon_k$", "magma_r")]:
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(DS))); ax.set_xticklabels([str(d) for d in DS], fontsize=7)
    ax.set_yticks(range(len(ALPHAS))); ax.set_yticklabels([str(a) for a in ALPHAS], fontsize=7)
    ax.set_xlabel("step $\\Delta$"); ax.set_title(title)
    mid = 0.5 * (np.nanmax(Z) + np.nanmin(Z))
    for i in range(len(ALPHAS)):
        for j in range(len(DS)):
            dark = (Z[i, j] < mid) if cmap == "viridis" else (Z[i, j] > mid)
            ax.text(j, i, f"{Z[i,j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if dark else "black")
    # empirical boundary: last successful step per alpha
    xs, ys = [], []
    for i in range(len(ALPHAS)):
        ok = [j for j in range(len(DS)) if reach[i, j] >= 0.94]
        jb = max(ok) + 0.5
        xs += [jb, jb]; ys += [i - 0.5, i + 0.5]
    ax.plot(xs, ys, color="#ffffff" if cmap == "viridis" else "#2a6f97", lw=1.6)
axs[0].set_ylabel("verifier false-accept $\\alpha$")
fig.tight_layout(); save(fig, "fig_phase")

# ------------------------------------------------------------------ trajectories
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.25))
al = 0.05
for j, d in enumerate([0.025, 0.05, 0.1, 0.2]):
    for s in range(3):
        r = L(f"E1_a{al}_d{d}_s{s}")
        x = [h["s"] for h in r["hist"][1:]]
        axs[0].plot(x, [h["label_err"] for h in r["hist"][1:]], "-o", ms=1.8, lw=0.9, color=C[j], alpha=0.8,
                    label=f"$\\Delta$={d}" if s == 0 else None)
        axs[1].plot(x, [h["t_rate"] for h in r["hist"][1:]], "-o", ms=1.8, lw=0.9, color=C[j], alpha=0.8)
axs[0].set_title("(a) label error, $\\alpha$=0.05"); axs[0].set_ylabel("$\\varepsilon_k$ (ground truth)")
axs[1].set_title("(b) true acceptance $t_k$, $\\alpha$=0.05"); axs[1].set_ylabel("$t_k$")
axs[0].legend(frameon=False, fontsize=6.5)
for j, d in enumerate([0.05, 0.325]):
    for s in range(3):
        r = L(f"E1_a0.0_d{d}_s{s}")
        x = [h["s"] for h in r["hist"][1:]]
        axs[2].plot(x, [h["yield_"] for h in r["hist"][1:]], "-o", ms=2, lw=1, color=C[2 * j],
                    label=f"yield, $\\Delta$={d}" if s == 0 else None)
        axs[2].plot(x, [h["label_err"] for h in r["hist"][1:]], ":", lw=1, color=C[2 * j],
                    label=f"label error, $\\Delta$={d}" if s == 0 else None)
axs[2].set_title("(c) $\\alpha$=0: coverage, not contamination"); axs[2].legend(frameon=False, fontsize=6)
for ax in axs: ax.set_xlabel("frontier $s_k$")
fig.tight_layout(); save(fig, "fig_trajectories")

# ------------------------------------------------------------------ amplification (pulse)
def pulse_stats(pname, cname, kp, seeds=range(6)):
    """kp: 1-indexed pulse round. Returns mean excess eps per round, A, rho_emp."""
    de, dt = [], []
    for s in seeds:
        p, c = L(pname.format(s=s)), L(cname.format(s=s))
        if not (p and c): continue
        g = lambda r, k: np.array([h[k] for h in r["hist"][1:]])
        n = min(len(p["hist"]), len(c["hist"])) - 1
        de.append(g(p, "label_err")[:n] - g(c, "label_err")[:n]); dt.append(g(c, "t_rate")[:n] - g(p, "t_rate")[:n])
    de, dt = np.array(de), np.array(dt)
    i = kp - 1
    A = dt[:, i + 1].mean() / de[:, i].mean()
    rho = de[:, i + 1].mean() / de[:, i].mean()
    # bootstrap SE of rho over seeds
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(de), len(de))
        bs.append(de[idx, i + 1].mean() / de[idx, i].mean())
    return dict(de=de.mean(0).tolist(), de_se=(de.std(0) / np.sqrt(len(de))).tolist(), A=float(A),
                rho=float(rho), rho_se=float(np.std(bs)), n=len(de))

def het_slopes(d, al, round_idx):
    mf, het, dead, cv = [], [], [], []
    for s in range(6):
        r = L(f"E3d_ctrl_d{d}_a{al}_s{s}")
        if not r: continue
        h = r["hist"][round_idx]["het"]
        mf.append(h["slope_mf"]); het.append(h["slope_het"]); dead.append(h["frac_dead"]); cv.append(h["t_cv"])
    return dict(mf=float(np.mean(mf)), het=float(np.mean(het)), dead=float(np.mean(dead)), cv=float(np.mean(cv)))

cases = []
for al in [0.02, 0.05, 0.1]:   # small step, pulse at round 3 (E3)
    ps = pulse_stats(f"E3_pulse_a{al}_s{{s}}", f"E3_ctrl_a{al}_s{{s}}", 3)
    hs = het_slopes(0.05, al, 4)
    cases.append(dict(d=0.05, al=al, **ps, **{f"slope_{k}": v for k, v in hs.items()}))
for d, al, tag in [(0.1, 0.02, "E3c"), (0.1, 0.05, "E3c"), (0.15, 0.02, "E3c")]:
    ps = pulse_stats(f"{tag}_pulse_d{d}_a{al}_s{{s}}", f"{tag}_ctrl_d{d}_a{al}_s{{s}}", 2)
    hs = het_slopes(d, al, 3)
    cases.append(dict(d=d, al=al, **ps, **{f"slope_{k}": v for k, v in hs.items()}))
for c in cases:
    c["rho_mf"] = c["A"] * c["slope_mf"]; c["rho_het"] = c["A"] * c["slope_het"]
p0 = pulse_stats("E3_pulse_a0.0_s{s}", "E3_ctrl_a0.0_s{s}", 3)
out["pulse_alpha0"] = p0
out["pulse_cases"] = cases

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
for i, al in enumerate([0.0, 0.02, 0.05, 0.1]):
    ps = p0 if al == 0 else pulse_stats(f"E3_pulse_a{al}_s{{s}}", f"E3_ctrl_a{al}_s{{s}}", 3)
    x = np.arange(1, len(ps["de"]) + 1)
    axs[0].errorbar(x, ps["de"], yerr=ps["de_se"], fmt="-o", ms=2.5, lw=1, capsize=1.5, color=C[i], label=f"$\\alpha$={al}")
axs[0].set_ylim(-0.012, 0.085); axs[0].axvline(3, color="#8a8a8a", ls=":", lw=1); axs[0].axhline(0, color="k", lw=0.5)
axs[0].text(3.15, 0.079, "pulse round off scale", fontsize=6.5, color="#555")
axs[0].set_xlabel("round $k$ (verifier-noise pulse at $k$=3, $\\Delta$=0.05)")
axs[0].set_ylabel("excess label error $\\delta\\varepsilon_k$"); axs[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.93))
axs[0].set_title("(a) contamination after a one-round pulse")
mx = max(max(c["rho"] + c["rho_se"] for c in cases), max(c["rho_het"] for c in cases)) * 1.1
axs[1].plot([0, mx], [0, mx], color="#8a8a8a", lw=0.8)
for c in cases:
    mk = "o" if c["d"] == 0.05 else ("s" if c["d"] == 0.1 else "^")
    axs[1].errorbar(c["rho_mf"], c["rho"], yerr=c["rho_se"], fmt=mk, mfc="white", color=C[0], ms=4, capsize=1.5)
    axs[1].errorbar(c["rho_het"], c["rho"], yerr=c["rho_se"], fmt=mk, color=C[1], ms=4, capsize=1.5)
axs[1].plot([], [], "o", mfc="white", color=C[0], label="mean-field $A\\alpha/\\bar a^2$")
axs[1].plot([], [], "o", color=C[1], label="per-problem $A\\,\\mathbb{E}_y[\\alpha/a_i^2]$")
for mk, d in [("o", 0.05), ("s", 0.1), ("^", 0.15)]:
    axs[1].plot([], [], mk, color="#555", ms=4, ls="none", label=f"$\\Delta$={d}")
axs[1].set_xlabel("predicted amplification $\\rho$"); axs[1].set_ylabel("measured $\\delta\\varepsilon_{k+1}/\\delta\\varepsilon_k$")
axs[1].legend(frameon=False, fontsize=6); axs[1].set_title("(b) theory vs. measurement")
axs[1].set_xlim(0, mx); axs[1].set_ylim(0, mx)
fig.tight_layout(); save(fig, "fig_amplification")

# ------------------------------------------------------------------ adaptive
def succ(names):
    rs = [L(n) for n in names]; rs = [r for r in rs if r]
    return np.mean([final(r)[0] >= 0.94 for r in rs]), rs
methods = [("fixed $\\Delta$=0.15", lambda al: [f"E1_a{al}_d0.15_s{s}" for s in range(3)], C[5], "--"),
           ("fixed $\\Delta$=0.1", lambda al: [f"E1_a{al}_d0.1_s{s}" for s in range(3)], C[4], "--"),
           ("rate-only controller", lambda al: [f"E4_rateonly_a{al}_s{s}" for s in range(3)], C[1], "-"),
           ("ECSI w/o rejection", lambda al: [f"E4_norej_a{al}_s{s}" for s in range(3)], C[3], "-"),
           ("ECSI (ours)", lambda al: [f"E4_adapt_a{al}_s{s}" for s in range(3)], C[0], "-")]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.3))
xa = np.arange(len(ALPHAS))
tab = {}
for k, (lab, fn, col, ls) in enumerate(methods):
    sr = [succ(fn(al))[0] for al in ALPHAS]
    tab[lab] = sr
    axs[0].plot(xa + (k - 2) * 0.06, sr, ls, marker="o", ms=3, lw=1.1, color=col, label=lab)
axs[0].set_xticks(xa); axs[0].set_xticklabels([str(a) for a in ALPHAS]); axs[0].set_xlabel("verifier false-accept $\\alpha$")
axs[0].set_ylabel("fraction of seeds reaching $e$=0.95")
h_, l_ = axs[0].get_legend_handles_labels()
axs[0].set_title("(a) reliability"); axs[0].set_ylim(-0.05, 1.08)
out["reliability"] = tab
bf = S["best_fixed"]
ec = [S["E4"][f"adapt_{al}"] for al in ALPHAS]
axs[1].bar(xa - 0.2, [bf[str(al)]["rounds"] for al in ALPHAS], 0.4, color=C[5], label="best fixed $\\Delta$ (hindsight)")
axs[1].bar(xa + 0.2, [e["commits"] for e in ec], 0.4, color=C[0], label="ECSI: accepted rounds")
axs[1].bar(xa + 0.2, [e["rejects"] for e in ec], 0.4, bottom=[e["commits"] for e in ec], color=C[0], alpha=0.35,
           label="ECSI: rejected proposals")
for i, al in enumerate(ALPHAS):
    axs[1].text(i - 0.2, bf[str(al)]["rounds"] + 0.4, f"{bf[str(al)]['d']}", ha="center", fontsize=5.5, color="#555")
axs[1].set_xticks(xa); axs[1].set_xticklabels([str(a) for a in ALPHAS]); axs[1].set_xlabel("verifier false-accept $\\alpha$")
axs[1].set_ylabel("rounds to reach $e$=0.95"); axs[1].legend(frameon=False, fontsize=5.8); axs[1].set_title("(b) cost")
r = L("E4_adapt_a0.05_s0")
for h in r["hist"][1:]:
    axs[2].plot(h["s_try"], h["d"], "o" if h["committed"] else "x", color=C[2] if h["committed"] else C[3], ms=3.5)
axs[2].plot([], [], "o", color=C[2], label="accepted"); axs[2].plot([], [], "x", color=C[3], label="rejected")
axs[2].set_xlabel("frontier $s_k$"); axs[2].set_ylabel("proposed step $\\Delta_k$"); axs[2].legend(frameon=False, fontsize=6.5)
axs[2].set_title("(c) ECSI trace ($\\alpha$=0.05, seed 0)")
fig.legend(h_, l_, loc="lower center", ncol=5, frameon=False, fontsize=6.5, title="panel (a):", title_fontsize=6.5)
fig.tight_layout(rect=[0, 0.1, 1, 1]); save(fig, "fig_adaptive")

json.dump(out, open(f"{R}/summary2.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:5000])
