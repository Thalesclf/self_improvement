import json, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = "results", "figs"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif"})
# validated categorical palette (colorblind-safe, ordered)
C = ["#2a6f97", "#e07a1f", "#3a9e5f", "#b5425b", "#7b5ea7", "#8a8a8a"]

ALPHAS = [0.0, 0.01, 0.02, 0.05, 0.1]
DS = [0.025, 0.05, 0.1, 0.15, 0.2, 0.325]
SEEDS = [0, 1, 2]
HARD = slice(8, 26)   # eval bands covering e in [0.29, 0.95]

def load(name):
    f = f"{R}/{name}.json"
    return json.load(open(f)) if os.path.exists(f) else None

def final(r):
    h = r["hist"][-1]
    return h["reach"], float(np.mean(h["acc"][HARD]))

summary = {}

# ---------------------------------------------------------------- E1 phase diagram
reach = np.full((len(ALPHAS), len(DS)), np.nan); hacc = reach.copy(); reach_sd = reach.copy()
peak_eps = reach.copy(); rounds = reach.copy()
for i, al in enumerate(ALPHAS):
    for j, d in enumerate(DS):
        rs = [load(f"E1_a{al}_d{d}_s{s}") for s in SEEDS]
        rs = [r for r in rs if r]
        if not rs: continue
        fr = np.array([final(r) for r in rs])
        reach[i, j], hacc[i, j] = fr.mean(0)
        reach_sd[i, j] = fr[:, 0].std()
        peak_eps[i, j] = np.mean([np.nanmax([h["label_err"] for h in r["hist"][1:]]) for r in rs])
        rounds[i, j] = np.mean([len(r["hist"]) - 1 for r in rs])
summary["E1"] = dict(reach=reach.tolist(), hard_acc=hacc.tolist(), reach_sd=reach_sd.tolist(),
                     peak_label_err=peak_eps.tolist(), rounds=rounds.tolist())

# ---------------------------------------------------------------- local predictor quality from alpha=0 runs
# t_loc(D, s): true acceptance per sample on the new band, measured in alpha=0 runs (no contamination)
tloc = {}
for d in DS:
    pts = []
    for s in SEEDS:
        r = load(f"E1_a0.0_d{d}_s{s}")
        if not r: continue
        for h in r["hist"][1:]:
            pts.append((h["s"] - d, h["t_rate"], h["yield_"]))
    tloc[d] = pts
summary["tloc_first_round"] = {str(d): float(np.mean([p[1] for p in tloc[d] if abs(p[0] - 0.3) < 1e-6]))
                               for d in DS if tloc[d]}

# ---------------------------------------------------------------- E3 pulse: amplification
amp = {}
for al in [0.0, 0.02, 0.05, 0.1]:
    de, dt, base_t, base_a = [], [], [], []
    for s in range(6):
        p, c = load(f"E3_pulse_a{al}_s{s}"), load(f"E3_ctrl_a{al}_s{s}")
        if not (p and c): continue
        ep = np.array([h["label_err"] for h in p["hist"][1:]])
        ec = np.array([h["label_err"] for h in c["hist"][1:]])
        tp = np.array([h["t_rate"] for h in p["hist"][1:]])
        tc = np.array([h["t_rate"] for h in c["hist"][1:]])
        n = min(len(ep), len(ec))
        de.append(ep[:n] - ec[:n]); dt.append(tc[:n] - tp[:n])
        base_t.append(tc[3:n]); base_a.append(np.array([h["acc_rate"] for h in c["hist"][1:]])[3:n])
    if not de: continue
    de, dt = np.array(de), np.array(dt)
    m_de, s_de = de.mean(0), de.std(0) / np.sqrt(len(de))
    m_dt = dt.mean(0)
    # rounds are 1-indexed; pulse at round 3 -> index 2
    A = m_dt[3] / m_de[2]                     # susceptibility: drop in t at r4 per unit extra eps at r3
    rho_emp = m_de[3] / m_de[2]               # excess label-error transmitted r3 -> r4
    a_bar = float(np.mean(np.concatenate(base_a)))
    rho_th = A * al / a_bar ** 2
    amp[al] = dict(dE=m_de.tolist(), dE_se=s_de.tolist(), dT=m_dt.tolist(), A=float(A),
                   rho_emp=float(rho_emp), rho_theory=float(rho_th), a_bar=a_bar,
                   t_bar=float(np.mean(np.concatenate(base_t))), n=len(de))
summary["E3"] = {str(k): v for k, v in amp.items()}

# ---------------------------------------------------------------- theory-predicted critical step
def Phi(t, al):
    t = np.clip(t, 0.0, 1.0)
    return al * (1 - t) / np.maximum(t + al * (1 - t), 1e-9)

def stable(t_l, al, A, iters=200):
    eps = 0.0
    for _ in range(iters):
        eps = Phi(t_l - A * eps, al)
    return eps < 0.5, eps

A_hat = np.nanmean([amp[a]["A"] for a in amp if a > 0]) if amp else np.nan
pred = {}
for al in ALPHAS:
    ok = []
    for d in DS:
        ts = [p[1] for p in tloc.get(d, [])]
        if not ts: ok.append(None); continue
        # worst (smallest) clean local quality met along the path, averaged over seeds
        per_seed = []
        for s in SEEDS:
            r = load(f"E1_a0.0_d{d}_s{s}")
            per_seed.append(min(h["t_rate"] for h in r["hist"][1:]))
        tmin = float(np.mean(per_seed))
        st, e_fp = stable(tmin, al, A_hat)
        ok.append(dict(t_min=tmin, stable=bool(st), eps_fp=float(e_fp)))
    pred[str(al)] = ok
summary["pred"] = dict(A_hat=float(A_hat), cells=pred)

# ---------------------------------------------------------------- E2 baselines
base = {}
for lab in ["oracle", "greedy", "accept_all"]:
    for d in [0.05, 0.2]:
        rs = [load(f"E2_{lab}_d{d}_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
        if rs:
            base[f"{lab}_{d}"] = dict(reach=float(np.mean([final(r)[0] for r in rs])),
                                     hard_acc=float(np.mean([final(r)[1] for r in rs])),
                                     acc=np.mean([r["hist"][-1]["acc"] for r in rs], 0).tolist())
summary["E2"] = base

# ---------------------------------------------------------------- E4 adaptive
ad = {}
for tag in ["adapt", "norej"]:
    for al in ALPHAS:
        rs = [load(f"E4_{tag}_a{al}_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        ad[f"{tag}_{al}"] = dict(
            reach=float(np.mean([final(r)[0] for r in rs])),
            reach_all=[final(r)[0] for r in rs],
            hard_acc=float(np.mean([final(r)[1] for r in rs])),
            commits=float(np.mean([r["commits"] for r in rs])),
            rejects=float(np.mean([r["rejects"] for r in rs])),
            gen=float(np.mean([r["hist"][-1]["gen"] for r in rs])),
            alpha_hat=float(np.mean([r["alpha_hat"] for r in rs])),
            max_label_err=float(np.mean([np.nanmax([h["label_err"] for h in r["hist"][1:] if h.get("committed")] or [np.nan]) for r in rs])),
        )
for (et, ka) in [(0.01, 0.15), (0.04, 0.5)]:
    rs = [load(f"E4_tol{et}_{ka}_a0.05_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
    if rs:
        ad[f"tol{et}_{ka}"] = dict(reach=float(np.mean([final(r)[0] for r in rs])),
                                   hard_acc=float(np.mean([final(r)[1] for r in rs])),
                                   commits=float(np.mean([r["commits"] for r in rs])),
                                   rejects=float(np.mean([r["rejects"] for r in rs])))
# fixed-step compute to first reach the end with hard-acc >= 0.9 ("best fixed in hindsight")
fixed_cost = {}
for i, al in enumerate(ALPHAS):
    best = None
    for j, d in enumerate(DS):
        rs = [load(f"E1_a{al}_d{d}_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
        if len(rs) < len(SEEDS): continue
        if all(final(r)[0] >= 0.94 for r in rs):
            cost = dict(d=d, rounds=float(np.mean([len(r["hist"]) - 1 for r in rs])),
                        gen=float(np.mean([r["hist"][-1]["gen"] for r in rs])),
                        hard_acc=float(np.mean([final(r)[1] for r in rs])))
            if best is None or cost["rounds"] < best["rounds"]:
                best = cost
    fixed_cost[str(al)] = best
summary["E4"] = ad
summary["best_fixed"] = fixed_cost
json.dump(summary, open(f"{R}/summary.json", "w"), indent=1, default=float)

# =====================================================================  FIGURES
def savefig(fig, name):
    fig.savefig(f"{F}/{name}.pdf"); fig.savefig(f"{F}/{name}.png"); plt.close(fig)

# Fig 2: phase diagram -------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, Z, title in [(axs[0], reach, "final reach $s_{\\max}$ (acc $\\geq 0.8$)"),
                     (axs[1], hacc, "mean accuracy on $e\\in[0.3,0.95]$")]:
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                   vmin=np.nanmin(Z), vmax=np.nanmax(Z))
    ax.set_xticks(range(len(DS))); ax.set_xticklabels([str(d) for d in DS])
    ax.set_yticks(range(len(ALPHAS))); ax.set_yticklabels([str(a) for a in ALPHAS])
    ax.set_xlabel("difficulty step $\\Delta$"); ax.set_ylabel("verifier false-accept $\\alpha$")
    ax.set_title(title, fontsize=9)
    for i in range(len(ALPHAS)):
        for j in range(len(DS)):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, f"{Z[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if Z[i, j] < np.nanmean(Z) else "black")
    # theory-predicted boundary
    for i, al in enumerate(ALPHAS):
        cells = pred.get(str(al), [])
        for j, c in enumerate(cells):
            if c and not c["stable"]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#b5425b", lw=1.2, ls="--"))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.tight_layout(); savefig(fig, "fig_phase")

# Fig 3: label-error trajectories -------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
for ax, al in zip(axs, [0.0, 0.05, 0.1]):
    for j, d in enumerate([0.025, 0.05, 0.1, 0.2]):
        rs = [load(f"E1_a{al}_d{d}_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        for k, r in enumerate(rs):
            x = [h["s"] for h in r["hist"][1:]]; y = [h["label_err"] for h in r["hist"][1:]]
            ax.plot(x, y, "-o", ms=2, lw=1, color=C[j], alpha=0.85, label=f"$\\Delta$={d}" if k == 0 else None)
    ax.set_title(f"$\\alpha$ = {al}", fontsize=9); ax.set_xlabel("frontier $s_k$ (eccentricity)")
axs[0].set_ylabel("label error $\\varepsilon_k$ (ground truth)")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); savefig(fig, "fig_trajectories")

# Fig 4: amplification -------------------------------------------------------
if amp:
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for i, (al, v) in enumerate(sorted(amp.items())):
        x = np.arange(1, len(v["dE"]) + 1)
        axs[0].errorbar(x, v["dE"], yerr=v["dE_se"], fmt="-o", ms=3, lw=1, capsize=2, color=C[i],
                        label=f"$\\alpha$={al}")
    axs[0].axvline(3, color="#8a8a8a", ls=":", lw=1); axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xlabel("round $k$ (pulse at $k=3$)"); axs[0].set_ylabel("excess label error $\\delta\\varepsilon_k$")
    axs[0].legend(frameon=False, fontsize=7)
    als = sorted(amp)
    axs[1].plot(als, [amp[a]["rho_emp"] for a in als], "o", color=C[0], label="measured $\\delta\\varepsilon_4/\\delta\\varepsilon_3$")
    xx = np.linspace(0, max(als), 50)
    abar = np.mean([amp[a]["a_bar"] for a in als])
    axs[1].plot(xx, A_hat * xx / abar ** 2, "-", color=C[1], label="theory $A\\alpha/a^2$")
    axs[1].set_xlabel("verifier false-accept $\\alpha$"); axs[1].set_ylabel("amplification $\\rho$")
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); savefig(fig, "fig_amplification")

# Fig 5: adaptive vs fixed ---------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for i, al in enumerate([0.0, 0.05, 0.1]):
    xs, ys = [], []
    for d in DS:
        rs = [load(f"E1_a{al}_d{d}_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        xs.append(np.mean([len(r["hist"]) - 1 for r in rs])); ys.append(np.mean([final(r)[1] for r in rs]))
    axs[0].plot(xs, ys, "--o", ms=3, lw=1, color=C[i], alpha=0.7, label=f"fixed, $\\alpha$={al}")
    k = f"adapt_{al}"
    if k in ad:
        axs[0].plot(ad[k]["commits"] + ad[k]["rejects"], ad[k]["hard_acc"], "*", ms=11, color=C[i],
                    mec="k", mew=0.5, label=f"adaptive, $\\alpha$={al}")
axs[0].set_xscale("log"); axs[0].set_xlabel("rounds (generation passes)"); axs[0].set_ylabel("final accuracy, $e\\in[0.3,0.95]$")
axs[0].legend(frameon=False, fontsize=6.5, ncol=1)
r = load("E4_adapt_a0.05_s0")
if r:
    for h in r["hist"][1:]:
        axs[1].plot(h["s_try"], h["d"], "o" if h["committed"] else "x", color=C[2] if h["committed"] else C[3], ms=4)
    axs[1].plot([], [], "o", color=C[2], label="accepted step"); axs[1].plot([], [], "x", color=C[3], label="rejected step")
    axs[1].set_xlabel("frontier $s_k$"); axs[1].set_ylabel("step $\\Delta_k$"); axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_title("controller trace ($\\alpha$=0.05, seed 0)", fontsize=9)
fig.tight_layout(); savefig(fig, "fig_adaptive")

# Fig 6: baselines -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.4))
edges = np.linspace(0, 0.95, 27); mid = 0.5 * (edges[1:] + edges[:-1])
lines = [("oracle_0.05", "oracle labels", C[5]), ("greedy_0.05", "no corrector (greedy self-distill)", C[3]),
         ("accept_all_0.05", "sample, accept all", C[1])]
for k, lab, col in lines:
    if k in base: ax.plot(mid, base[k]["acc"], "-", color=col, lw=1.2, label=lab)
rs = [load(f"E1_a0.0_d0.05_s{s}") for s in SEEDS]; rs = [r for r in rs if r]
if rs: ax.plot(mid, np.mean([r["hist"][-1]["acc"] for r in rs], 0), "-", color=C[0], lw=1.5, label="verifier ($\\alpha$=0)")
rs = [load(f"E1_a0.0_d0.05_s{s}") for s in SEEDS]
r0 = rs[0] if rs and rs[0] else None
if r0: ax.plot(mid, r0["hist"][0]["acc"], ":", color="k", lw=1, label="base model (round 0)")
ax.axvline(0.3, color="#8a8a8a", lw=0.8, ls=":")
ax.set_xlabel("eccentricity $e$ (difficulty)"); ax.set_ylabel("accuracy ($|\\hat E-E^*|<\\delta$)")
ax.legend(frameon=False, fontsize=6.5); ax.set_title("$\\Delta$ = 0.05, 3 seeds", fontsize=9)
fig.tight_layout(); savefig(fig, "fig_baselines")

print(json.dumps({k: summary[k] for k in ["tloc_first_round", "E3", "E4", "best_fixed", "E2"] if k in summary}, indent=1, default=float)[:6000])
print("reach\n", np.round(reach, 3)); print("hard acc\n", np.round(hacc, 3)); print("peak eps\n", np.round(peak_eps, 3))
print("pred", json.dumps(summary["pred"], default=float)[:3000])
