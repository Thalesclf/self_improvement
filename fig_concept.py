import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import kepler_E
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C = ["#2a6f97", "#e07a1f", "#3a9e5f", "#b5425b", "#7b5ea7", "#8a8a8a"]
fig, ax = plt.subplots(figsize=(6.6, 2.5))
M = 0.15
s = np.linspace(0, 0.95, 300)
Es = kepler_E(np.full_like(s, M), s)
ax.plot(s, Es, color="k", lw=1.6, label="solution branch $y^\\star(s)$")
s0, s1 = 0.55, 0.75
i0 = np.argmin(abs(s - s0))
slope = np.gradient(Es, s)[i0]
xx = np.linspace(s0, s1 + 0.02, 20)
pred = Es[i0] + slope * (xx - s0) - 1.2 * (xx - s0) ** 2  # imperfect extrapolation
ax.plot(xx, pred, "--", color=C[0], lw=1.4, label="predictor: model extrapolation")
ax.axvspan(s0, s1, color=C[0], alpha=0.07)
ax.text((s0 + s1) / 2, 0.2, "band $B_k$, step $\\Delta$", ha="center", fontsize=8, color=C[0])
rng = np.random.default_rng(3)
ss = rng.uniform(s0 + 0.02, s1, 26)
mu = Es[i0] + slope * (ss - s0) - 1.2 * (ss - s0) ** 2
ys = mu + 0.045 * rng.standard_normal(len(ss))
true = kepler_E(np.full_like(ss, M), ss)
ok = np.abs(ys - true) < 0.03
fp = (~ok) & (rng.random(len(ss)) < 0.15)
ax.scatter(ss[ok], ys[ok], s=14, color=C[2], zorder=3, label="corrector: verified sample")
ax.scatter(ss[~ok & ~fp], ys[~ok & ~fp], s=14, marker="x", color=C[5], zorder=3, label="rejected sample")
ax.scatter(ss[fp], ys[fp], s=22, marker="D", color=C[3], zorder=3, label="false accept (contamination)")
ax.axvline(s0, color="#8a8a8a", lw=0.8, ls=":")
ax.text(s0 - 0.01, 0.2, "frontier $s_k$", ha="right", fontsize=8, color="#555")
ax.annotate("", xy=(0.92, 0.3), xytext=(0.78, 0.3), arrowprops=dict(arrowstyle="->", color="#555"))
ax.text(0.85, 0.33, "commit, repeat", ha="center", fontsize=8, color="#555")
ax.set_xlabel("difficulty $s$ (eccentricity $e$)"); ax.set_ylabel("answer $y$ ($E^\\star$ at $M=0.15$)")
ax.set_xlim(0.2, 0.95); ax.set_ylim(0.15, 1.0)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig("figs/fig_concept.pdf", bbox_inches="tight"); fig.savefig("figs/fig_concept.png", dpi=150, bbox_inches="tight")
