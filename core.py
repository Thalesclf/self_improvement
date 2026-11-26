"""
Self-improvement as numerical continuation: a fully observable testbed.

Task family: Kepler's equation  E - e*sin(E) = M,  M in [0, pi].
Difficulty   s := eccentricity e in [0, e_max]. The problem gets harder as e -> 1
(the solution map steepens near M = 0, dE/dM -> 1/(1-e)).

Policy (the "model"): an MLP f_theta(M, e) -> E, trained with Adam (pure numpy).
Generation  : m stochastic samples  y = f(M,e) + sigma * z.
Verifier    : residual check |y - e sin y - M| < tau  (cheap, imperfect: its
              resolution in E degrades like tau/(1 - e cos E) at hard levels),
              optionally corrupted by a random false-accept rate alpha, which
              models a learned/noisy reward model.
Correctness : |y - E*| < delta  (ground truth E* from Newton; never seen by the
              learner, used only for measurement).

One round of self-improvement = predictor (extrapolate to new band) +
corrector (sample + verify + select) + update (fine-tune on replay buffer).
"""
import numpy as np

PI = np.pi


# ----------------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------------
def kepler_E(M, e, iters=60):
    M = np.asarray(M, float)
    e = np.asarray(e, float)
    E = np.where(e < 0.8, M, PI * np.ones_like(M))
    for _ in range(iters):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        E = E - f / fp
        E = np.clip(E, 0.0, PI)
    return E


def residual(y, M, e):
    return y - e * np.sin(y) - M


# ----------------------------------------------------------------------------
# Tiny numpy MLP with Adam
# ----------------------------------------------------------------------------
class MLP:
    def __init__(self, sizes=(2, 64, 64, 64, 1), seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            lim = np.sqrt(6.0 / (fan_in + fan_out))
            self.W.append(rng.uniform(-lim, lim, (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    @staticmethod
    def feats(M, e):
        return np.stack([M / PI * 2 - 1, e * 2 - 1], axis=1)

    def _forward(self, X):
        acts = [X]
        h = X
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            h = np.tanh(z) if i < len(self.W) - 1 else z
            acts.append(h)
        return acts

    def predict(self, M, e):
        X = self.feats(M, e)
        out = self._forward(X)[-1][:, 0]
        # model predicts r = E - M ; return E
        return M + out

    def step(self, M, e, E_target, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        X = self.feats(M, e)
        y = (E_target - M)[:, None]
        acts = self._forward(X)
        n = X.shape[0]
        g = 2.0 * (acts[-1] - y) / n
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (1 - acts[i] ** 2)
        self.t += 1
        params = self.W + self.b
        grads = gW + gb
        for j, (p, gr) in enumerate(zip(params, grads)):
            self.m[j] = b1 * self.m[j] + (1 - b1) * gr
            self.v[j] = b2 * self.v[j] + (1 - b2) * gr * gr
            mh = self.m[j] / (1 - b1 ** self.t)
            vh = self.v[j] / (1 - b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)
        return float(np.mean((acts[-1] - y) ** 2))

    def copy(self):
        new = MLP.__new__(MLP)
        new.W = [w.copy() for w in self.W]
        new.b = [b.copy() for b in self.b]
        new.m = [x.copy() for x in self.m]
        new.v = [x.copy() for x in self.v]
        new.t = self.t
        return new


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DEFAULT = dict(
    e0=0.30,          # supervised (ground-truth) region: e in [0, e0]
    e_max=0.95,       # end of the difficulty ladder
    n_base=4000,      # ground-truth examples
    base_steps=6000,
    n_round=2000,     # problems proposed per round
    m=8,              # samples per problem
    sigma=0.02,       # sampling noise (exploration temperature)
    tau=0.01,         # verifier residual tolerance
    alpha=0.0,        # random false-accept probability of the verifier (per sample)
    delta=0.02,       # correctness tolerance in E (measurement only)
    steps_round=1500, # fine-tuning steps per round
    lr=1e-3,
    lr_round=5e-4,
    batch=512,
    labels="verify",  # verify | oracle | greedy (no corrector) | accept_all
    inject=None,      # (round_index, fraction) : corrupt labels for perturbation analysis
    inject_mag=0.15,  # size of injected label error (rad)
    pulse=None,       # (round_index, alpha_pulse): one-round increase of verifier noise
)


def eval_grid(cfg, n_bands=26, n_per=400, seed=12345):
    rng = np.random.default_rng(seed)
    edges = np.linspace(0.0, cfg["e_max"], n_bands + 1)
    Ms, es, bands = [], [], []
    for b in range(n_bands):
        Ms.append(rng.uniform(0, PI, n_per))
        es.append(rng.uniform(edges[b], edges[b + 1], n_per))
        bands.append(np.full(n_per, b))
    M = np.concatenate(Ms); e = np.concatenate(es); band = np.concatenate(bands)
    return dict(M=M, e=e, band=band, E=kepler_E(M, e), edges=edges, n_bands=n_bands)


def evaluate(model, G, delta):
    pred = model.predict(G["M"], G["e"])
    ok = np.abs(pred - G["E"]) < delta
    acc = np.array([ok[G["band"] == b].mean() for b in range(G["n_bands"])])
    return acc


def reach(acc, edges, thr=0.8):
    """Largest difficulty e such that every band up to it has accuracy >= thr."""
    r = 0.0
    for b, a in enumerate(acc):
        if a >= thr:
            r = edges[b + 1]
        else:
            break
    return r


def train(model, data, steps, lr, batch, rng, new=None):
    M, e, E = data
    for _ in range(steps):
        if new is not None and len(new[0]) > 0:
            h = batch // 2
            i1 = rng.integers(0, len(M), h)
            i2 = rng.integers(0, len(new[0]), batch - h)
            bm = np.concatenate([M[i1], new[0][i2]])
            be = np.concatenate([e[i1], new[1][i2]])
            bE = np.concatenate([E[i1], new[2][i2]])
        else:
            i = rng.integers(0, len(M), batch)
            bm, be, bE = M[i], e[i], E[i]
        model.step(bm, be, bE, lr=lr)


def base_model(cfg, seed):
    rng = np.random.default_rng(seed)
    M = rng.uniform(0, PI, cfg["n_base"])
    e = rng.uniform(0, cfg["e0"], cfg["n_base"])
    E = kepler_E(M, e)
    model = MLP(seed=seed)
    # cosine-ish decay in two phases for a clean base fit
    train(model, (M, e, E), cfg["base_steps"] // 2, cfg["lr"], cfg["batch"], rng)
    train(model, (M, e, E), cfg["base_steps"] // 2, cfg["lr"] / 3, cfg["batch"], rng)
    return model, (M, e, E)


def corrector(model, M, e, cfg, rng):
    """Generate m samples per problem, verify, select one accepted sample.
    Returns labels, mask of problems with >=1 accepted sample, and stats."""
    n, m = len(M), cfg["m"]
    mu = model.predict(M, e)
    if cfg["labels"] == "oracle":
        return kepler_E(M, e), np.ones(n, bool), dict(acc_rate=1.0, t_rate=1.0)
    if cfg["labels"] == "greedy":
        return mu, np.ones(n, bool), dict(acc_rate=1.0, t_rate=float("nan"))
    Y = mu[:, None] + cfg["sigma"] * rng.standard_normal((n, m))
    Y = np.clip(Y, 0.0, PI)
    t_rate = float("nan")
    if cfg["labels"] == "accept_all":
        A = np.ones((n, m), bool)
        Ares = np.zeros((n, m), bool)
    else:
        R = np.abs(residual(Y, M[:, None], e[:, None]))
        A = R < cfg["tau"]
        Ares = A.copy()
        t_rate = float(A.mean())
        if cfg["alpha"] > 0:
            A |= rng.random((n, m)) < cfg["alpha"]
    has = A.any(1)
    # pick a uniformly random accepted sample per problem
    w = A * rng.random((n, m))
    pick = np.argmax(w, axis=1)
    lab = Y[np.arange(n), pick]
    return lab, has, dict(acc_rate=float(A.mean()), t_rate=t_rate,
                          picked_res=Ares[np.arange(n), pick])


def propose(cfg, lo, hi, rng, n=None):
    n = n or cfg["n_round"]
    M = rng.uniform(0, PI, n)
    e = rng.uniform(lo, hi, n)
    return M, e


def run_fixed(cfg_over=None, delta_step=0.05, seed=0, max_rounds=200, log_every=1,
              G=None, base=None):
    """Fixed-step self-improvement schedule (the common practice)."""
    cfg = dict(DEFAULT); cfg.update(cfg_over or {})
    rng = np.random.default_rng(seed + 1000)
    G = G or eval_grid(cfg)
    if base is None:
        model, (bM, be, bE) = base_model(cfg, seed)
    else:
        model, (bM, be, bE) = base[0].copy(), base[1]
    bufM, bufe, bufE = [bM], [be], [bE]
    s = cfg["e0"]
    hist = []
    acc = evaluate(model, G, cfg["delta"])
    hist.append(dict(round=0, s=s, reach=reach(acc, G["edges"]), acc=acc.tolist(),
                     label_err=None, yield_=None, acc_rate=None, gen=0))
    gen = 0
    k = 0
    while s < cfg["e_max"] - 1e-9 and k < max_rounds:
        k += 1
        lo, hi = s, min(s + delta_step, cfg["e_max"])
        M, e = propose(cfg, lo, hi, rng)
        ccfg = cfg
        if cfg.get("pulse") is not None and cfg["pulse"][0] == k:
            ccfg = dict(cfg, alpha=cfg["pulse"][1])  # one-round verifier-noise pulse
        lab, has, st = corrector(model, M, e, ccfg, rng)
        het = None
        if cfg.get("het_probe"):
            # per-problem true-acceptance t_i from 64 extra samples (measurement only)
            prng = np.random.default_rng(seed * 7919 + k)
            mu = model.predict(M, e)
            Yp = np.clip(mu[:, None] + cfg["sigma"] * prng.standard_normal((len(M), 64)), 0, PI)
            ti = (np.abs(residual(Yp, M[:, None], e[:, None])) < cfg["tau"]).mean(1)
            al = cfg["alpha"]
            ai = ti + al * (1 - ti)
            yi = 1 - (1 - ai) ** cfg["m"]
            live = ti > 0
            het = dict(slope_mf=float(al / ai.mean() ** 2),
                       slope_het=float((yi * live * al / np.maximum(ai, 1e-9) ** 2).sum() / yi.sum()),
                       frac_dead=float((~live).mean()), t_mean=float(ti.mean()),
                       t_cv=float(ti.std() / max(ti.mean(), 1e-9)))
        gen += len(M) * (cfg["m"] if cfg["labels"] in ("verify", "accept_all") else 1)
        Etrue = kepler_E(M, e)
        if cfg["inject"] is not None and cfg["inject"][0] == k:
            irng = np.random.default_rng(seed + 777)
            frac = cfg["inject"][1]
            sel = (irng.random(len(M)) < frac) & has
            sgn = irng.choice([-1.0, 1.0], len(M))
            lab = np.where(sel, np.clip(Etrue + sgn * cfg["inject_mag"], 0, PI), lab)
        Mk, ek, Ek = M[has], e[has], lab[has]
        wrong = np.abs(Ek - Etrue[has]) >= cfg["delta"]
        label_err = float(wrong.mean()) if has.any() else float("nan")
        pres = st.get("picked_res")
        err_struct = float((wrong & pres[has]).mean()) if (pres is not None and has.any()) else float("nan")
        bufM.append(Mk); bufe.append(ek); bufE.append(Ek)
        data = (np.concatenate(bufM), np.concatenate(bufe), np.concatenate(bufE))
        train(model, data, cfg["steps_round"], cfg["lr_round"], cfg["batch"], rng,
              new=(Mk, ek, Ek))
        s = hi
        acc = evaluate(model, G, cfg["delta"])
        hist.append(dict(round=k, s=s, reach=reach(acc, G["edges"]), acc=acc.tolist(),
                         label_err=label_err, yield_=float(has.mean()),
                         acc_rate=st["acc_rate"], t_rate=st["t_rate"], gen=gen,
                         err_struct=err_struct, het=het,
                         n_new=int(has.sum())))
    return dict(cfg=cfg, delta_step=delta_step, seed=seed, hist=hist, edges=G["edges"].tolist())


# ----------------------------------------------------------------------------
# Error-controlled step size (the proposed method)
# ----------------------------------------------------------------------------
def calibrate_alpha(model, cfg, rng, n=1000):
    """Estimate the verifier false-accept rate on the supervised region, where
    ground truth is available:  alpha_hat = P(accept | sample wrong)."""
    M = rng.uniform(0, PI, n); e = rng.uniform(0, cfg["e0"], n)
    mu = model.predict(M, e)
    # widen sampling so that enough wrong samples exist for the estimate
    Y = np.clip(mu[:, None] + 3 * cfg["sigma"] * rng.standard_normal((n, cfg["m"])), 0, PI)
    R = np.abs(residual(Y, M[:, None], e[:, None]))
    A = R < cfg["tau"]
    if cfg["alpha"] > 0:
        A |= rng.random(A.shape) < cfg["alpha"]
    wrong = np.abs(Y - kepler_E(M, e)[:, None]) >= cfg["delta"]
    return float((A & wrong).sum() / max(wrong.sum(), 1)), int(n * cfg["m"])


def acceptance(model, M, e, cfg, rng):
    mu = model.predict(M, e)
    Y = np.clip(mu[:, None] + cfg["sigma"] * rng.standard_normal((len(M), cfg["m"])), 0, PI)
    A = np.abs(residual(Y, M[:, None], e[:, None])) < cfg["tau"]
    if cfg["alpha"] > 0:
        A |= rng.random(A.shape) < cfg["alpha"]
    return float(A.mean())


def run_adaptive(cfg_over=None, seed=0, d0=0.05, eps_tol=0.02, kappa=0.3, p=1.0,
                 d_min=0.005, d_max=0.4, max_steps=120, n_ref=500, G=None, base=None,
                 reject=True, use_eps=True):
    cfg = dict(DEFAULT); cfg.update(cfg_over or {})
    rng = np.random.default_rng(seed + 1000)
    G = G or eval_grid(cfg)
    if base is None:
        model, (bM, be, bE) = base_model(cfg, seed)
    else:
        model, (bM, be, bE) = base[0].copy(), base[1]
    alpha_hat, gen = calibrate_alpha(model, cfg, rng)
    if alpha_hat >= 1.0:
        raise ValueError("Calibrated false-acceptance rate is 1; adaptive error estimation is undefined.")
    bufM, bufe, bufE = [bM], [be], [bE]
    s, d = cfg["e0"], d0
    last_band = (max(0.0, s - 0.05), s)
    acc = evaluate(model, G, cfg["delta"])
    hist = [dict(round=0, s=s, reach=reach(acc, G["edges"]), acc=acc.tolist(), gen=gen,
                 committed=True, d=None, theta=None, alpha_hat=alpha_hat)]
    commits = rejects = 0
    stalled = False
    for it in range(max_steps):
        if s >= cfg["e_max"] - 1e-9:
            break
        d = min(d, cfg["e_max"] - s)
        # reference acceptance on the last committed band (in-distribution)
        Mr, er = propose(cfg, *last_band, rng, n=n_ref)
        a_ref = acceptance(model, Mr, er, cfg, rng); gen += n_ref * cfg["m"]
        # corrector on the proposed band
        M, e = propose(cfg, s, s + d, rng)
        lab, has, st = corrector(model, M, e, cfg, rng); gen += len(M) * cfg["m"]
        a = st["acc_rate"]
        t_hat = (a - alpha_hat) / (1 - alpha_hat)
        t_ref = max((a_ref - alpha_hat) / (1 - alpha_hat), 1e-6)
        ratio = max(t_hat, 0.0) / t_ref
        eps_hat = alpha_hat * (1 - a) / ((1 - alpha_hat) * max(a, 1e-6))
        eps_ref = alpha_hat * (1 - a_ref) / ((1 - alpha_hat) * max(a_ref, 1e-6))
        # local error increment (label contamination above the in-distribution floor)
        # and coverage loss (relative drop of true acceptance), each vs. its tolerance
        theta = max((eps_hat - eps_ref) / eps_tol if use_eps else 0.0, (1 - ratio) / kappa, 1e-3)
        Etrue = kepler_E(M, e)
        wrong = np.abs(lab[has] - Etrue[has]) >= cfg["delta"]
        rec = dict(round=it + 1, s_try=s, d=d, theta=theta, eps_hat=eps_hat, ratio=ratio,
                   label_err=float(wrong.mean()) if has.any() else float("nan"),
                   acc_rate=a, gen=None)
        if theta <= 1.0 or not reject:
            commits += 1
            Mk, ek, Ek = M[has], e[has], lab[has]
            bufM.append(Mk); bufe.append(ek); bufE.append(Ek)
            data = (np.concatenate(bufM), np.concatenate(bufe), np.concatenate(bufE))
            train(model, data, cfg["steps_round"], cfg["lr_round"], cfg["batch"], rng,
                  new=(Mk, ek, Ek))
            last_band = (s, s + d)
            s = s + d
            fac = np.clip(0.9 * theta ** (-1.0 / p), 0.5, 2.0)
            d = float(np.clip(d * fac, d_min, d_max))
            rec["committed"] = True
        else:
            rejects += 1
            if d <= d_min + 1e-12:
                stalled = True
                rec["committed"] = False
                acc = evaluate(model, G, cfg["delta"])
                rec.update(s=s, reach=reach(acc, G["edges"]), acc=acc.tolist(), gen=gen)
                hist.append(rec)
                break
            fac = np.clip(0.9 * theta ** (-1.0 / p), 0.2, 0.9)
            d = float(max(d * fac, d_min))
            rec["committed"] = False
        acc = evaluate(model, G, cfg["delta"])
        rec.update(s=s, reach=reach(acc, G["edges"]), acc=acc.tolist(), gen=gen)
        hist.append(rec)
    return dict(cfg=cfg, seed=seed, hist=hist, commits=commits, rejects=rejects,
                stalled=stalled, alpha_hat=alpha_hat, edges=G["edges"].tolist(),
                eps_tol=eps_tol, kappa=kappa)
