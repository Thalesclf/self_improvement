# Self-Improvement as Numerical Continuation

Code, data and paper for

> **Self-Improvement as Numerical Continuation: Stability Limits and Error-Controlled Step Sizes for Recursive Self-Training with Imperfect Verifiers**
> Thales C. L. Fava, Instituto Tecnológico de Aeronáutica (ITA)

- **Paper (PDF):** [`paper/self_improvement_continuation.pdf`](paper/self_improvement_continuation.pdf)
- **Google Drive copy:** <https://drive.google.com/file/d/13ftTeiHVNJZy_XZ5Xxem7hLJApVHbvb_/view?usp=sharing>

## Summary

A recursive self-improvement loop (STaR, ReST-EM, expert iteration, RL with verifiable rewards, easy-to-hard curricula) can be read as a **predictor–corrector continuation method**:

| Numerical continuation | Self-improvement |
|---|---|
| predictor step of size Δ | the model's zero-shot attempts at harder problems |
| corrector (Newton) | sampling + verification |
| residual test | verifier |
| spurious root | verifier false positive |
| step-size control with rejection | error-controlled curriculum (ECSI) |

The theory gives a one-dimensional recursion for the label error across rounds, with amplification factor ρ = Aα/a². It predicts a discontinuous collapse beyond a critical step, a stability boundary that tightens as the verifier becomes noisier, and a separate *coverage* failure when the verifier is perfect. **ECSI** is a step-size controller adapted from embedded Runge–Kutta methods. It estimates the label error without ground truth and rejects rounds that exceed a tolerance.

The testbed is a small MLP that teaches itself Kepler's equation, moving from near-circular to highly eccentric orbits. Everything in it is observable against ground truth.

## Repository layout

```
core.py              testbed: Kepler ladder, numpy MLP + Adam, sampling corrector,
                     residual verifier with false-accept rate alpha, fixed schedule, ECSI
experiments.py       E1 phase diagram, E2 baselines, E3 pulse experiments, E4 ECSI + ablations
experiments_b.py     E3b  pulse response vs. step size
experiments_c.py     E4b  rate-only controller ablation
experiments_d.py     E3c  pulse response with verifier-channel decomposition
experiments_e.py     E3d  per-problem heterogeneity probe
analyze.py           summary numbers  -> results/summary.json
analyze2.py          paper figures    -> figs/, results/summary2.json
fig_concept.py       Figure 1
results/             raw per-run JSON logs (every number in the paper comes from these)
figs/                figures (PDF + PNG)
paper/               LaTeX source and compiled PDF
llm/                 LLM-scale protocol (Qwen2.5, long multiplication, residue verifiers)
```

## Reproducing the results

The numerical testbed requires Python ≥ 3.10, NumPy and Matplotlib (see `requirements.txt`). No GPU is needed: the full suite (~350 runs) takes about two hours on two CPU cores. Each script skips runs whose JSON already exists in `results/`, so they can be resumed.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments.py        # E1–E4
python experiments_b.py
python experiments_d.py
python experiments_c.py
python experiments_e.py
python analyze.py && python analyze2.py && python fig_concept.py
```

To regenerate everything from scratch, delete `results/*.json` first. Base models are cached as `results/base_*.pkl` and are not tracked in git.

Run the commands from the repository root. Use only locally generated, trusted pickle caches.
The raw logs use Python JSON’s `NaN` for undefined diagnostics; Python’s `json` module reads them directly.

Build the paper (requires a LaTeX distribution with BibTeX):

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## LLM experiment

`llm/si_llm.py` implements the same loop for an LLM: Qwen2.5-0.5B/1.5B-Instruct learning n×n-digit multiplication with mod-q residue verifiers of tunable precision, using both fixed and ECSI schedules plus a pulse experiment. It is written for a single A100/H100 and **has not been run yet**. See [`llm/README.md`](llm/README.md). Results will be added in a future version of the paper.

## Citation

```bibtex
@misc{fava2026continuation,
  title  = {Self-Improvement as Numerical Continuation: Stability Limits and Error-Controlled
            Step Sizes for Recursive Self-Training with Imperfect Verifiers},
  author = {Fava, Thales C. L.},
  year   = {2026},
  note   = {Code: https://github.com/Thalesclf/self_improvement}
}
```

## License

MIT (see `LICENSE`).
