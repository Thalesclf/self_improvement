# LLM-scale experiment: self-improvement as numerical continuation

This folder holds the experiment that takes the testbed predictions to a real LLM.
`si_llm.py` was written without a GPU and **has not been run**, so expect a round of small fixes
(vLLM/transformers API versions, memory settings) on the first run.

## What it tests

| Prediction (paper, Sec. 3) | How to test it here |
|---|---|
| Critical step Δ* falls as the verifier false-accept rate α rises (≈ √α law) | grid over `--verifier {exact, mod9, mod3, none}` × `--step {1,2,3}` with a fixed schedule |
| Contamination is amplified by ρ ≈ A·α/c² per round | `--pulse 3:none` (one round with no verifier) against a matched run without it; track the extra label error in rounds 4–8 |
| α = 0 has no contamination instability, only a coverage limit (yield → 0) | `--verifier exact` with large steps: the label error stays ≈ 0 and the yield collapses |
| Error-controlled steps reach further per unit of compute than the best fixed step, with no per-α tuning | `--schedule adaptive` for each informative verifier (not `none`) |

Residue verifiers are a natural family of cheap, imperfect verifiers (casting out nines). Against
*random* wrong answers, a mod-q check accepts with probability about 1/q. LLM errors are structured,
though: a single-digit corruption passes mod 9 only for 0↔9 swaps (2/90 ≈ 2.2% under uniform digit substitutions) and never passes mod 99,
while carry errors behave differently. For that reason the script **measures** α against ground truth
in every round (`alpha_measured`) and logs it next to the label error, yield and acceptance rate.

## Suggested grid (one seed ≈ 1–2 GPU-hours with Qwen2.5-0.5B on an A100)

```bash
M=Qwen/Qwen2.5-0.5B-Instruct
for V in exact mod9 mod3 none; do
  for S in 1 2 3; do
    python si_llm.py --model $M --verifier $V --schedule fixed --step $S --out runs/${V}_fixed${S}
  done
  if [ "$V" != none ]; then
    python si_llm.py --model $M --verifier $V --schedule adaptive --out runs/${V}_adaptive
  fi
done
# perturbation / amplification
python si_llm.py --model $M --verifier mod9 --schedule fixed --step 1 --pulse 3:none --out runs/mod9_pulse
```

Then repeat the most informative cells with 3 seeds (`--seed`), and once with Qwen2.5-1.5B to check
that the conclusions hold across scale.

## Practical notes
- Running vLLM in-process round after round can leak GPU memory. If that happens, move `generate()`
  into a subprocess (`python -c ...` or `multiprocessing` with `spawn`) that writes its JSON to disk.
- `--max_tokens 640` covers about 8×9 digits with this chain of thought. Raise it for longer rungs.
- Everything lands in `runs/*/log.jsonl`, with the same fields as the testbed logs (label error, yield,
  acceptance rate, measured alpha), so the testbed analysis scripts can be adapted directly.

Use a new or empty `--out` directory for each run. Resuming a partial run is not supported.
The adaptive controller is undefined for a calibrated false-acceptance rate of 1; `none` is a fixed-schedule baseline.
