#!/usr/bin/env python3
"""
LLM-scale test of "self-improvement as numerical continuation".

Task ladder : n-by-n-digit (and n-by-(n+1)) multiplication with a written-out
              long-multiplication chain of thought. Rungs:
              (2,2) (2,3) (3,3) (3,4) (4,4) (4,5) (5,5) (5,6) (6,6) (6,7) (7,7) ...
Supervision : ground-truth CoT for rungs <= --supervised_rung (the "e <= e0" region).
Verifiers   : residue checks of tunable precision. A wrong answer y passes
              mod-q check iff y == a*b (mod q). Random errors pass w.p. ~1/q, but
              LLM errors are structured, so the false-accept rate alpha is MEASURED
              (ground truth is known) and logged every round.
                exact   : alpha = 0
                mod9999 / mod999 / mod99 / mod9 / mod3 : increasing alpha
                none    : accept everything (pure self-distillation)
Algorithm   : rejection-sampling fine-tuning (expert iteration / ReST-EM style):
              sample m completions per prompt, keep one verifier-accepted completion,
              fine-tune on replay buffer, advance the frontier.
Schedules   : fixed   -- advance --step rungs every round (common practice)
              adaptive-- error-controlled step (accept/reject + step growth), using only
                         observable acceptance rates and alpha_hat calibrated on the
                         supervised rungs.

STATUS: intended for a single 40-80GB GPU (A100/H100). The end-to-end GPU
experiment has not been executed; API and memory compatibility remain unverified.

Dependencies: torch, transformers>=4.44, vllm>=0.6 (optional but strongly
recommended for generation speed), numpy.

Example:
  python si_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --verifier mod99 \
      --schedule fixed --step 1 --out runs/mod99_fixed1
  python si_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --verifier mod99 \
      --schedule adaptive --out runs/mod99_adaptive
"""
import argparse, gc, json, math, os, random, re, shutil, time
import numpy as np

# ----------------------------------------------------------------------------
# Task
# ----------------------------------------------------------------------------
def rungs(max_digits=12):
    out = []
    for n in range(2, max_digits + 1):
        out.append((n, n))
        out.append((n, n + 1))
    return out

RUNGS = rungs()

def sample_problem(rung, rng):
    da, db = RUNGS[rung]
    a = rng.randint(10 ** (da - 1), 10 ** da - 1)
    b = rng.randint(10 ** (db - 1), 10 ** db - 1)
    return a, b

PROMPT = ("Multiply the two numbers. Work digit by digit: list the partial products "
          "of the first number with each digit of the second number (from the last digit), "
          "shift them, add them one at a time, then write the final line as 'Answer: <number>'.\n"
          "Problem: {a} * {b}\n")

def cot(a, b):
    """Ground-truth chain of thought used for the supervised rungs."""
    lines, partials = [], []
    for i, ch in enumerate(reversed(str(b))):
        d = int(ch)
        p = a * d * (10 ** i)
        partials.append(p)
        lines.append(f"{a} * {d} * 10^{i} = {p}")
    acc = partials[0]
    for p in partials[1:]:
        lines.append(f"{acc} + {p} = {acc + p}")
        acc += p
    lines.append(f"Answer: {acc}")
    return "\n".join(lines)

ANS = re.compile(r"Answer:\s*(-?\d+)")

def parse(text):
    m = ANS.findall(text)
    return int(m[-1]) if m else None

# ----------------------------------------------------------------------------
# Verifiers
# ----------------------------------------------------------------------------
def make_verifier(name):
    if name == "exact":
        return lambda a, b, y: y is not None and y == a * b
    if name == "none":
        return lambda a, b, y: y is not None
    if name.startswith("mod"):
        q = int(name[3:])
        return lambda a, b, y: y is not None and (y - a * b) % q == 0
    raise ValueError(name)

# ----------------------------------------------------------------------------
# Generation (vLLM if available, else HF)
# ----------------------------------------------------------------------------
def chat(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def generate(model_dir, tok, prompts, n, temperature, max_tokens, use_vllm=True, seed=0):
    texts = [chat(tok, p) for p in prompts]
    if use_vllm:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model_dir, dtype="bfloat16", gpu_memory_utilization=0.45,
                  seed=seed, enforce_eager=False)
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens,
                            seed=seed)
        outs = llm.generate(texts, sp)
        res = [[o.text for o in out.outputs] for out in outs]
        del llm
        gc.collect()
        try:
            import torch
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel(); torch.cuda.empty_cache()
        except Exception:
            pass
        return res
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    res = []
    bs = 32
    tok.padding_side = "left"
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                               num_return_sequences=n, max_new_tokens=max_tokens,
                               pad_token_id=tok.pad_token_id)
        g = g[:, enc["input_ids"].shape[1]:]
        dec = tok.batch_decode(g, skip_special_tokens=True)
        for j in range(0, len(dec), n):
            res.append(dec[j:j + n])
    del model; gc.collect(); torch.cuda.empty_cache()
    return res

# ----------------------------------------------------------------------------
# Supervised fine-tuning on (prompt, completion) pairs; loss on completion only
# ----------------------------------------------------------------------------
def sft(model_dir, out_dir, tok, pairs, epochs, lr, bs=16, max_len=768, seed=0):
    import torch
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(pairs) / bs)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    tok.padding_side = "right"
    rng = random.Random(seed)
    for ep in range(epochs):
        rng.shuffle(pairs)
        for i in range(0, len(pairs), bs):
            batch = pairs[i:i + bs]
            ids, labels = [], []
            for p, c in batch:
                pi = tok(chat(tok, p), add_special_tokens=False)["input_ids"]
                ci = tok(c + tok.eos_token, add_special_tokens=False)["input_ids"]
                x = (pi + ci)[:max_len]
                y = ([-100] * len(pi) + ci)[:max_len]
                ids.append(x); labels.append(y)
            L = max(len(x) for x in ids)
            pad = tok.pad_token_id
            X = torch.tensor([x + [pad] * (L - len(x)) for x in ids]).cuda()
            Y = torch.tensor([y + [-100] * (L - len(y)) for y in labels]).cuda()
            att = (torch.arange(L)[None, :] < torch.tensor([len(x) for x in ids])[:, None]).cuda()
            loss = model(input_ids=X, attention_mask=att, labels=Y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del model, opt; gc.collect(); torch.cuda.empty_cache()

# ----------------------------------------------------------------------------
# Corrector + measurement
# ----------------------------------------------------------------------------
def correct_band(model_dir, tok, probs, verify, args, seed):
    prompts = [PROMPT.format(a=a, b=b) for a, b in probs]
    outs = generate(model_dir, tok, prompts, args.m, args.temperature, args.max_tokens,
                    args.vllm, seed)
    kept, n_acc, n_tot, n_wrong_acc, n_wrong, n_corr = [], 0, 0, 0, 0, 0
    rng = random.Random(seed)
    for (a, b), p, comps in zip(probs, prompts, outs):
        acc = []
        for c in comps:
            y = parse(c)
            ok = verify(a, b, y)
            right = (y == a * b)
            n_tot += 1; n_acc += ok; n_corr += right
            n_wrong += (not right); n_wrong_acc += (ok and not right)
            if ok:
                acc.append((c, right))
        if acc:
            c, right = rng.choice(acc)
            kept.append((p, c, right))
    stats = dict(
        acc_rate=n_acc / max(n_tot, 1),
        sample_correct=n_corr / max(n_tot, 1),
        alpha_measured=n_wrong_acc / max(n_wrong, 1),
        yield_=len(kept) / max(len(probs), 1),
        label_err=(sum(not r for _, _, r in kept) / len(kept)) if kept else float("nan"),
    )
    return kept, stats

def evaluate(model_dir, tok, args, seed=1234):
    rng = random.Random(seed)
    res = {}
    probs, idx = [], []
    for r in range(args.eval_max_rung + 1):
        for _ in range(args.n_eval):
            probs.append(sample_problem(r, rng)); idx.append(r)
    prompts = [PROMPT.format(a=a, b=b) for a, b in probs]
    outs = generate(model_dir, tok, prompts, 1, 0.0, args.max_tokens, args.vllm, seed)
    for r in range(args.eval_max_rung + 1):
        ok = [parse(o[0]) == a * b for (a, b), o, i in zip(probs, outs, idx) if i == r]
        res[str(RUNGS[r])] = float(np.mean(ok))
    return res

# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def controller_stats(a, a_ref, alpha_hat, eps_tol, kappa):
    """Return controller diagnostics, or undefined values for alpha_hat = 1."""
    if alpha_hat >= 1.0:
        return None, None
    c_hat = max((a - alpha_hat) / max(1 - alpha_hat, 1e-6), 0.0)
    c_ref = max((a_ref - alpha_hat) / max(1 - alpha_hat, 1e-6), 1e-6)
    eps_hat = alpha_hat * (1 - a) / ((1 - alpha_hat) * max(a, 1e-6))
    eps_ref = alpha_hat * (1 - a_ref) / ((1 - alpha_hat) * max(a_ref, 1e-6))
    theta = max((eps_hat - eps_ref) / eps_tol, (1 - c_hat / c_ref) / kappa, 1e-3)
    return theta, eps_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verifier", default="mod99")
    ap.add_argument("--schedule", default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument("--step", type=int, default=1, help="rungs per round (fixed schedule)")
    ap.add_argument("--supervised_rung", type=int, default=3, help="rungs 0..k get ground truth")
    ap.add_argument("--n_sup", type=int, default=4000)
    ap.add_argument("--n_round", type=int, default=1500, help="problems per new rung")
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=640)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--replay", type=int, default=6000, help="max replay examples per round")
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--eval_max_rung", type=int, default=14)
    ap.add_argument("--eps_tol", type=float, default=0.02)
    ap.add_argument("--kappa", type=float, default=0.3)
    ap.add_argument("--pulse", type=str, default=None,
                    help="'round:verifier' e.g. '3:mod9' = one-round verifier degradation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_vllm", dest="vllm", action="store_false")
    args = ap.parse_args()
    if args.schedule == "adaptive" and args.verifier == "none":
        ap.error("Adaptive scheduling requires an informative verifier; use fixed for none.")
    if not 0 <= args.supervised_rung < len(RUNGS) or not 0 <= args.eval_max_rung < len(RUNGS):
        ap.error("Rung indices must be within the task ladder.")
    if min(args.step, args.n_sup, args.n_round, args.m, args.n_eval, args.epochs, args.max_tokens) <= 0:
        ap.error("Step, sample counts, epochs and max_tokens must be positive.")
    if args.eps_tol <= 0 or args.kappa <= 0 or args.temperature <= 0:
        ap.error("Controller tolerances and sampling temperature must be positive.")

    from transformers import AutoTokenizer
    # A partial run cannot be resumed without restoring replay and RNG state.
    if os.path.isdir(args.out) and os.listdir(args.out):
        ap.error("Output directory must be empty; resuming an existing run is not supported.")
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rng = random.Random(args.seed)
    verify = make_verifier(args.verifier)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    # ---- round 0: supervised fine-tuning on the easy rungs --------------------
    sup = []
    for _ in range(args.n_sup):
        r = rng.randint(0, args.supervised_rung)
        a, b = sample_problem(r, rng)
        sup.append((PROMPT.format(a=a, b=b), cot(a, b)))
    ck = os.path.join(args.out, "ckpt_0")
    if not os.path.exists(ck):
        sft(args.model, ck, tok, list(sup), epochs=2, lr=args.lr * 2, seed=args.seed)
    buffer = list(sup)
    ev = evaluate(ck, tok, args)
    log.write(json.dumps(dict(round=0, frontier=args.supervised_rung, eval=ev)) + "\n"); log.flush()

    # ---- calibrate alpha on supervised rungs (ground truth available there) ----
    cal = [sample_problem(rng.randint(0, args.supervised_rung), rng) for _ in range(500)]
    _, cst = correct_band(ck, tok, cal, verify, args, seed=args.seed + 99)
    alpha_hat = cst["alpha_measured"]
    a_ref = cst["acc_rate"]
    if args.schedule == "adaptive" and alpha_hat >= 1.0:
        raise ValueError("Calibrated false-acceptance rate is 1; adaptive error estimation is undefined.")

    frontier, step, k = args.supervised_rung, args.step, 0
    while k < args.rounds and frontier < len(RUNGS) - 1:
        k += 1
        step = max(1, min(step, len(RUNGS) - 1 - frontier))
        new_rungs = list(range(frontier + 1, frontier + 1 + step))
        probs = [sample_problem(r, rng) for r in new_rungs for _ in range(args.n_round)]
        rng.shuffle(probs)
        vf = verify
        if args.pulse:
            pr, pv = args.pulse.split(":")
            if int(pr) == k:
                vf = make_verifier(pv)
        kept, st = correct_band(ck, tok, probs, vf, args, seed=args.seed + k)
        a = st["acc_rate"]
        theta, eps_hat = controller_stats(a, a_ref, alpha_hat, args.eps_tol, args.kappa)
        commit = args.schedule == "fixed" or theta <= 1.0
        rec = dict(round=k, frontier=frontier, try_rungs=[RUNGS[r] for r in new_rungs],
                   step=step, theta=theta, eps_hat=eps_hat, commit=commit, **st)
        if commit:
            new = [(p, c) for p, c, _ in kept]
            rep = rng.sample(buffer, min(len(buffer), args.replay))
            nxt = os.path.join(args.out, f"ckpt_{k}")
            sft(ck, nxt, tok, new + rep, epochs=args.epochs, lr=args.lr, seed=args.seed + k)
            buffer += new
            if not ck.endswith("ckpt_0"):
                shutil.rmtree(ck, ignore_errors=True)  # keep disk usage bounded
            ck = nxt
            frontier = new_rungs[-1]
            # refresh in-distribution reference acceptance on the band just learned
            ref = [sample_problem(rng.choice(new_rungs), rng) for _ in range(300)]
            _, rst = correct_band(ck, tok, ref, verify, args, seed=args.seed + 500 + k)
            a_ref = rst["acc_rate"]
            if args.schedule == "adaptive":
                step = int(max(1, round(step * min(2.0, max(0.5, 0.9 / theta)))))
            rec["eval"] = evaluate(ck, tok, args)
        else:
            rec["stalled"] = step == 1   # rejected even at the smallest step
            step = max(1, int(step * 0.5))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps({k_: rec[k_] for k_ in rec if k_ != "eval"}), flush=True)
    log.close()

if __name__ == "__main__":
    main()
