"""Run one model on the harder benchmark.

python exp.py --model belief --seed 0 --steps 6000 --out results_hard/belief_s0.json

Models: belief | noretract | transformer | rmt
Training: 4-8 facts per batch (random). Testing: 8, 16, 24 facts.
Metrics per test length:
  acc, acc_A/B/C  accuracy (per kind)
  leak            P(answer is a retracted value | kind A or C)
  cf_tv           total-variation distance between the answer distribution on the
                  sequence and on its counterfactual twin (retracted sources and
                  retraction segments deleted). 0 = behaves exactly as if the
                  retracted sources had never been seen.
  cf_agree        P(same argmax answer on sequence and counterfactual)
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import data_hard as D
import model as M

MODELS = {
    "belief": lambda: M.RetractableBeliefModel(D.VOCAB, D.SEG_LEN),
    "noretract": lambda: M.BeliefNoRetract(D.VOCAB, D.SEG_LEN),
    "transformer": lambda: M.RoPETransformer(D.VOCAB, D.SEG_LEN),
    "rmt": lambda: M.RecurrentMemoryTransformer(D.VOCAB, D.SEG_LEN),
    "seg_transformer": lambda: M.SegmentTransformer(D.VOCAB, D.SEG_LEN),
}


@torch.no_grad()
def evaluate(model, n_facts, n=1500, seed=1000, bs=250):
    model.eval()
    rng = np.random.default_rng(seed + n_facts)
    rows = []
    for _ in range(n // bs):
        tok, ans, leak, kind, cf = D.make_batch(bs, n_facts, rng)
        p, pcf = model(tok).softmax(-1), model(cf).softmax(-1)
        pred = p.argmax(-1)
        rows.append(dict(
            correct=(pred == ans), kind=kind,
            leaked=((pred[:, None] == leak) & (leak >= 0)).any(-1),
            has_leak=(leak >= 0).any(-1),
            tv=0.5 * (p - pcf).abs().sum(-1),
            agree=(pred == pcf.argmax(-1))))
    cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    out = {"acc": cat["correct"].float().mean().item()}
    for i, k in enumerate(D.KINDS):
        m = cat["kind"] == i
        out[f"acc_{k}"] = cat["correct"][m].float().mean().item()
    out["leak"] = cat["leaked"][cat["has_leak"]].float().mean().item()
    out["cf_tv"] = cat["tv"].mean().item()
    out["cf_agree"] = cat["agree"].float().mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--test", type=int, nargs="+", default=[8, 16, 24])
    ap.add_argument("--curriculum", type=float, default=0.3,
                    help="fraction of steps over which retraction examples are phased in (0 = off)")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = MODELS[a.model]()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=a.warmup)
    t0, curve = time.time(), []
    for step in range(1, a.steps + 1):
        # curriculum: start with plain lookup (kind B), phase in A and C
        f = 1.0 if a.curriculum <= 0 else min(1.0, step / (a.curriculum * a.steps))
        p = (0.5 * f, 1 - 0.75 * f, 0.25 * f)
        tok, ans, *_ = D.make_batch(a.bs, int(rng.integers(4, 9)), rng, p_kinds=p)
        loss = F.cross_entropy(model(tok), ans)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0 or step == a.steps:
            ev = evaluate(model, 8, n=500)
            curve.append({"step": step, "loss": loss.item(), "acc8": ev["acc"]})
            print(f"{a.model} s{a.seed} step {step} loss {loss.item():.3f} "
                  f"acc@8 {ev['acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    res = {"model": a.model, "seed": a.seed, "steps": a.steps, "lr": a.lr, "curriculum": a.curriculum,
           "params": sum(p.numel() for p in model.parameters()),
           "train_time_s": time.time() - t0, "curve": curve,
           "test": {str(n): evaluate(model, n) for n in a.test}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res["test"], indent=1))


if __name__ == "__main__":
    main()
