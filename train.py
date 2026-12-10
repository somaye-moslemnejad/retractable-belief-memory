"""Train the retractable-belief model and a standard transformer; compare.

python train.py --steps 4000
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
from data import make_batch, VOCAB, SEG_LEN, KINDS
from model import RetractableBeliefModel, BaselineTransformer


@torch.no_grad()
def evaluate(model, n_facts, n=2000, seed=123):
    model.eval()
    tokens, ans, leak, kind, _ = make_batch(n, n_facts, np.random.default_rng(seed))
    pred = model(tokens).argmax(-1)
    out = {"acc": (pred == ans).float().mean().item()}
    for i, k in enumerate(KINDS):
        m = kind == i
        out[f"acc_{k}"] = (pred[m] == ans[m]).float().mean().item()
    m = leak >= 0
    out["leak_rate"] = (pred[m] == leak[m]).float().mean().item()  # answered with retracted value
    model.train()
    return out


def train(model, steps, n_facts, lr, bs, seed):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, steps + 1):
        tokens, ans, *_ = make_batch(bs, n_facts, rng)
        loss = F.cross_entropy(model(tokens), ans)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            ev = evaluate(model, n_facts, n=500)
            print(f"  step {step:5d} loss {loss.item():.3f} acc {ev['acc']:.3f} "
                  f"leak {ev['leak_rate']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--n_facts", type=int, default=6)
    ap.add_argument("--test_facts", type=int, nargs="+", default=[6, 10, 14])
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    models = {
        "retractable_belief": RetractableBeliefModel(VOCAB, SEG_LEN),
        "baseline_transformer": BaselineTransformer(VOCAB, max_len=(max(args.test_facts) + 2) * SEG_LEN),
    }
    results = {}
    for name, model in models.items():
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n== {name} ({n_params/1e3:.0f}K params) ==")
        train(model, args.steps, args.n_facts, args.lr, args.bs, args.seed)
        results[name] = {"params": n_params,
                         **{f"facts={f}": evaluate(model, f) for f in args.test_facts}}
        torch.save(model.state_dict(), f"{name}.pt")

    # interpretability: how strongly does the retract segment hit the right source?
    m = models["retractable_belief"].eval()
    with torch.no_grad():
        tokens, _, _, _, rpos = make_batch(1000, args.n_facts, np.random.default_rng(7))
        _, st = m(tokens, return_state=True)
        r = st["r"]
        ret_seg = (tokens[:, :, 0] == 2).float().argmax(1)          # index of RETRACT segment
        rows = r[torch.arange(len(r)), ret_seg]                     # gates emitted by it
        target = rows[torch.arange(len(r)), rpos]
        mask = torch.ones_like(rows, dtype=torch.bool)
        mask[torch.arange(len(r)), rpos] = False
        mask &= torch.arange(rows.size(1))[None] < ret_seg[:, None]
        results["retraction_gates"] = {"on_target_source": target.mean().item(),
                                       "on_other_sources": rows[mask].mean().item()}

    print("\n" + json.dumps(results, indent=2))
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
