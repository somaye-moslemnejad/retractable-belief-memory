"""Fairness check: give the standard transformer 3x the training steps and a lower LR."""
import json
import torch
import train
from model import BaselineTransformer
from data import VOCAB, SEG_LEN

torch.manual_seed(0)
m = BaselineTransformer(VOCAB, max_len=16 * SEG_LEN)
train.train(m, 12000, 6, 1e-3, 128, 0)
res = {f"facts={f}": train.evaluate(m, f) for f in (6, 10, 14)}
print(json.dumps(res, indent=2))
json.dump(res, open("results_baseline_long.json", "w"), indent=2)
