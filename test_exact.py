"""Checks the core guarantee: retracting a source == never having read it."""
import numpy as np
import torch
from data import make_batch, VOCAB, SEG_LEN
from model import RetractableBeliefModel

torch.manual_seed(0)
model = RetractableBeliefModel(VOCAB, SEG_LEN).eval()
tokens, *_ = make_batch(8, 6, np.random.default_rng(0))
B, S, _ = tokens.shape
drop = 2  # source segment to remove

with torch.no_grad():
    # (1) full sequence, source `drop` retracted (keep = 0), everything else kept
    keep = torch.tril(torch.ones(S, S), -1).expand(B, S, S).clone()
    keep[:, :, drop] = 0
    _, st1 = model(tokens, force_keep=keep, return_state=True)

    # (2) same sequence with that segment physically deleted
    tokens2 = torch.cat([tokens[:, :drop], tokens[:, drop + 1:]], 1)
    keep2 = torch.tril(torch.ones(S - 1, S - 1), -1).expand(B, S - 1, S - 1)
    _, st2 = model(tokens2, force_keep=keep2, return_state=True)

err_mu = (st1["mu"] - st2["mu"]).abs().max().item()
err_lv = (st1["logvar"] - st2["logvar"]).abs().max().item()
print(f"max |mu diff| = {err_mu:.2e}   max |logvar diff| = {err_lv:.2e}")
assert err_mu < 1e-5 and err_lv < 1e-5
print("PASS: retraction is exact (belief identical to never having seen the source)")
