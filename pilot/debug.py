import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import model as M, data_hard as D
torch.manual_seed(0); rng = np.random.default_rng(0)
# Test 1: can it copy the query key (3 tokens back)? Trivial if attention + positions work.
m = M.RoPETransformer(D.VOCAB, D.SEG_LEN, n_layers=2)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
for step in range(300):
    tok, *_ = D.make_batch(64, 4, rng, p_kinds=(0, 1, 0))
    loss = F.cross_entropy(m(tok), tok[:, -1, 1])
    opt.zero_grad(); loss.backward(); opt.step()
print("copy query key: loss", round(loss.item(), 3))
# Test 2: does the output at the last position depend on earlier tokens at all?
m.eval()
tok, *_ = D.make_batch(2, 4, rng, p_kinds=(0, 1, 0))
a = m(tok); tok2 = tok.clone(); tok2[:, 0, 2] = D.VAL0 + (tok2[:, 0, 2] - D.VAL0 + 1) % 16
print("output changes when an early value changes:", (a - m(tok2)).abs().max().item())
