import sys, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import model as M, data_hard as D
lr, n_layers, d, bs, steps = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
torch.manual_seed(0); rng = np.random.default_rng(0)
m = M.RoPETransformer(D.VOCAB, D.SEG_LEN, d=d, n_layers=n_layers)
opt = torch.optim.AdamW(m.parameters(), lr=lr)
t0 = time.time()
for step in range(1, steps + 1):
    tok, ans, *_ = D.make_batch(bs, 4, rng, p_kinds=(0, 1, 0))
    loss = F.cross_entropy(m(tok), ans)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 1000 == 0:
        print(f"lr {lr} L{n_layers} d{d} step {step} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
