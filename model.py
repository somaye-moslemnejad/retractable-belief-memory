"""Retractable belief memory for transformers.

Core idea: keep beliefs in Kalman *information form*. Each source s (here: each
segment) contributes a precision lam_s and an information vector eta_s = lam_s * z_s.
Beliefs are plain sums:

    Lambda = Lambda_0 + sum_s keep_s * lam_s
    eta    = eta_0    + sum_s keep_s * eta_s
    mu     = eta / Lambda,   var = 1 / Lambda

Because contributions are summed (not mixed), retracting source s (keep_s = 0)
gives *exactly* the belief you would have had if s had never been read.
That guarantee requires each source's contribution to depend only on that
source, so the write path never reads the belief memory (it is "belief-free").

Retraction gates keep_s are predicted by later segments: segment t emits a
query, every earlier source has a key, r[t, s] = sigmoid(q_t . k_s / sqrt(d) + b).
keep[t, s] = prod_{s < t' < t} (1 - r[t', s]).

Reading: tokens attend to [belief slots ; own tokens], with an uncertainty
penalty -softplus(beta) * log var on belief slots, so uncertain beliefs get
less attention.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RetractableBeliefMemory(nn.Module):
    def __init__(self, d, n_slots):
        super().__init__()
        self.d = d
        self.slot_q = nn.Parameter(torch.randn(n_slots, d) * 0.02)
        self.write_k = nn.Linear(d, d)
        self.write_v = nn.Linear(d, d)
        self.ev_mean = nn.Linear(d, d)
        self.ev_logvar = nn.Linear(d, d)
        self.prior_mu = nn.Parameter(torch.zeros(n_slots, d))
        self.prior_logvar = nn.Parameter(torch.zeros(n_slots, d))
        self.route = nn.Linear(d, n_slots)    # which slot(s) a source writes into
        self.src_key = nn.Linear(d, d)
        self.retract_q = nn.Linear(d, d)
        self.retract_bias = nn.Parameter(torch.tensor(-4.0))  # default: retract nothing

    def evidence(self, h):
        """h: (N, L, d) segment encodings -> per-source lam, eta (N, M, d), key, query (N, d)."""
        att = torch.einsum("md,nld->nml", self.slot_q, self.write_k(h)) / math.sqrt(self.d)
        ctx = att.softmax(-1) @ self.write_v(h)
        z = self.ev_mean(ctx)
        logvar = self.ev_logvar(ctx).clamp(-6, 6)
        pooled = h.mean(1)
        # content-based routing: a source mostly writes into the slot(s) it is about;
        # precision elsewhere is ~0, so it barely disturbs other beliefs
        a = self.route(pooled).softmax(-1).unsqueeze(-1)       # N,M,1
        lam = a * torch.exp(-logvar)
        return lam, lam * z, self.src_key(pooled), self.retract_q(pooled)

    def retraction_gates(self, q, k):
        """q, k: (B, S, d). Returns r (B, S, S): r[b, t, s] = P(segment t retracts source s)."""
        S = q.size(1)
        logits = q @ k.transpose(1, 2) / math.sqrt(self.d) + self.retract_bias
        later = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device), -1)  # t > s
        return torch.sigmoid(logits) * later

    @staticmethod
    def keep_matrix(r):
        """keep[b, t, s]: how much of source s survives in the belief read by segment t.
        Includes s < t only; retractions from segments t' with s < t' < t."""
        S = r.size(1)
        log1m = torch.log1p(-r.clamp(max=1 - 1e-6))           # (B, t', s)
        excl = torch.cumsum(log1m, 1) - log1m                  # sum over t' < t
        visible = torch.tril(torch.ones(S, S, dtype=torch.bool, device=r.device), -1)
        return torch.exp(excl) * visible

    def beliefs(self, lam, eta, keep):
        """lam, eta: (B, S, M, d); keep: (B, T, S) -> mu, logvar: (B, T, M, d)."""
        prior_prec = torch.exp(-self.prior_logvar)
        Lam = prior_prec + torch.einsum("bts,bsmd->btmd", keep, lam)
        Eta = prior_prec * self.prior_mu + torch.einsum("bts,bsmd->btmd", keep, eta)
        return Eta / Lam, -torch.log(Lam)


class BeliefReadLayer(nn.Module):
    """Pre-norm transformer layer whose attention also sees belief slots."""

    def __init__(self, d, n_heads):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.ln1, self.ln_b, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.bkv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.beta = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x, mu, logvar):
        N, L, D = x.shape
        M = mu.size(1)
        split = lambda t: t.view(N, -1, self.h, self.dk).transpose(1, 2)
        q, k, v = map(split, self.qkv(self.ln1(x)).chunk(3, -1))
        bk, bv = map(split, self.bkv(self.ln_b(mu)).chunk(2, -1))
        scores = q @ torch.cat([bk, k], 2).transpose(-2, -1) / math.sqrt(self.dk)
        head_lv = logvar.view(N, M, self.h, self.dk).mean(-1).transpose(1, 2)    # N,h,M
        pen = F.softplus(self.beta).view(1, -1, 1) * head_lv
        scores = scores + torch.cat([-pen, pen.new_zeros(N, self.h, L)], -1).unsqueeze(2)
        y = (scores.softmax(-1) @ torch.cat([bv, v], 2)).transpose(1, 2).reshape(N, L, D)
        x = x + self.out(y)
        return x + self.ffn(self.ln2(x))


class RetractableBeliefModel(nn.Module):
    def __init__(self, vocab, seg_len, d=64, n_heads=4, n_slots=16, n_enc=2, n_read=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seg_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_enc, enable_nested_tensor=False)   # belief-free (write path)
        self.memory = RetractableBeliefMemory(d, n_slots)
        self.read = nn.ModuleList(BeliefReadLayer(d, n_heads) for _ in range(n_read))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens, force_keep=None, return_state=False):
        """tokens: (B, S, L). Predicts the answer at the last token of the last segment."""
        B, S, L = tokens.shape
        h = self.encoder(self.emb(tokens).view(B * S, L, -1) + self.pos)
        lam, eta, key, rq = self.memory.evidence(h)
        M, D = lam.shape[1:]
        lam, eta = lam.view(B, S, M, D), eta.view(B, S, M, D)
        r = self.memory.retraction_gates(rq.view(B, S, D), key.view(B, S, D))
        keep = self.memory.keep_matrix(r) if force_keep is None else force_keep
        # only the final (query) segment needs to read beliefs for this task
        mu, logvar = self.memory.beliefs(lam, eta, keep[:, -1:])
        x = h.view(B, S, L, D)[:, -1]
        for layer in self.read:
            x = layer(x, mu[:, 0], logvar[:, 0])
        logits = self.head(self.ln_f(x[:, -1]))
        if return_state:
            return logits, dict(r=r, keep=keep, lam=lam, eta=eta, mu=mu, logvar=logvar)
        return logits


class BaselineTransformer(nn.Module):
    """Standard causal transformer over the flattened sequence."""

    def __init__(self, vocab, max_len, d=64, n_heads=4, n_layers=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        B, S, L = tokens.shape
        x = self.emb(tokens.view(B, S * L)) + self.pos[: S * L]
        mask = nn.Transformer.generate_square_subsequent_mask(S * L, device=x.device)
        x = self.tf(x, mask=mask, is_causal=True)
        return self.head(self.ln_f(x[:, -1]))


class SegmentPosTransformer(nn.Module):
    """Standard causal transformer, tuned for this task: positions only *within*
    a segment (no absolute position across the sequence, i.e. NoPE + causal mask),
    so it is not handicapped on test lengths longer than training."""

    def __init__(self, vocab, seg_len, d=64, n_heads=4, n_layers=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seg_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        B, S, L = tokens.shape
        x = (self.emb(tokens) + self.pos).view(B, S * L, -1)
        mask = nn.Transformer.generate_square_subsequent_mask(S * L, device=x.device)
        x = self.tf(x, mask=mask, is_causal=True)
        return self.head(self.ln_f(x[:, -1]))


class RecurrentMemoryTransformer(nn.Module):
    """RMT-style baseline: M memory tokens are processed together with each
    segment and the updated memory is passed on to the next segment."""

    def __init__(self, vocab, seg_len, d=64, n_heads=4, n_layers=5, n_mem=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seg_len, d) * 0.02)
        self.mem0 = nn.Parameter(torch.randn(n_mem, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.M = n_mem

    def forward(self, tokens):
        B, S, L = tokens.shape
        mem = self.mem0.expand(B, -1, -1)
        x = self.emb(tokens) + self.pos
        for s in range(S):
            y = self.tf(torch.cat([mem, x[:, s]], 1))
            mem = y[:, : self.M]
        return self.head(self.ln_f(y[:, -1]))


class BeliefNoRetract(RetractableBeliefModel):
    """Ablation: identical architecture, but retraction gates are disabled."""

    def forward(self, tokens, **kw):
        B, S, _ = tokens.shape
        keep = torch.tril(torch.ones(S, S, device=tokens.device), -1).expand(B, S, S)
        return super().forward(tokens, force_keep=keep, **kw)


def _rope(x, base=10000.0):
    """Rotary position embedding on (B, h, T, dk)."""
    T, dk = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, dk, 2, device=x.device).float() / dk))
    ang = torch.arange(T, device=x.device).float()[:, None] * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class RoPEBlock(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(_rope(q), _rope(k), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        return x + self.ffn(self.ln2(x))


class RoPETransformer(nn.Module):
    """Modern standard causal transformer (pre-norm, rotary positions, as in most LLMs)."""

    def __init__(self, vocab, seg_len, d=64, n_heads=4, n_layers=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(RoPEBlock(d, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        B, S, L = tokens.shape
        x = self.emb(tokens.view(B, S * L))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x[:, -1]))


class SegmentTransformer(nn.Module):
    """Strongest fair baseline: the SAME per-segment encoder as the belief model,
    then a standard causal transformer (rotary positions) over segment vectors.
    The only difference from the belief model is the memory: plain attention
    instead of retractable information-form beliefs."""

    def __init__(self, vocab, seg_len, d=64, n_heads=4, n_enc=2, n_layers=3):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seg_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_enc, enable_nested_tensor=False)
        self.proj = nn.Linear(seg_len * d, d)
        self.blocks = nn.ModuleList(RoPEBlock(d, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        B, S, L = tokens.shape
        h = self.encoder(self.emb(tokens).view(B * S, L, -1) + self.pos)
        x = self.proj(h.reshape(B, S, -1))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x[:, -1]))
