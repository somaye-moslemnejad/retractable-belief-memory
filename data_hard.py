"""Harder retraction benchmark.

Differences from data.py:
  * 2-3 sources can conflict on the queried key; several may be retracted.
  * Every example has exactly 2 retraction segments (unused ones retract
    unrelated "distractor" sources), so the model cannot count retractions.
  * 3 retraction phrasings, with the source id in different positions:
        [RETRACT, SRC, PAD,   SEP]
        [SRC,     IS,  FALSE, SEP]   (starts like a fact segment!)
        [IGNORE,  PAD, SRC,   SEP]
  * Long gaps: half of the retractions are placed at the very end.
  * Variable length: train on 4-8 facts, test on 8 / 16 / 24 facts.
  * Counterfactual twin: the same sequence with every retracted source AND
    every retraction segment deleted. An ideal model gives the same answer
    distribution on both; the distance between them measures leakage
    beyond just the argmax answer.

Kinds:
  A conflict    c in {2,3} sources for k, c-1 retracted -> answer the survivor
  B distractor  1 source for k, 2 unrelated sources retracted -> answer it
  C orphan      c in {1,2} sources for k, all retracted -> UNKNOWN
"""
import numpy as np
import torch

PAD, SEP, RETRACT, QUERY, UNK, IS, FALSE, IGNORE = range(8)
N_SRC, N_KEY, N_VAL = 32, 8, 16
SRC0 = 8
KEY0 = SRC0 + N_SRC
VAL0 = KEY0 + N_KEY
VOCAB = VAL0 + N_VAL
SEG_LEN = 4
N_RET = 2
KINDS = ("A", "B", "C")


def _retract_seg(src_tok, rng):
    t = rng.integers(3)
    if t == 0:
        return [RETRACT, src_tok, PAD, SEP]
    if t == 1:
        return [src_tok, IS, FALSE, SEP]
    return [IGNORE, PAD, src_tok, SEP]


def make_batch(batch_size, n_facts, rng, p_kinds=(0.5, 0.25, 0.25)):
    assert 4 <= n_facts <= N_SRC
    S = n_facts + N_RET + 1
    tokens = np.zeros((batch_size, S, SEG_LEN), dtype=np.int64)
    cf_tokens = np.zeros((batch_size, S - 2 * N_RET, SEG_LEN), dtype=np.int64)
    answer = np.zeros(batch_size, dtype=np.int64)
    leak = np.full((batch_size, 2), -1, dtype=np.int64)
    kind = np.zeros(batch_size, dtype=np.int64)

    for b in range(batch_size):
        srcs = rng.choice(N_SRC, n_facts, replace=False)
        k = rng.integers(N_KEY)
        keys = rng.choice([x for x in range(N_KEY) if x != k], n_facts)
        vals = rng.integers(N_VAL, size=n_facts)
        kd = rng.choice(3, p=p_kinds)

        if kd == 0:
            c = rng.integers(2, 4)
            pos = rng.choice(n_facts, c, replace=False)
            vals[pos] = rng.choice(N_VAL, c, replace=False)
            keys[pos] = k
            survivor = pos[0]
            drop = list(pos[1:])
            ans = VAL0 + vals[survivor]
        elif kd == 1:
            pos = rng.choice(n_facts, 1)
            keys[pos] = k
            drop = []
            ans = VAL0 + vals[pos[0]]
        else:
            c = rng.integers(1, 3)
            pos = rng.choice(n_facts, c, replace=False)
            vals[pos] = rng.choice(N_VAL, c, replace=False)
            keys[pos] = k
            drop = list(pos)
            ans = UNK
        for i, d in enumerate(drop):
            leak[b, i] = VAL0 + vals[d]
        # fill up to N_RET retractions with unrelated sources
        others = [x for x in range(n_facts) if x not in set(pos)]
        drop += list(rng.choice(others, N_RET - len(drop), replace=False))

        facts = [[SRC0 + srcs[f], KEY0 + keys[f], VAL0 + vals[f], SEP] for f in range(n_facts)]
        # each retraction gets an insertion point after its source (or at the end)
        inserts = []
        for d in drop:
            at = n_facts if rng.random() < 0.5 else rng.integers(d + 1, n_facts + 1)
            inserts.append((at, rng.random(), _retract_seg(SRC0 + srcs[d], rng)))
        inserts.sort(key=lambda x: (x[0], x[1]))
        seq, j = [], 0
        for f in range(n_facts + 1):
            while j < len(inserts) and inserts[j][0] == f:
                seq.append(inserts[j][2]); j += 1
            if f < n_facts:
                seq.append(facts[f])
        query = [QUERY, KEY0 + k, PAD, SEP]
        tokens[b] = seq + [query]
        cf_tokens[b] = [facts[f] for f in range(n_facts) if f not in set(drop)] + [query]
        answer[b], kind[b] = ans, kd

    t = torch.from_numpy
    return t(tokens), t(answer), t(leak), t(kind), t(cf_tokens)
