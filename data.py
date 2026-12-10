"""Synthetic benchmark: facts from sources, a retraction, then a question.

Every example is a list of 4-token segments:
  fact     [SRC_i, KEY_k, VAL_v, SEP]   "source i says key k = v"
  retract  [RETRACT, SRC_i, PAD, SEP]   "source i was unreliable, forget it"
  query    [QUERY, KEY_k, PAD, SEP]     "what is key k?"  (always the last segment)

Three kinds of example:
  A (conflict)   two sources give different values for k; one is retracted.
                 Answer = the other value. Answering the retracted value = a "leak".
  B (distractor) one source gives k; an unrelated source is retracted.
                 Answer = that value (tests that the model does not over-forget).
  C (orphan)     the only source for k is retracted. Answer = UNKNOWN.
"""
import numpy as np
import torch

PAD, SEP, RETRACT, QUERY, UNK = 0, 1, 2, 3, 4
N_SRC, N_KEY, N_VAL = 16, 8, 16
SRC0 = 5
KEY0 = SRC0 + N_SRC
VAL0 = KEY0 + N_KEY
VOCAB = VAL0 + N_VAL
SEG_LEN = 4
KINDS = ("A", "B", "C")


def make_batch(batch_size, n_facts, rng, p_kinds=(0.5, 0.25, 0.25)):
    assert 3 <= n_facts <= N_SRC
    S = n_facts + 2
    tokens = np.zeros((batch_size, S, SEG_LEN), dtype=np.int64)
    answer = np.zeros(batch_size, dtype=np.int64)
    leak = np.full(batch_size, -1, dtype=np.int64)    # retracted value token (A and C)
    kind = np.zeros(batch_size, dtype=np.int64)
    retracted_pos = np.zeros(batch_size, dtype=np.int64)  # segment index of retracted source

    for b in range(batch_size):
        srcs = rng.choice(N_SRC, n_facts, replace=False)
        k = rng.integers(N_KEY)
        other_keys = [x for x in range(N_KEY) if x != k]
        keys = rng.choice(other_keys, n_facts)
        vals = rng.integers(N_VAL, size=n_facts)
        kd = rng.choice(3, p=p_kinds)

        if kd == 0:  # A: conflict
            i, j = rng.choice(n_facts, 2, replace=False)
            v1, v2 = rng.choice(N_VAL, 2, replace=False)
            keys[i], keys[j], vals[i], vals[j] = k, k, v1, v2
            drop, keep = (i, j) if rng.random() < 0.5 else (j, i)
            ans, lk = VAL0 + vals[keep], VAL0 + vals[drop]
        elif kd == 1:  # B: retract a distractor
            i = rng.integers(n_facts)
            keys[i] = k
            drop = rng.choice([x for x in range(n_facts) if x != i])
            ans, lk = VAL0 + vals[i], -1
        else:  # C: retract the only source
            i = rng.integers(n_facts)
            keys[i] = k
            drop = i
            ans, lk = UNK, VAL0 + vals[i]

        segs = [[SRC0 + srcs[f], KEY0 + keys[f], VAL0 + vals[f], SEP] for f in range(n_facts)]
        # retraction goes somewhere after the retracted source
        ins = rng.integers(drop + 1, n_facts + 1)
        segs.insert(ins, [RETRACT, SRC0 + srcs[drop], PAD, SEP])
        segs.append([QUERY, KEY0 + k, PAD, SEP])

        tokens[b] = segs
        answer[b], leak[b], kind[b], retracted_pos[b] = ans, lk, kd, drop

    t = lambda a: torch.from_numpy(a)
    return t(tokens), t(answer), t(leak), t(kind), t(retracted_pos)
