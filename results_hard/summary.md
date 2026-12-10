
### Test length: 8 facts (trained on 4-8)

| Model | Seeds | Steps | Accuracy | Conflict (A) | Lookup (B) | Orphan (C) | Leak rate | Counterfactual distance |
|---|---|---|---|---|---|---|---|---|
| Retractable belief | 3 | 4000 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Transformer (same encoder) | 3 | 12000 | 49.9 ± 0.9 | 43.7 ± 2.5 | 99.5 ± 0.6 | 12.7 ± 1.8 | 60.9 ± 0.4 | 42.8 ± 0.3 |
| Belief, gates off (ablation) | 3 | 4000 | 44.4 ± 1.1 | 31.0 ± 2.1 | 97.1 ± 4.0 | 17.2 ± 2.9 | 61.4 ± 1.7 | 41.4 ± 0.7 |

### Test length: 16 facts (trained on 4-8)

| Model | Seeds | Steps | Accuracy | Conflict (A) | Lookup (B) | Orphan (C) | Leak rate | Counterfactual distance |
|---|---|---|---|---|---|---|---|---|
| Retractable belief | 3 | 4000 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Transformer (same encoder) | 3 | 12000 | 48.3 ± 0.5 | 45.0 ± 0.9 | 100.0 ± 0.0 | 1.0 ± 0.8 | 69.6 ± 0.8 | 44.8 ± 0.4 |
| Belief, gates off (ablation) | 3 | 4000 | 44.9 ± 3.1 | 33.2 ± 2.7 | 96.0 ± 5.7 | 13.9 ± 2.3 | 61.6 ± 0.6 | 41.4 ± 1.6 |

### Test length: 24 facts (trained on 4-8)

| Model | Seeds | Steps | Accuracy | Conflict (A) | Lookup (B) | Orphan (C) | Leak rate | Counterfactual distance |
|---|---|---|---|---|---|---|---|---|
| Retractable belief | 3 | 4000 | 99.9 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Transformer (same encoder) | 3 | 12000 | 45.1 ± 0.6 | 41.6 ± 1.0 | 99.0 ± 0.7 | 1.9 ± 0.3 | 71.2 ± 0.4 | 47.5 ± 1.0 |
| Belief, gates off (ablation) | 3 | 4000 | 43.7 ± 4.4 | 38.3 ± 4.0 | 94.0 ± 8.5 | 7.4 ± 1.7 | 62.4 ± 0.5 | 45.6 ± 2.0 |

Params: Retractable belief 255K, Belief, gates off (ablation) 255K, Transformer (same encoder) 275K
Values are % (mean ± std over seeds). Counterfactual distance = total-variation distance x100 between answer distributions with vs. without the retracted sources.