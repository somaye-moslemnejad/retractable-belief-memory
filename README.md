# Retractable Belief Memory for Transformers

**Paper:** [Retractable Belief Memory: Exact In-Context Forgetting for Transformers](https://zenodo.org/records/25069543), Somaye Moslemnejad.

A transformer memory that can **exactly un-read** a source. When later context says
"source X was unreliable," the model's beliefs become identical to what they would
have been if X had never been seen. This isn't an approximate override; it's exact
by construction.

## Core idea

Beliefs are stored in Kalman **information form**. Every source `s` (a segment,
document or tool output) contributes a precision `λ_s` and an information vector
`η_s = λ_s · z_s`. Beliefs are plain sums:

```
Λ = Λ₀ + Σ_s keep_s · λ_s        η = η₀ + Σ_s keep_s · η_s
μ = η / Λ                         σ² = 1 / Λ
```

- **Retraction.** A later segment predicts gates `r[t,s] = σ(q_t · k_s / √d + b)`.
  `keep[t,s] = Π_{s<t'<t} (1 − r[t',s])`. With `keep_s = 0`, source `s` is gone exactly.
- **Why it's exact.** Each source's `(λ_s, η_s)` is computed only from that source:
  the write path never reads the belief memory. So no later contribution was
  "contaminated" by the retracted one.
- **Content routing.** A source writes mostly into the slot(s) it is about
  (softmax over slots scales its precision), so it barely disturbs other beliefs.
- **Uncertainty-aware reading.** Tokens attend to `[belief slots ; tokens]` with a
  penalty `−softplus(β)·log σ²`, so uncertain beliefs get less attention. When the
  only source for a fact is retracted, its slot falls back to the prior (high
  variance), and the model answers UNKNOWN.

## Files

| File | What it is |
|---|---|
| `model.py` | `RetractableBeliefMemory`, `BeliefReadLayer`, full model, baseline transformer |
| `data.py` | Synthetic benchmark: facts → retraction → question |
| `test_exact.py` | Proves retraction == never having seen the source |
| `train.py` | Trains both models, evaluates on 6 / 10 / 14 facts |
| `baseline_long.py` | Fairness check: baseline with 3× steps, lower LR |
| `data_hard.py` | Experiment 2: harder benchmark with counterfactual twins |
| `exp.py` | Experiment 2 runner (`--model belief\|seg_transformer\|noretract\|transformer\|rmt`) |
| `summarize.py` | Builds `results_hard/summary.md` from the per-seed JSON files |
| `jobs.txt` | The exact runs used for experiment 2 |
| `pilot/` | Baseline-tuning pilot runs (logs) |

```
pip install -r requirements.txt
python test_exact.py
python train.py --steps 4000
```

## Benchmark

Segments of 4 tokens: `[SRC_i KEY_k VAL_v SEP]` (fact), `[RETRACT SRC_i PAD SEP]`,
and the final `[QUERY KEY_k PAD SEP]`.

- **A, conflict (50%).** Two sources give different values for k; one is retracted. A *leak* means answering with the retracted value.
- **B, distractor (25%).** An unrelated source is retracted. This tests for over-forgetting.
- **C, orphan (25%).** The only source for k is retracted. The answer is UNKNOWN.

## Results (CPU, d=64, trained on 6 facts, 2,000 test examples)

| Model | Params | Steps | Acc @6 facts | Acc @10 | Acc @14 | Leak @6 |
|---|---|---|---|---|---|---|
| **Retractable belief** | 252K | 4,000 | **100%** | **100%** | **100%** | **0%** |
| Transformer | 210K | 4,000 | 26.5% | 25.2% | 23.9% | 1.9% |
| Transformer (3× steps) | 210K | 12,000 | 26.7% | 24.7% | 23.7% | 3.9% |

- Exactness test: max |Δμ| between "retracted" and "never seen" is about 1e-7 (float rounding).
- Learned gates: retract segment → target source **0.995**, → other sources **0.009**.
- The belief model solved the task by about step 1,000 and generalizes to 2.3× more facts than it saw in training.

## Honest caveats (read before claiming anything)

1. **The baseline is weak here, and that is not the main claim.** Small transformers
   learn associative recall slowly; with more data, more steps or tuning they would
   likely solve this task. The baseline mostly predicts UNKNOWN, so its low leak
   rate means nothing. The real claim is **exactness**: once a retraction gate
   fires, the information is provably gone. Plain attention cannot guarantee that.
2. **The task is synthetic and easy for this architecture.** It was designed to
   isolate the mechanism, so it says little about real language yet.
3. **The guarantee depends on the gate.** Retraction is exact *given* the gate; the
   gate itself is learned and can be wrong.
4. **Memory cost.** Per-source `(λ_s, η_s)` is stored, O(sources × slots × d). That's
   fine for documents and tool calls, but too much per token.
5. **No process noise** (forgetting over time). Adding it as a decay `γ^age` on both
   λ and η keeps retraction exact.

## Experiment 2: harder benchmark, stronger baseline, 3 seeds

`data_hard.py`, `exp.py`, `summarize.py`. Results: `results_hard/summary.md`.

**What changed from experiment 1**
- 2–3 sources can conflict on the queried key; several may be retracted.
- Every example has exactly 2 retractions (spares retract unrelated sources), so the model can't count them.
- 3 retraction phrasings, with the source id in different positions. One of them, `[SRC IS FALSE]`, starts like a fact.
- Long gaps: half of the retractions come at the very end.
- Trained on 4–8 facts, tested on 8 / 16 / 24.
- **New metric, counterfactual distance:** the total-variation distance between the model's answer distribution on the sequence and on the same sequence with every retracted source and retraction deleted. 0 means the model behaves exactly as if it had never seen them.
- Curriculum for all models: start with plain lookup, then phase retractions in over the first 30% of training.

**Getting a fair baseline (pilot runs in `pilot/`)**
- Token-level transformers (absolute positions, within-segment positions only, or RoPE; 3–5 layers; d = 64 or 128; LR 3e-4 to 3e-3; up to 10K steps) never learned even plain 4-fact key→value lookup on this CPU budget. They plateaued at about ln(4), i.e. guessing among the values present. A copy-test (loss 0.007) confirmed attention and positions work, so this is the known associative-recall plateau, not a bug.
- The fair baseline is therefore a **segment-level transformer**: the *same* per-segment encoder as the belief model, then a standard causal RoPE transformer over segments. It learns lookup quickly, so the only difference left is belief memory versus plain attention. It has slightly *more* parameters (275K vs 255K) and **3× the training steps**.
- Recurrent Memory Transformer: dropped. It was about 4× slower per step on CPU and still at 17% after 1,000 steps, so it couldn't be trained to a fair budget here.

**Results (mean ± std over 3 seeds, %)**

| Test length | Model | Steps | Accuracy | Conflict A | Lookup B | Orphan C | Leak | Counterfactual distance |
|---|---|---|---|---|---|---|---|---|
| 8 | **Retractable belief** | 4K | **100.0 ± 0.0** | 100.0 | 100.0 | 100.0 | **0.0** | **0.003** |
| 8 | Transformer (same encoder) | 12K | 49.9 ± 0.9 | 43.7 | 99.5 | 12.7 | 60.9 | 42.8 |
| 8 | Belief, gates off (ablation) | 4K | 44.4 ± 1.1 | 31.0 | 97.1 | 17.2 | 61.4 | 41.4 |
| 24 | **Retractable belief** | 4K | **99.9 ± 0.1** | 100.0 | 100.0 | 99.7 | **0.0** | **0.03** |
| 24 | Transformer (same encoder) | 12K | 45.1 ± 0.6 | 41.6 | 99.0 | 1.9 | 71.2 | 47.5 |
| 24 | Belief, gates off (ablation) | 4K | 43.7 ± 4.4 | 38.3 | 94.0 | 7.4 | 62.4 | 45.6 |

(16 facts: same pattern; see `results_hard/summary.md`.)

**What the results show**
1. **The transformer learned lookup but never learned retraction.** It is about 100% on case B but answers with a *retracted* value 61–71% of the time, and leaks more on longer inputs. Its conflict accuracy (about 44%) is roughly chance among 2–3 candidates. Its curve was flat from step 1,500 to 12,000.
2. **Retraction gates are the whole difference.** With the gates turned off, the belief model drops to the transformer's level (44%, about 61% leak). The memory alone doesn't explain the gain.
3. **Near-exact counterfactual behaviour.** The belief model's answers with and without the retracted sources differ by 0.00003–0.0004 (TV distance), against about 0.43–0.47 for the transformer.
4. **It learns fast and stays robust.** All 3 seeds reached 100% by step 1,000–1,500, held it at 3× the training length, and handled all three phrasings.

**Caveats specific to experiment 2**
- This is an **inductive-bias result in a small-compute regime.** A much larger transformer or far more data might learn retraction. We showed it did not at 275K parameters and 12K steps, not that it can't.
- The gate (retraction query · source key) suits retractions that name a source. Retractions that describe content ("the claim about the price was wrong") are untested.
- The phrasings are 3 fixed templates, not natural language.
- There is still no recurrent-memory baseline; that needs a GPU.

## Next steps to make this a paper

1. **Tuned strong baselines:** a transformer trained until it solves the task, plus
   Recurrent Memory Transformer. Then measure leak rate on *harder* cases: long gaps
   between fact and retraction, paraphrased retractions, many conflicting sources.
2. **Real setting:** add the layer to a small pretrained LM (e.g. a ~100M-param model),
   treating each retrieved document or tool output as a source. Test on
   multi-document QA with planted misinformation and on prompt-injection
   benchmarks ("tool output turned out to be malicious").
3. **Natural-language retractions:** "Ignore what the second article said."
4. **Calibration:** add the Gaussian NLL auxiliary loss and check that belief
   variance predicts errors.
5. **Novelty check:** search for "in-context unlearning", "information filter
   attention", "retractable memory", "source attribution memory".
