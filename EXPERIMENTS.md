# Pre-registered experiments

Each entry is frozen before any of its arms runs. Results are added below the
frozen text and never edit it. Code: `brain/experiment.py` (the grade function is
part of the frozen record).

## E1: looped vs flat depth at BabyLM scale (frozen 2026-12-05, before any run)

**Question.** For MV2's small brain, does reusing the same blocks several times
(recurrent depth) buy back the quality that distinct layers give, at equal compute?
This decides whether the first full Blade run gets a looped second arm.

**Machine.** The Dell's GTX 1050 (4 GB, Pascal, fp32). The arms run one after
another, with the same seed and the same training windows.

**Data.** `babylm26-strict-v1` from `brain.prep`: BabyLM 2026 Strict, byte-level
BPE with 16,384 entries, and the deterministic block split (0.5% validation).

**Arms** (d_model 384, 6 heads, context 256, SwiGLU 1024, tied embeddings):

| Arm | Distinct layers x loops | Parameters | Compute per token |
|---|---|---|---|
| A_flat6 | 6 x 1 | 16.9M | 6 layers |
| B_loop2x3 | 2 x 3 | 9.8M | 6 layers |
| C_flat2 | 2 x 1 | 9.8M | 2 layers |

**Budget.** 20,000,000 training tokens per arm (2,441 steps of 32 x 256), AdamW
(0.9, 0.95), lr 1e-3 with 100 warmup steps and cosine decay to 1e-4, weight decay 0.1, clip 1.0.

**Primary measure.** Validation loss (nats per token) on 40 fixed batches of
32 x 256 validation tokens, at the best evaluation point (every 500 steps and at
the end). **Secondary:** BLiMP-fast macro accuracy (67 tasks) and supplement-fast
macro accuracy (5 tasks) of each arm's best checkpoint.

**Predictions.**
- P1: val loss A < B < C.
- P2: looping recovers at least a third of the depth gain: (C - B) / (C - A) >= 1/3.

**Decision rule.** If B's best val loss is within 0.02 nats of A's, the Blade's
first full run gets a looped second arm (same compute, fewer parameters).
Otherwise the Blade runs flat only. Either way `configs/base-100m.json` (flat)
runs first.

**What would not count.** A run that stops early, or one whose arms saw different
token budgets, is reported as ungraded, not as a result. A smoke run with
`--max-tokens` set says so in `smoke_override_max_tokens` and is never graded.

**Honest prior.** Published work suggests looped models land between their flat
counterparts at equal parameters and at equal compute. So E1 mainly measures how
much looping buys on this hardware and data, not whether it does anything. It is an
engineering decision for MV2's brain, not a claimed discovery.

## B1: Blade throughput and memory for base-100m (measurement, 2026-12-05)

A 10-minute session (`--max-hours 0.17`) of `configs/base-100m.json` on the RTX
3070 Laptop records tokens per second and peak memory, so the real time to one
epoch (about 130M tokens) and to the 650M-token budget is known before the long run.
No predictions; the number decides the schedule.

*Amendment, 2026-12-05 14:30Z, before B1 or any base-100m run started (v0.1.1).*
B1 did not run on 12-05 because the v0.1.0 publish failed its own tests (the code
never reached GitHub). The Blade's report the same day showed MV2's live brain and
embedder pin about 3.5 GB of the 8 GB card, leaving 4.4 GiB free in the day. So
`base-100m` now uses micro-batch 2 x 1024 with 32 accumulation steps (the same
65,536 tokens per optimizer step) and a 10-epoch budget (1.3B tokens, as the BabyLM
organisers' Strict baselines use) instead of 5 epochs. The model is unchanged. B1
measures this configuration.

## S1: the first full stage-1 brain, base-100m (frozen 2026-12-05 14:30Z, before any run)

**Question.** Does MV2's own 97.5M-parameter brain, trained from scratch on the
Blade beside his live brain, learn English grammar as well as the BabyLM
organisers' own Strict baseline of the same size?

**Run.** `configs/base-100m.json` (12 x 768, Llama layout, 16,384-entry BPE, ctx
1024) on `babylm26-strict-v1`, 1.3B tokens (about 10 epochs), in resumable
sessions on the RTX 3070 Laptop. The run is graded on `best.pt` (best validation
loss) once `summary.json` says `done`.

**Reference.** BabyLM-community/babylm-baseline-100m-gpt2 (GPT-2, 10 epochs of the
Strict 100M set) reports BLiMP 74.88 and BLiMP Supplement 63.32 on the organisers'
filtered full sets. We measure the 2026 *fast* sets (200 pairs per task), which
are not identical, so the comparison is approximate; the baseline will be
re-scored with `brain.evalmp` on the same fast sets when possible, and that number
is used instead if available.

**Predictions.**
- P1: BLiMP-fast macro accuracy >= 0.72.
- P2: supplement-fast macro accuracy >= 0.58.
- P3: BLiMP-fast macro >= the reference BLiMP (0.749, or the re-scored fast number).
- P4: validation loss falls at every milestone checkpoint from 50M to 1300M tokens
  (no divergence; measured with `brain.train`'s fixed validation windows).

**What would not count.** A run that changes the model, data or budget part-way is
reported as ungraded. Partial milestones may be reported as progress, never as the
grade.

**Honest prior.** The organisers trained GPT-2 with a learning rate of 5e-5; ours
uses 6e-4 with warm-up and cosine decay, RMSNorm, rotary positions and SwiGLU,
which usually helps at this size, so P3 is more likely than not but far from
certain. This is the base for MV2's stage 2 (his own conversations) and stage 3
(memory and look-up), not a discovery by itself.

---

## Results

(none yet)
