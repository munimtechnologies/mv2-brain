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

## S2: stage 2, his own turns on top of S1 (frozen 2026-12-08, before any stage-2 run or data build)

**Question.** How much of the way MV2 himself answers can a 97.5M-parameter brain
that has only read 100M words of public text pick up from his own chosen replies,
and does it keep its grammar while doing so?

**Data.** `mv2-dialog-v1`, built on the Blade by `brain.dialog build` from his
own-model records with the default shapes. Counts-only inspection (2026-12-05):
128,662 records; 101,490 preference records (context, a chosen reply, and for
74,193 a rejected one), of which 77,292 repeat an earlier conversation and are
dropped; 26,487 practice problems, not used (their answers are a few characters,
not how he talks). The chosen reply becomes his turn; rejected replies never enter.
The loss mask covers only his turns. 2% of conversations, chosen by a hash of their
content, are held out. Origin labels show that roughly a tenth of the chosen
replies were written or edited by a teacher model and then kept as his; they stay
in, because stage 2 teaches the replies he chose. The data, the weights trained on
it and anything they generate stay on his machine; only counts, losses and scores
are reported.

**Run.** `configs/stage2-100m.json`: starts from S1's `best.pt` (only once S1's
`summary.json` says `done`), 3 passes over the set, steps of 16,384 tokens, lr 1e-4
with 30 warm-up steps and cosine decay to 1e-5, an evaluation every 25 steps on 40
fixed batches of 2 x 1024 held-out tokens, plus one before the first step
(`--eval-at-start`). Graded on `best.pt` once `summary.json` says `done`.

**Primary measure.** Masked validation loss: nats per token of his held-out turns.

**Predictions.**
- P1: stage 2 lowers the masked validation loss by at least 1.0 nat from the
  starting weights (S1 before any step) to the best evaluation point.
- P2: the best masked validation loss is at most 3.2 nats per token.
- P3: grammar is kept: BLiMP-fast macro accuracy of S2's `best.pt` is no more than
  0.03 below S1's.
- P4: no collapse from over-fitting: the last evaluation is within 0.10 nats of
  the best one.

**Decision rule.** S2's `best.pt` becomes the first candidate (`mv2-brain-v0`) for
MV2's own gate whatever the predictions say; the gate, not this entry, decides
whether it replaces anything. If P4 fails, the next stage-2 run uses fewer passes.
If P3 fails, the next one mixes stage-1 text back in.

**What would not count.** A run started from an unfinished S1, or with a changed
model, data build or budget, is reported as ungraded.

**Honest limits and prior.** Dropping exact repeats does not remove near-repeats
(the same context with a small change), so a held-out conversation can resemble a
training one and the validation loss may flatter the model. The set is small
(about 24,000 distinct preference conversations with short replies), so three
passes may already over-fit; P4 is close to a coin flip. P1 is very likely. P2 is
a guess: nobody has measured this corpus with this tokenizer. A low loss on his
turns is not the same as talking like him, and says nothing about facts; that is
what the gate and stage 3 (memory and look-up) are for.

## J1: is his judgment in the weights? Chosen versus rejected on held-out conversations (frozen 2026-12-08 ~03:00Z, before any stage-2 data was built or any pair was scored)

**Question.** Stage 2 trains only on the replies MV2 chose; it never sees the ones
he rejected. Does that alone teach the brain to prefer what he would choose? A
person's judgment shows in which of two replies they would give. If S2 ranks his
chosen reply above his rejected one on conversations it never trained on, clearly
more often than S1 (which has read no word of his), some of his judgment is in the
weights. If not, a preference stage that also learns from the rejected replies is
needed before the brain can be his.

**Data.** His own-model preference records that have a rejected reply (74,193 of
101,490 by the 2026-12-05 count, many of them repeats). A pair is used only when its
chosen conversation falls in stage 2's held-out 2% (same digest and rule as
`brain.dialog build`, so S2 never trained on its chosen reply). Exact repeats of a
(conversation, rejected reply) pair count once. Everything stays on the Blade; the
report holds counts and scores only (`reports/j1-prefeval.json`).

**Measure** (`brain/prefeval.py`, part of the frozen record). For each pair, the
log probability of each reply (its tokens plus the end-of-turn token) after the
same context in the stage-2 turn protocol. **Primary:** accuracy, the share of pairs
where the chosen reply has the higher mean log probability per token. Secondary:
the same with total log probability; accuracy per origin label; and accuracy on the
"novel" subset, pairs whose chosen reply text never appears as a chosen reply in a
training-split conversation (so a memorised stock answer cannot score). Baselines
without any model: how often the shorter reply, and how often the longer reply, is
the chosen one. S1 = `runs/base-100m-v1/best.pt`, S2 = `runs/stage2-100m-v1/best.pt`.

**Predictions.**
- P1: S2's accuracy is at least 0.60.
- P2: S2 beats S1 by at least 0.05 in accuracy, and the paired sign test over pairs
  that only one of them gets right gives p < 0.05.
- P3: on the novel subset, S2 beats S1 by at least 0.03 (ungraded if the subset has
  fewer than 50 pairs).
- P4: S2's accuracy is at least 0.05 above the better of the two length baselines.

**Decision rule.** J1 is the baseline for the preference stage either way. If P2
fails, the next stage after S2 is a preference stage that trains on chosen and
rejected together (an ORPO- or DPO-style loss on the training-split pairs, to be
pre-registered on its own) before any gate attempt counts as his judgment. If P1, P2
and P4 hold, the preference stage is still built, and J1 measures how much it adds.

**What would not count.** Scoring S2 before its `summary.json` says `done`, a
changed split rule or val fraction, or pairs from the training split are reported
as ungraded.

**Honest prior and limits.** ORPO (Hong et al., 2024, arXiv 2403.07691) found that
supervised fine-tuning on chosen replies alone raised the likelihood of the
rejected replies about as much as the chosen ones (OPT-350M on HH-RLHF), so P2 is
close to a coin flip. On the other side, his chosen and rejected replies often come
from different writers (about a tenth of chosen replies were teacher-written or
edited, and most rejected replies were produced by his older brain), so S2 may learn
a style difference rather than judgment; the per-origin breakdown and the length
baselines are there to show that. The held-out set is small (2% of roughly 24,000
distinct conversations, of which only some have a rejected reply), so the 95%
interval will be several points wide. Near-repeats of held-out conversations can
remain in training. This measures a ranking between two given replies; it is not a
gate, and it says nothing about facts.

---

## Results

### B1 (measured 2026-12-05 19:22-19:34Z, Blade, code 99fe353)

`configs/base-100m.json` in bf16 beside the live brain: 9,240,576 tokens in 0.172 h,
about **14.9k tokens per second**, peak **3.37 GB**. Files: the Blade's
`reports/b1-summary.json`.

### S1 (in progress; milestones are progress, not the grade)

| When (UTC) | Session | Tokens seen | Best validation loss |
|---|---|---|---|
| 2026-12-05 22:43 | 2 (3.0 h) | 124.3M of 1,300M | 3.0161 |
| 2026-12-05 23:03 | 3 (0.24 h, gave the card back) | 134.3M | 2.9744 |
| 2026-12-06 00:56 | 4 (1.78 h, gave the card back) | 215.0M | 2.8528 |
| 2026-12-06 04:33 | 8 (1.90 h, gave the card back) | 298.2M | 2.7921 |
| 2026-12-06 07:31 | 9 (2.87 h, stopped before the quiet window) | 425.3M | 2.7354 |

Validation loss at every 250-step evaluation (16.4M tokens apart) fell at each one
from 4.3728 (16.4M tokens) to 2.7354 (409.6M tokens), the latest being 2.7461,
2.7413, 2.7354 (`reports/s1-progress.jsonl` on the Blade, copied 2026-12-08).

- Real speed over a full session, with evaluations and checkpoints, was about
  11.5k tokens per second (124,321,792 tokens in 3.002 h). At that speed the 1.3B
  budget is about 31 GPU-hours, not the 12 first planned.
- Session 1 died after three minutes with exit 135 (a bus error) before its first
  checkpoint; session 2 started from step 0 and ran clean.
- Sessions 3, 4, 6 and 8 gave the card back early with "0.0 GB free" (v0.1.2's
  room check, which counted the trainer's own cache as used), and sessions 5 and 7
  found only 3.78 GB free of the 4.0 asked for. From v0.1.3 the trainer first hands
  back its own cache and looks again before it gives the card up.
- After session 9 ended at 07:31Z on 2026-12-06 (it stops before the 08-13Z quiet
  window), the chain wrote nothing more: it was no longer running when the window
  closed, although its 48-hour cap had a day and a half left. The Dell's E1 runner
  ended at 07:31:44Z the same morning with exit -1. Both had been started from
  agent threads, and neither log says what ended them. The chain was restarted on
  v0.1.3 (code 0d091ad) at 2026-12-08 01:02Z and resumed S1 from its last
  checkpoint; the Blade's card showed 97% use and 6.95 GB in use at 02:31Z.
- No milestone file says whether the weights were mirrored to Inspiron (chain.log
  has no "mirrored to inspiron" line), so S1's checkpoints exist only on the Blade.

### E1 (ungraded so far: one of three arms finished)

| Arm | Best val loss | BLiMP-fast | Supplement-fast | Hours | Peak GPU |
|---|---|---|---|---|---|
| A_flat6 (16.9M) | 3.6069 | 0.6672 | 0.6400 | 1.13 | 3.97 GB |
| B_loop2x3 | running (see below) | | | | |
| C_flat2 | not run | | | | |

Arm A's validation loss fell at every evaluation (4.3073, 3.9957, 3.7933, 3.6651,
3.6069 at steps 500 to 2,441) on the Dell's GTX 1050, 2026-12-06 01:48-02:58Z.

Arm B never started on 12-06. The arms run in one process, the room check asked the driver
how much memory was free, and the driver counted arm A's leftover cache (this same
process's) as used: 0.0 GB free, for four and a half hours, until the run was
ended. This was a fault in `brain.train`'s waiting code, not in any arm. v0.1.3
fixes it (the check hands the cache back and counts its own unused cache as room;
`brain.experiment` also releases memory between arms). Nothing about the arms'
training changed, arm A's finished result is kept, and E1 is graded when B and C
finish under the frozen budget.

Arm B started on v0.1.3 at 2026-12-08 01:02Z. Its evaluations so far, beside arm A
at the same step (progress only, not the grade):

| Step (tokens) | A_flat6 | B_loop2x3 | B - A |
|---|---|---|---|
| 500 (4.1M) | 4.3073 | 4.3456 | +0.038 |
| 1,000 (8.2M) | 3.9957 | 4.0442 | +0.049 |
| 1,500 (12.3M) | 3.7933 | 3.8595 | +0.066 |

### S2

(not run yet; waits for S1 to finish)

### J1

(not run yet; runs on the Blade's CPU once S2 is done)
