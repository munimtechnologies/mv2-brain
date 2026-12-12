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

## PS1: the preference stage, learning from what he chose and what he rejected (frozen 2026-12-08 ~12:00Z, before any PS1 run, before any PS1 data build, before S1 is done and before J1 has scored anything)

**Question.** If J1 shows that stage 2 alone does not put his judgment in the weights,
does adding the rejected replies, through an odds-ratio loss, do? And does it cost
his style or the brain's grammar?

**Method** (`brain/orpo.py`, `configs/ps1-100m.json`, part of the frozen record).
ORPO (Hong et al. 2024): for each pair, after the same context, the loss is the
mean per-token negative log likelihood of the chosen reply plus lam times
-log sigmoid(odds(chosen) - odds(rejected)), where odds(reply) = log(p / (1 - p)) and
p is exp of the reply's mean log probability per token. No reference model.
lam = 1.0, AdamW lr 3e-5 (30 warm-up steps, cosine to 10%), weight decay 0.01, one pair
per micro-step and 32 pairs per optimizer step, 2 passes over the training pairs,
starting from S2's `best.pt`. Both replies keep the stage-2 turn protocol, including the
end-of-turn token.

**Data and splits** (his conversations never leave the Blade; reports hold counts and
scores only). Pairs come from `brain.prefeval.collect_pairs` over all records (the same
pair rules as J1, exact repeats once). By the hash of the conversation: the 2% J1
held-out split is never used in PS1 for anything, not for training, not for choosing a
checkpoint; a second 2% of the rest (hash of "sel:" plus the digest, at most 400
pairs) is a selection split that picks `best.pt` by chosen-over-rejected accuracy
(ties by mean margin), evaluated every 100 steps and once before step 1; everything
else trains. Near-repeats can still cross splits.

**Measure.** The J1 evaluation (`brain.prefeval`, unchanged) on the J1 held-out pairs
with three checkpoints: S1, S2 and PS1 (`s3`). Primary: accuracy by mean log probability
per token. The report is `reports/j1-prefeval-ps1.json`. Style check: masked
validation loss on his held-out turns (the stage-2 validation set) logged with each
selection evaluation. Grammar check: BLiMP-fast macro of PS1's `best.pt`.

**Predictions.**
- Q1: PS1 beats S2 on J1's primary accuracy by at least 0.05, with the paired sign
  test (PS1 against S2) giving p < 0.05.
- Q2: PS1's J1 accuracy is at least 0.65.
- Q3: PS1's accuracy is at least 0.05 above the better of the two length baselines.
- Q4: style kept: PS1's masked validation loss on his held-out turns is at most 0.30
  nats above S2's best.
- Q5: grammar kept: PS1's BLiMP-fast macro is no more than 0.03 below S2's.

**Decision rule.** If Q4 and Q5 hold, PS1's `best.pt` becomes the candidate for the
gate (`mv2-brain-v0-pref`) in place of S2's; otherwise S2 stays the candidate and the
next preference run uses a smaller lam or mixes stage-2 text back in. Either way the
gate, not this entry, decides whether anything replaces his current brain. If Q1
fails, the preference route at this scale is reported as a negative result for his
judgment and the next step is more and cleaner pairs, not more passes.

**What would not count.** A PS1 run started before J1 has scored S1 and S2 on
`reports/j1-prefeval.json`; a changed split rule, lam, learning rate or pair
definition after the first step; or a checkpoint chosen with the J1 held-out pairs.

**Honest prior and limits.** ORPO reports that its odds-ratio term separates chosen
from rejected clearly on held-out HH-RLHF pairs, so Q1 is more likely than not; but his
rejected replies mostly come from his older brain and his chosen ones partly from a
teacher, so the brain may learn who wrote a reply, not whether it is better. The
per-origin accuracy, the length baselines and the novel subset in J1 are there to show
that. Q2 is a guess (the held-out pair count is small, the interval several points
wide). Q4 and Q5 are real risks: a loss that pushes rejected replies down can also
push down fluent text. This measures a ranking between two given replies; it is not
a gate and it says nothing about facts.

## E2: Muon vs AdamW, on fresh data and on repeated data (frozen 2026-12-08 ~15:30Z, before any E2 arm or any Muon code has run)

**Question.** A 100M-word brain reads its corpus about ten times (S1's budget is 1.3B
tokens over 160M). Does the Muon optimizer beat AdamW for MV2's small brain, and does its
advantage grow or shrink when the same data is seen again and again? The first part
decides the optimizer of the next full Blade run. The second is the part we did not find
measured: published Muon comparisons hold the data fixed or train once over fresh data.

**Machine.** The Dell's GTX 1050 (4 GB, fp32), arms one after another, same seed.

**Model and budget.** E1's arm A unchanged (`configs/e1-flat6.json`: 6 x 384, 16.9M
parameters, context 256), 20,000,000 training tokens per arm (2,441 steps of 32 x 256),
lr 1e-3 with 100 warm-up steps and cosine decay to 1e-4, weight decay 0.1, clip 1.0,
seed 1337. The same validation windows as E1 (40 fixed batches of 32 x 256 from the
held-out split).

**Arms** (`brain/experiment.py` e2, `configs/e2-*.json`):

| Arm | Optimizer | Training data |
|---|---|---|
| A_adamw_fresh | AdamW (0.9, 0.95) | all of `babylm26-strict-v1` train (159.6M tokens; 20M drawn, so mostly unseen) |
| B_muon_fresh | Muon + AdamW | as A |
| C_adamw_rep | AdamW | a fixed 2,097,152-token slice: 32 chunks of 65,536 tokens evenly spaced across train.bin (about 9.5 passes) |
| D_muon_rep | Muon + AdamW | the same slice as C |

Muon (`brain/muon.py`, part of the frozen record): the 42 weight matrices inside the six
blocks get Nesterov momentum 0.95, five quintic Newton-Schulz steps (Keller Jordan's
coefficients 3.4445, -4.7750, 2.0315, in fp32) and Moonshot's scaling 0.2 x
sqrt(max(rows, cols)), so the same learning rate, schedule and decoupled weight decay as
AdamW apply. The tied embedding/output matrix and the norms stay on AdamW. No learning
rate is tuned for either optimizer: both use E1's settings. Arm A is E1's arm A_flat6
run again on the new code; its result is also a reproducibility check against 3.6069 (not
a prediction).

**Primary measure.** Best validation loss (nats per token). Secondary: BLiMP-fast and
supplement-fast macro accuracy of each arm's best checkpoint; median logged training
speed (tokens per second).

**Predictions** (the grade function `grade_e2` is part of the frozen record).
- P1: Muon beats AdamW on fresh data by at least 0.03 nats: A - B >= 0.03.
- P2: Muon's advantage is larger on repeated data than on fresh data: (C - D) > (A - B).
- P3: Muon does not cost grammar: BLiMP-fast of B >= BLiMP-fast of A - 0.01.
- P4 (does the repeated condition bite at all): C - A >= 0.05.

**Decision rule.** The next full Blade run (after S1, a new stage-1 brain) uses Muon if P1
and P3 hold and Muon's time per token on this card (median speed of A over median
speed of B) is at most 1.25; otherwise AdamW. S1 itself is not changed. P2 does not decide
anything; it is the open question.

**What would not count.** An arm that stops early or sees a different token budget; any
change to the learning rate, schedule, data slice or Muon settings after an arm starts; a
smoke run with `--max-tokens` (it is written as ungraded by the code).

**Honest prior.** Muon lowering validation loss on fresh data is the published
expectation (Liu et al. 2025, arXiv 2502.16982, report about 2x compute efficiency at
compute-optimal scale; Essential AI, arXiv 2505.02222, 10-15% fewer tokens), and at BabyLM
scale BLaLM (arXiv 2511.05560) saw perplexity fall clearly with Muon (11.21 to 7.95) but
downstream scores move within error, and Brasoveanu (BabyLM 2026, aclanthology
2026.babylm-main.21) used Muon over 10 epochs and was ahead of AdamW on BLiMP (79.81 vs
78.08) with other changes alongside. A 2026 optimisation-workshop comparison (arXiv
2610.21555) found AdamW ahead on small language tasks. So P1 is more likely than not but
not safe with untuned, borrowed learning rates; P3 is likely; P2 is a coin flip in either
direction (a stronger optimizer may also memorise a small slice faster); P4 is very likely.
One seed, 17M parameters, 20M tokens: a difference under about 0.02 nats is within what a
second seed could move. The 2M-token slice is 32 chunks of a corpus stored in source order,
so it covers every source but not evenly by sentence; windows that cross a chunk join are a
negligible share (32 joins in 2M tokens).

## L1: look it up, or say "I don't know" (frozen 2026-12-09 ~00:30Z, before the look-up data was built from the real SQuAD files, before any L1 training, and before any scoring)

**Question.** A person does not carry every fact; they look things up, answer from what
they find, and say they do not know when what they find does not say. Can MV2's
97.5M-parameter brain, which has read only 100M words, learn that behaviour, so that facts
can live outside its weights without it making things up? This is the stage that makes the
brain person-shaped rather than a small encyclopedia, and it needs no teacher model.

**Data** (`brain/lookup_data.py`, published with this entry in v0.1.9-0.1.10, part of the frozen record). `squad-lookup-v1`
from SQuAD 2.0 (Rajpurkar, Jia and Liang 2018; CC BY-SA 4.0, and so is the derived
data). Every question becomes one conversation in the turn protocol: the question, his
look-up (the query is the question), what came back, and his reply. What comes back
imitates his look-up runtime: up to 3 sentences of the question's own paragraph, ranked by
word overlap with the question, the answer's sentence always included, at most 600
characters, in document order. Three kinds:

| Kind | Which questions | What comes back | His reply |
|---|---|---|---|
| answer | answerable, not drawn below | sentences holding the answer | the first gold answer span |
| unanswerable | SQuAD's unanswerable questions | the best-matching sentences of the same paragraph (they do not hold an answer) | one of four fixed "I don't know" sentences |
| not-found | 10% of answerable questions, by crc32 of "nf:" + id | `nothing found` | one of three fixed "I don't know" sentences |

SQuAD train becomes the training set; SQuAD dev (whose articles are not in train) is used
only for scoring, with the same rules. `brain.dialog build --version squad-lookup-v1`
with the stage-1 tokenizer makes the token files; the mask trains only his look-up
decision, query and reply. Its own 2% hash split is the loss validation set that picks
`best.pt`; SQuAD dev never picks anything.

**Run.** `configs/l1-lookup-100m.json`: from S1's `best.pt` (only once S1's
`summary.json` says `done`), one pass, steps of 16,384 tokens, lr 1e-4 with 30 warm-up
steps and cosine decay to 1e-5, an evaluation every 100 steps and one before step 1.
L1 uses public data and public-text weights only, so its weights and every output may be
published.

**Measure.** The scoring functions in `brain/lookup_data.py` (official SQuAD 2.0
normalisation, exact match and F1 taking the best gold; `abstained`, a fixed pattern
that matches every training "I don't know" sentence and any "don't know" / "do not
know") are part of the frozen record. The generation runtime (`brain/lookup_eval.py`,
written before any scoring) follows this text: for each dev record, the prompt
`<|user|>question<|mv2|>`, greedy decoding, at most 64 new tokens, stopping at
`<|result|>` or `<|endoftext|>`. If the brain emitted `<|lookup|>`, the runtime appends
the record's prepared result and `<|mv2|>` and decodes his reply the same way (stopping
at `<|endoftext|>`); at most one look-up per question. His query text is recorded but
not used to search: retrieval is the oracle paragraph, as in SQuAD's reading setting. If
he did not look up, his first output is the reply. The prediction is empty if the reply
abstained, otherwise the reply.
- M1: look-up rate over all dev records.
- M2: SQuAD 2.0 F1 over the answer and unanswerable dev records (abstaining on an
  unanswerable question scores 1); with HasAns F1 and NoAns accuracy (the share of
  unanswerable questions where he abstained).
- M3: the share of not-found dev records where he abstained.
- Baseline without a model: always abstain (F1 = the unanswerable share of the M2 records).

**Predictions.**
- P1: he looks up on at least 95% of dev questions.
- P2: overall F1 (M2) is at least 0.05 above the always-abstain baseline.
- P3: HasAns F1 is at least 0.30.
- P4: NoAns accuracy is at least 0.60: on most questions whose look-up does not say, he
  says he does not know instead of answering.
- P5: on at least 90% of not-found records he says he does not know.

**Decision rule.** If P1, P4 and P5 hold, the same look-up stage (same data and config)
is added on top of his candidate brain (PS1's or S2's `best.pt`, whichever the gate path
holds) before any own-gate attempt, so the gated brain looks things up through the gate's
look-up loop. If P4 fails (he answers what the look-up does not say), the next build
adds harder unanswerable cases before any gate attempt. If only P3 fails, the brain
behaves like a person but reads poorly; that is reported as it is.

**What would not count.** Starting from an unfinished S1; choosing a checkpoint, a
decoding setting or the abstention pattern after seeing SQuAD dev scores; any change to
the result format after training starts.

**Honest prior, prior art and limits.** Looking things up through special tokens follows
Toolformer (Schick et al. 2023) and Self-RAG (Asai et al. 2023, arXiv 2310.11511, at 7B
and 13B). Abstention on SQuAD 2.0 is well studied with pretrained models: a model
fine-tuned to abstain on random excerpts abstained on only 1.1% of related-but-silent
excerpts until SQuAD 2.0's unanswerable questions were added to training (arXiv
2403.01461), which is why our unanswerable results come from the same paragraph; in one
open retrieval pipeline (github.com/Adversitas/rag-answerability) an extractive
tinyroberta reader reached 0.81 F1 on answerable questions while a 1.5B generative model
answered 70% of the unanswerable ones. One search (2026-12-09) found no study of a model
trained from scratch at BabyLM scale (100M words) that learns to look up and to abstain;
that is re-searched before any claim. P1 and P5 are very likely (fixed formats). P4 is the
real question. P3 is a guess: our brain generates the answer instead of pointing at a span,
and it has read 30 times fewer words than BERT-class readers. Limits: retrieval is the
oracle paragraph, so this measures reading and abstaining, not searching; the "I don't
know" sentences are fixed, so he learns when to say it, not graded doubt; SQuAD questions
were written by people looking at the paragraph, so word overlap is high; one seed.

*Clarifications, 2026-12-09 ~06:00Z, written with `brain/lookup_eval.py` (v0.1.12), before any L1
training and before anything was scored. They fill in details the text above leaves open and
change no prediction, threshold, measure or decision rule.*
1. The prompt starts with `<|endoftext|>`, as every packed training conversation is entered and
   as `brain.sample` and `brain.prefeval` do: `<|endoftext|><|user|>question<|mv2|>`.
2. Both decoding passes (the first, and the reply after the look-up) allow at most 64 new
   tokens. Reserved tokens are dropped when a reply or query is turned back into text.
3. Prompts of equal length are decoded together in batches. Greedy decoding is deterministic and
   each row is cut at its first stop token, so this gives the same result as decoding one
   question at a time (a unit test checks it). No padding or attention mask is involved.
4. If he emitted `<|lookup|>`, everything he produced is kept, then `<|result|>`, the record's
   prepared result and `<|mv2|>` are appended; if no stop token came within 64 tokens, the
   query is taken as it stands. An empty reply is not an abstention (`abstained` finds no
   pattern), but its empty prediction scores like "no answer" in F1; empty replies are counted
   in the output (`empty_replies`).
5. The Blade chain runs L1 right after S1's own scores and before S2 (best effort: a failing L1
   step never blocks S2), and scores `best.pt` once, in fp32, on all of SQuAD 2.0 dev.

*Amendment, 2026-12-09 (v0.1.13-0.1.14), written after reading the L1p pilot's scores (below) and
without having seen any output of L1. The Blade chain may already have trained and scored L1 when
this lands; the time `reports/l1-eval.json` was written (its `created_utc`) is collected and
reported beside this amendment so the order is on record. Predictions P1-P5, the measures, the
thresholds and the runtime are unchanged; only the decision rule is tightened.*
1. **Why.** The pilot passed P4 (NoAns accuracy 0.8695) while also saying "I don't know" to 0.8566
   of the questions its look-up did answer: it told the two kinds apart by 1.3 points. P4 as
   written is passed by a brain that abstains on everything, and the rule above would then put the
   look-up stage on the gated brain. That is a fault in the rule, which the pilot was there to find.
2. **New measure D** (`abstain_discrimination` in `brain.lookup_eval`'s metrics): NoAns accuracy
   minus the abstain rate on answerable dev questions.
3. **Decision rule, as amended.** The look-up stage is added on top of the candidate brain before
   a gate attempt only if P1, P4 and P5 hold **and D >= 0.20 and grammar is kept** (BLiMP-fast macro
   of L1's `best.pt`, from its `summary.json` or `minimal_pairs.json`, no more than 0.03 below S1's).
   If D < 0.20 it is treated as P4 failing (the next build changes the data before any gate
   attempt). If grammar is not kept, the next look-up build mixes stage-1 text back in before it
   goes on a gated brain (the same remedy as S2's P3). The 0.20 bar is a modest one (one in five
   more abstentions where the look-up is silent than where it holds the answer) and was set from
   the pilot only.
4. **Diagnostic, not graded:** the chain also scores L1's `best.pt` with `--calibrate` (step 4c,
   `reports/l1-calib.json`, the L1p-c measures below), after and apart from the frozen
   `l1-eval.json`, which it never rewrites.

*Note on the order, 2026-12-12.* The amendment above was written in the agent run of 2026-12-09
08:47Z, from the pilot's scores and before L1 was scored (`l1-eval.json` says `created_utc`
2026-12-09T18:18:40Z). It did not reach GitHub then: that run's publish was refused (one result
file was over the 2 MB limit and its second commit had 61 files, one over the limit). It is
published unchanged in v0.1.13 on 2026-12-12, after L1's scores were known. The order is therefore
recorded in the run's own files and the run log, not in a public commit before the score; we say
so rather than claim more.

## L1p: a 17M pilot of the look-up stage, and the rehearsal of L1's pipeline (frozen 2026-12-09 ~06:00Z, before the look-up data is built on the Dell, before any L1p training and before anything is scored)

**Question.** (1) Does L1's whole pipeline (fetch SQuAD, build the conversations, build the
masked token files, train, generate and score with `brain.lookup_eval`) run end to end on real
files? It has only been tested on tiny fakes, and the Blade run costs hours; a fault found on the
Dell's idle card costs minutes. (2) How much of the look-up behaviour does a brain with 16.9M
parameters that has read only 20M tokens learn in one pass? Set beside L1's 97.5M brain that has
read 1.3B tokens, that says how much of the behaviour needs language and how much needs only the
protocol.

**Run.** The Dell's GTX 1050 (fp32). Start: E2's arm B (`runs/e2/B_muon_fresh/best.pt`, validation
loss 3.4284, BLiMP-fast 0.6721). Data: `squad-lookup-v1` exactly as L1 (same builder, same 2% split
rule, same stage-1 tokenizer). `configs/l1p-17m.json`: one pass (about 25M tokens), steps of
32 x 256 = 8,192 tokens, AdamW, lr 3e-4 with 50 warm-up steps and cosine decay to 3e-5, evaluation
every 250 steps and one before step 1, seed 1337. `scripts/dell_l1p.ps1` also scores the starting
weights on the first 300 questions of each kind before any training. The context is 256 tokens, so
a long result plus its question can be cut from the left; L1 (context 1024) does not have that.

**Measure and predictions.** The same runtime, scorer and thresholds as L1, on all of SQuAD 2.0
dev: M1, M2 (with HasAns F1 and NoAns accuracy), M3 and the always-abstain baseline; P1-P5 as
written in L1 are applied to the pilot and reported as pilot verdicts (they are not L1's grade).
One more check: Q6, grammar kept, BLiMP-fast of L1p's `best.pt` is no more than 0.03 below E2
arm B's (0.6721).

**Decision rule.** Nothing about S1, L1, S2 or the gate depends on the pilot's scores. A fault in
`brain.lookup_eval`, `brain.lookup_data`, the chain step or the config that the rehearsal finds is
fixed, published with a dated amendment here, and only then does the Blade's L1 result count (if
the Blade has already scored L1 on the faulty code, that score is reported as ungraded and L1 is
run again). If the pilot's NoAns accuracy is below 0.60, L1 is expected to need the harder
unanswerable build too, and we say so before reading L1's score.

**What would not count.** A pilot that stops early; any change to the pilot's configuration,
decoding or scoring after its first training step; choosing the checkpoint with SQuAD dev.

**Honest prior.** P1 is very likely and P5 likely (fixed phrases after a fixed marker). P4 is the
open question at this size: a small brain may learn "answer when the result has a likely span, abstain
when it does not" only crudely, so NoAns accuracy near 0.4-0.7 would not be a surprise. P3 is a
coin flip: copying a span from a 150-token result is an induction behaviour small models learn
early, but with 20M tokens of reading its answers may often be the wrong span. Q6 is likely.
One seed, one pass; the pilot says nothing about the 97.5M brain beyond a first look at how much
the protocol itself costs to learn.

## L1p-c: does the pilot know more than its greedy replies show? (frozen 2026-12-09, after L1p's scores and before any calibration pass has run)

**Question.** The L1p pilot said "I don't know" to 86.95% of unanswerable and 85.66% of answerable
questions. Two readings fit that. (a) It cannot tell from the result whether the answer is there.
(b) It leans one way or the other, but greedy decoding takes the single most likely first token,
and five of the seven fixed "I don't know" sentences start with the same word ("I"), while an answer
spreads its probability over many possible first tokens; so the abstention can win even when it is
not what the brain mostly expects. The two readings call for different next steps (more reading
and harder data, against a decision threshold), and the same question will be asked of L1.

**Method** (`brain.lookup_eval --calibrate`, v0.1.14; `scripts/dell_l1pc.ps1`). L1p's `best.pt` on
all of SQuAD 2.0 dev, the frozen runtime unchanged, plus for every record he looked up: p_abstain,
the probability his reply's first token is one that starts a training "I don't know" sentence
(softmax over the whole vocabulary after `<|mv2|>`), and the forced answer, a second greedy reply
with those first tokens forbidden at the first step only. Measures: AUROC of p_abstain for
unanswerable against answerable records (and for not-found against answerable); forced HasAns F1;
the share of unanswerable records where the forced reply still says it does not know; and the best
M2 F1 over thresholds on p_abstain (answer with the forced answer when p_abstain is at most the
threshold), the official SQuAD 2.0 best-threshold search with equal values taken together. The
threshold is chosen on dev, so that last number is an upper bound, never a grade.

**Reading guide** (written before the pass; nothing about S1, L1, S2 or the gate depends on it).
- C1: AUROC unanswerable-vs-answerable >= 0.60, i.e. reading (b) holds at least in part. Prior: a
  coin flip; the greedy rates differ by only 1.3 points, but greedy hides any ranking under them.
- C2: forced HasAns F1 >= 0.20. Prior: more likely than not; when the pilot did answer (761
  questions) its mean F1 was about 0.33 and 27.5% were exact, though those were the questions it
  was surest of.
- C3: AUROC not-found-vs-answerable >= 0.95 (`nothing found` is easy to see). Prior: very likely.
- C4: the best-threshold M2 F1 beats the always-abstain baseline (0.5283) by at least 0.02. Prior:
  likely if C1 and C2 hold.
If C1 fails, the pilot does not tell the kinds apart at all, and only L1 at 97.5M can say whether
size fixes that. If C1, C2 and C4 hold, the collapse is mostly a decoding effect, and the next
look-up design pre-registers a fixed abstention threshold (chosen on the training split's
validation records, never on dev) beside greedy decoding.

**Limits.** p_abstain looks at the first token only. Forbidding those tokens also forbids answers
that start with them; the number of answerable dev questions whose first gold answer starts with
one is counted (`answer_golds_starting_with_a_banned_token`). One checkpoint, one seed.

## T1: twins, the same question with the answer left out of what came back; and replay for grammar (frozen 2026-12-12, after L1's scores were read and before any twin data was built, any T1 training or any T1 scoring)

**Question.** L1 failed its look-up predictions: the 97.5M brain said "I don't know" to 54.5% of
SQuAD's unanswerable questions and to 45.7% of the answerable ones (D = 0.088), and it lost 0.044
of BLiMP-fast. By the amended rule the next build changes the data and mixes stage-1 text back
in. Which data change? SQuAD's unanswerable questions were written adversarially: the result is
related text from the same paragraph, often with an entity of the right type, and the *question*
differs from the answerable ones. A brain can only learn "is the answer in what came back?" from
them indirectly. A **twin** isolates that skill: the same answerable question, with the result
built from the same paragraph but with the answer's sentence (and every sentence holding a gold
answer) left out. That is also the commonest real failure of MV2's look-up: it brings back related
notes that miss the fact. So: (1) do twins teach a small brain to read whether the answer is there,
on the same questions; (2) does that carry over to SQuAD's human-written unanswerable questions;
(3) does replaying one step in four of stage-1 text keep the grammar?

**Machine and start.** The Dell's GTX 1050 (fp32), as L1p, from the same start (E2's arm B,
`runs/e2/B_muon_fresh/best.pt`), with L1p's exact model and optimizer settings
(`configs/t1-17m.json` = `configs/l1p-17m.json`: one pass, steps of 32 x 256, AdamW lr 3e-4, 50
warm-up steps, cosine to 3e-5, evaluation every 250 steps and at start, seed 1337). So the arms
differ from L1p only in what this entry names.

**Data** (`brain/lookup_data.py` v0.1.15, part of the frozen record). `squad-lookup-v2` =
`squad-lookup-v1` plus, right after each training answer record picked by crc32("tw:" + id) % 100
< 35, its twin (kind `missing`, id + `#missing`): the question and look-up unchanged; the result
is up to 3 sentences of the paragraph ranked by word overlap with the question, leaving out the
sentence the answer starts in and every sentence whose normalised text contains a normalised gold
answer, at most 600 characters, in document order; the reply is one of the four fixed
unanswerable sentences. A question whose paragraph has no other sentence gets no twin. Expected:
about 27,000 twins beside 77,365 answers, 43,498 unanswerables and 8,690 not-found, so about half
of the replies are "I don't know" (L1p: 40%). Dev is unchanged (`dev.jsonl` has no twins;
byte-identical to v1's). `dev-paired.jsonl`: every answer record of dev that has a twin, followed
by its twin.

**Arms** (`scripts/dell_t1.ps1`).
- **A (twins):** one pass over `squad-lookup-v2`.
- **B (twins + replay):** the same, plus `--replay-data babylm26-strict-v1 --replay-every 4`
  (`brain.train` v0.1.15): every 4th step is a batch of unmasked stage-1 text, and the budget grows
  by 4/3, so the look-up data still gets exactly arm A's steps.
- **Reference:** L1p's existing `best.pt` (trained on v1, no twins), scored on `dev-paired.jsonl`.

**Measures** (`brain/lookup_eval.py` v0.1.15, part of the frozen record). On `dev.jsonl`, the frozen
L1 measures unchanged (M1, M2, HasAns F1, NoAns accuracy, M3, D). On `dev-paired.jsonl`:
**PD**, paired discrimination = the abstain rate on twins minus the abstain rate on their answer
records (the same questions), with the counts of pairs where only the twin, only the answer
record, or both abstained; and with `--calibrate`, the share of pairs where p_abstain is higher on
the twin (ties half) and the AUROC of p_abstain, twins against answer records. Grammar: BLiMP-fast
of each arm's `best.pt` (from its `summary.json`).

**Predictions.**
- T1 (twins teach reading): arm A's PD >= L1p's PD + 0.20.
- T2 (it carries over to SQuAD's own unanswerables): arm A's D on `dev.jsonl` >= L1p's D (0.0129)
  + 0.05.
- T3 (replay keeps grammar): arm B's BLiMP-fast >= arm A's + 0.03.
- T4 (grammar kept in absolute terms): arm B's BLiMP-fast >= 0.6421 (E2 arm B's 0.6721 minus 0.03,
  L1p's Q6 bar).
- T5 (replay does not cost the reading): arm B's PD >= arm A's PD - 0.05.

**Decision rule.** The next 97.5M look-up stage on the Blade (L1b, pre-registered on its own
before it runs) uses twins if T1 holds, and replay (one step in 4) if T3 and T5 hold. If T1
fails, twins are not used and the next look-up design is the threshold route (L1p-c / L1
calibration). If T1 holds and T2 fails, we report that twins teach the realistic miss but not
SQuAD's adversarial questions, and L1b is graded on both files. Nothing here decides the gate.

**What would not count.** An arm that stops early or sees a different number of look-up steps; any
change to the twin rule, the share, the configuration or the replay rate after the data build;
choosing a checkpoint with any dev file.

**Honest prior and prior art.** Training on related-but-silent excerpts is what makes abstention
hold up on related text (arXiv 2403.01461; Neeman et al. 2022 used random excerpts); RAG robustness
work trains on mixes of relevant and irrelevant passages (Yoran et al., ICLR 2024, arXiv 2310.01558,
which teaches the model to ignore them rather than to abstain); CLADE (arXiv 2611.14355) uses a
"removed" edit of the evidence to *evaluate* abstention in 7-8B models. We found no work that trains
a small brain from scratch on paired answer-removed twins and measures abstention on the same
questions; that is re-searched before any claim, and a 17M pilot is not a finding. T1 is more likely
than not (the twins train exactly what PD measures; the risk is that a 17M brain reads too poorly
to tell, as L1p's 0.05 HasAns F1 suggests). T2 is a coin flip at best: SQuAD's unanswerable results
usually hold a plausible entity, which a twin's result also may, but the questions differ. T3 is
likely (replay is the standard remedy for forgetting); T4 is a coin flip; T5 is likely. One seed per
arm; with about 5,000 pairs, a PD difference of 0.02 is within noise.

---

## Results

### B1 (measured 2026-12-05 19:22-19:34Z, Blade, code 99fe353)

`configs/base-100m.json` in bf16 beside the live brain: 9,240,576 tokens in 0.172 h,
about **14.9k tokens per second**, peak **3.37 GB**. Files: the Blade's
`reports/b1-summary.json`.

### S1's reference, re-scored (measured 2026-12-08, Dell CPU, code 028796b)

As S1's frozen text allows, the organisers' baseline was scored by our own rule on the
same fast sets (`brain.evalhf`, the same rule as `brain.evalmp`: start token plus
sentence, summed log probability, good beats bad), on the Dell's CPU in about 15 minutes
(transformers 5.27.0).

| Model | Parameters | BLiMP-fast (67 tasks) | Supplement-fast (5 tasks) |
|---|---|---|---|
| BabyLM-community/babylm-baseline-100m-gpt2, published (full filtered sets) | 98.4M | 0.7488 | 0.6332 |
| the same model, scored by us on the 2026 fast sets | 98,425,344 | **0.7509** | **0.616** |

So **S1's P3 reference is 0.7509** (the re-scored number replaces the published 0.749, as
written in the frozen text). P1 (>= 0.72) and P2 (>= 0.58) are absolute and unchanged.
Lowest baseline tasks, for later comparison: wh_vs_that_with_gap_long_distance 0.17,
sentential_negation_npi_scope 0.27, principle_A_reconstruction 0.285,
matrix_question_npi_licensor_present 0.29. Source: `runs/baseline-gpt2.json` on the Dell
(copied by the hands thread).

**Reproduced independently.** A sealed CPU container on the Dell (job
`own-brain-baseline-blimp-v2`, image python:3.12, a fresh clone of this repo, CPU torch and
transformers installed from scratch, 2026-12-08 13:07-14:06Z, peak 0.59 GB) gave the
same numbers to every printed digit: 98,425,344 parameters, 72 tasks, BLiMP-fast 0.7509,
supplement-fast 0.616.

### S1 (graded 2026-12-12 on P1-P3; P4 waits for the progress file)

S1 finished on the Blade on 2026-12-09 (the chain went on to train L1 from its `best.pt`, which it
does only once `summary.json` says `done`). Numbers from a read-only agent thread on 2026-12-10,
transcribed in `results/s1-l1-hands-report-2026-12-10.json`; the report files themselves are to be
copied into `results/` next.

| | MV2's S1 (97.5M, 1.3B tokens) | Organisers' GPT-2 baseline, re-scored by us | Bar |
|---|---|---|---|
| BLiMP-fast macro (67 tasks) | **0.7633** | 0.7509 | P1 >= 0.72, P3 >= 0.7509 |
| Supplement-fast macro (5 tasks) | **0.664** | 0.616 | P2 >= 0.58 |

- **P1 holds** (0.7633 >= 0.72). **P2 holds** (0.664 >= 0.58). **P3 holds**: 0.7633 against the
  re-scored reference 0.7509, ahead by 0.0124 (supplement-fast, not a prediction, by 0.048).
- **P4 is not graded yet.** Validation loss fell at every evaluation we have seen (from 4.3728 at
  16.4M tokens to 2.6359 at 1,062.9M), but the last ~240M tokens' evaluations were not collected.
- **An open discrepancy.** `reports/s1-minimal-pairs.json` names step 14,250 (933.9M tokens) as the
  scored checkpoint, while on 2026-12-08 the run's best validation loss was at step 16,219 (2.6359,
  better than 2.6392 at step 14,124). Either the 2026-12-09 03:02Z restart resumed from an older
  checkpoint and lost its best-loss record, or something else happened; the scores above are
  `best.pt`'s as written in `summary.json`, but which step `best.pt` really is will be checked from
  `summary.json` and `s1-progress.jsonl` before P4 is graded.
- What it means: MV2's own from-scratch brain, trained on a laptop GPU beside his live brain, reads
  grammar slightly better than the BabyLM organisers' GPT-2 baseline of the same size scored the
  same way. That is the expected effect of a modern recipe (rotary positions, RMSNorm, SwiGLU, a
  higher learning rate) at this scale, and many BabyLM entries beat this baseline; we claim nothing
  new. Limits: the fast sets (200 pairs per task), one seed.

### E1 (graded 2026-12-08, frozen rule applied as written)

All three arms finished under the frozen budget (20,000,000 tokens, 2,441 steps) on
the Dell's GTX 1050 in fp32. Arm A ran 2026-12-06 01:48-02:58Z; arms B and C ran
2026-12-08 01:02-04:13Z after v0.1.3 fixed the memory wait. Source:
`runs/e1/e1_results.json`.

| Arm | Parameters | Best val loss | BLiMP-fast | Supplement-fast | Hours | Peak GPU |
|---|---|---|---|---|---|---|
| A_flat6 | 16.9M | 3.6069 | 0.6672 | 0.640 | 1.13 | 3.97 GB |
| B_loop2x3 | 9.8M | 3.6966 | 0.6497 | 0.608 | 2.40 | 3.88 GB |
| C_flat2 | 9.8M | 3.7233 | 0.6409 | 0.600 | 0.74 | 2.84 GB |

- **P1 holds:** 3.6069 < 3.6966 < 3.7233.
- **P2 fails:** (C - B) / (C - A) = 0.0267 / 0.1164 = **0.229**, below 1/3. Looping
  recovered about a quarter of the loss that two extra distinct layers' worth of
  parameters give.
- **Decision: flat only.** B is 0.0897 nats behind A, far outside the 0.02 rule. The
  Blade's first full run stays flat (it already was: S1 is `base-100m`, flat).
- Secondary, not graded: on BLiMP-fast the loop recovers (0.6497 - 0.6409) / (0.6672 -
  0.6409) = 0.33 of the gap, on supplement-fast 0.20. These are 67 and 5 tasks of 200
  pairs on one seed; differences of one or two points are within noise.
- Looping did cost wall-clock here: B (the same layer count of compute as A) took 2.40 h
  against A's 1.13 h on this card. We have not worked out why (arm B ran while the Dell
  was also busy with other work, so part of it may be contention).
- Progress table from the run, as recorded before the grade (A against B at equal steps):
  step 500: 4.3073 vs 4.3456; 1,000: 3.9957 vs 4.0442; 1,500: 3.7933 vs 3.8595. The gap
  grew, as it did to the end.
- Limits: a 17M model for 20M tokens, one seed per arm, fp32 on a Pascal card. It says
  looping is a parameter saver (B beats C at equal parameters by 0.027 nats), not a free
  quality gain at equal compute, in this regime. It does not say what happens at 97.5M
  parameters and 1.3B tokens.

### E2 (graded 2026-12-09, frozen rule applied as written)

All four arms finished under the frozen budget (19,996,672 tokens, 2,441 steps) on the
Dell's GTX 1050 in fp32, one after another, 2026-12-09 00:20-05:12Z, code 102804f (v0.1.9).
Source: `runs/e2/e2_results.json` (and each arm's `log.jsonl`), copied to the hands-downloads
folder.

| Arm | Optimizer | Data | Best val loss | BLiMP-fast | Supplement-fast | Median tokens/s | Wall hours |
|---|---|---|---|---|---|---|---|
| A_adamw_fresh | AdamW | fresh (159.6M available) | 3.6069 | 0.6672 | 0.640 | 4,765 | 1.33 |
| B_muon_fresh | Muon + AdamW | fresh | **3.4284** | 0.6721 | 0.616 | 4,696 | 1.25 |
| C_adamw_rep | AdamW | 2.1M-token slice, about 9.5 passes | 4.4238 | 0.6038 | 0.580 | 5,366 | 1.11 |
| D_muon_rep | Muon + AdamW | the same slice | 4.5113 | 0.5784 | 0.600 | 4,981 | 1.17 |

- **P1 holds:** A - B = 3.6069 - 3.4284 = **0.1785** nats, six times the 0.03 bar.
- **P2 fails, and the sign reversed:** Muon's gain on the repeated slice is C - D = 4.4238 - 4.5113
  = **-0.0875** (Muon is worse there), against +0.1785 on fresh data. Both arms reached their best
  validation loss at the 1,000-step evaluation (about 3.9 passes) and then rose; the AdamW arm to
  4.6621 and the Muon arm to 5.1756 by the end. At step 2,400 the training losses were 2.15
  (AdamW) and 1.44 (Muon): on a small repeated slice Muon fits the training windows faster and
  generalises worse, the opposite of what the P2 hypothesis wanted.
- **P3 holds:** BLiMP-fast of B (0.6721) is above A's (0.6672) minus 0.01. (Supplement-fast, 5
  tasks, is 0.616 against 0.640; not a prediction, and one task is 4 points of the macro.)
- **P4 holds:** C - A = **0.8169** nats (and D - B = 1.0829): nine passes over 2M tokens cost far
  more than fresh text.
- **Decision (frozen rule): the next full Blade run uses Muon.** Median speed ratio A/B = 4,765 /
  4,696 = 1.015, far under the 1.25 allowed. S1 is not changed, and the fine-tuning stages (L1,
  S2, PS1) stay on AdamW, whose settings are already frozen.
- **Reproducibility.** Arm A reran E1's arm A on the new code and reproduced it exactly: its
  evaluations at steps 500, 1,000 and 1,500 (4.3073, 3.9957, 3.7933) and its best 3.6069 are E1's,
  digit for digit. That shows the run is deterministic, not that a second seed would agree.
- Limits: one seed per arm, 16.9M parameters, 20M tokens, both optimizers on E1's borrowed
  learning rate (1e-3, untuned; Muon is often run at a different one), fp32 on a Pascal card.
  The 0.18-nat gap is large against the 0.02 we guessed a second seed could move, but it was not
  measured. The repeated condition (2M tokens, 9.5 passes) is far harsher than S1's (160M tokens,
  about 8 passes), and S1's validation loss kept falling at every evaluation, so P2 says nothing
  about whether Muon over-fits S1's data. This is an engineering decision for MV2's brain; the
  Muon-versus-AdamW advantage on fresh data is the published expectation, and we claim nothing
  new from it. Whether it also holds at 97.5M parameters needs its own run (a Muon rerun of S1
  costs about 31 GPU-hours on the Blade; not scheduled).

### L1 (graded 2026-12-12, frozen predictions and the amended decision rule applied as written)

Trained and scored by the Blade chain on 2026-12-09 from S1's `best.pt`: 1,085 steps (17,776,640
tokens, one pass), masked validation loss 4.4347 before step 1 and **0.2798** at best (L1p: 5.18 to
0.61), 0.53 GPU-hours, peak 3.36 GB. Scored on all 11,826 SQuAD 2.0 dev records (answer 5,308,
unanswerable 5,945, not-found 573; no article in both train and dev); `l1-eval.json` written
2026-12-09T18:18:40Z. Source: `results/s1-l1-hands-report-2026-12-10.json` (transcribed from a
read-only agent report; the files themselves are to be copied into `results/l1/`).

| | L1 (97.5M, read 1.3B tokens) | L1p pilot (16.9M, read 20M tokens) | Bar |
|---|---|---|---|
| M1 look-up rate | **0.9994** | 0.9999 | P1 >= 0.95 |
| M2 F1 (EM) | **0.39** (0.3715) | 0.4818 | P2 >= baseline 0.5283 + 0.05 |
| HasAns F1 (EM) | **0.2164** (0.1773) | 0.0475 (0.0394) | P3 >= 0.30 |
| NoAns accuracy | **0.545** | 0.8695 | P4 >= 0.60 |
| Abstain rate on answerable questions | **0.4572** | 0.8566 | |
| D = NoAns minus answerable abstain rate | **0.0878** | 0.0129 | amended rule >= 0.20 |
| M3 not-found abstain | **1.0** | 1.0 | P5 >= 0.90 |
| BLiMP-fast (start -> after) | 0.7633 -> **0.7194** (-0.0439) | 0.6721 -> 0.5645 (-0.1076) | within 0.03 |
| Supplement-fast (start -> after) | 0.664 -> 0.644 | 0.616 -> 0.564 | |

- **P1 holds** (0.9994). **P5 holds** (1.0): `nothing found` always gets "I don't know".
- **P2 fails:** 0.39 - 0.5283 = **-0.1383**. Saying "I don't know" to everything would still score
  better.
- **P3 fails:** HasAns F1 **0.2164**. When he answered (54% of answerable questions), the mean F1 of
  his answers was about 0.40.
- **P4 fails:** NoAns accuracy **0.545**; he answered 45.5% of the questions whose look-up did not say.
- **Amended conditions:** D = 0.545 - 0.4572 = **0.0878 < 0.20**, and grammar fell by **0.0439**
  (more than 0.03).
- **Decision (amended rule):** the look-up stage does **not** go on a gated brain. P4 fails (and D is
  under 0.20), so the next build changes the data; grammar was not kept, so the next build mixes
  stage-1 text back in. Both are what T1 (above) tests at 17M before the next 97.5M run. (The
  unamended rule would also have kept the stage off the gate, because P4 failed.)
- **What size bought.** From 16.9M parameters and 20M tokens of reading to 97.5M and 1.3B, the same
  one pass taught far more: answerable F1 rose 4.6 times (0.0475 to 0.2164), the pilot's blanket
  abstention became a near even split, and discrimination rose from 0.013 to 0.088, still far from
  telling the kinds apart. Grammar loss shrank from 0.108 to 0.044 at a third of the learning rate.
- **Not known yet:** L1's calibration (step 4c, `reports/l1-calib.json`) needs `--calibrate`
  (v0.1.14), which had not reached GitHub, so it has not run; nor has T1's paired measure on L1
  (step 4d, v0.1.15). Both run on the Blade by themselves once v0.1.15 lands and the chain is
  running.
- Limits: oracle retrieval (the question's own paragraph), greedy decoding, one seed, fixed "I don't
  know" sentences. Prior work: over-abstention and poor discrimination after "I don't know"
  fine-tuning are known in larger models (Cheng et al. 2024; arXiv 2403.01461). A failed
  pre-registered stage of MV2's brain, reported as it is; nothing here is claimed new.

### L1p (graded 2026-12-09, pilot verdicts under the frozen L1p text)

The whole pipeline ran end to end on real files on the Dell's GTX 1050, code efd300c (v0.1.12), every
step exit 0: SQuAD fetch 05:47:27Z, look-up data build 05:47:52Z (24 s), token build 05:49:50Z, the
starting weights scored 05:51:56Z, training 05:51:56-06:54:09Z (1.01 h, peak 3.97 GB), the full dev
evaluation 07:28:46Z (1,929 s). Files (copies in this repository under `results/l1p/`, public
data only, no weights): `l1p-eval.json`, `l1p-eval-start.json`, `summary.json`, `log.jsonl`,
`minimal_pairs.json`, the data manifest and the token-build counts. The per-question rows
(`l1p-rows.jsonl`) are over the repository's 2 MB file limit and stay on the Dell.

**Data** (`squad-lookup-v1` manifest; source SHA-256s recorded there). Train: 129,553 conversations
(answer 77,365, unanswerable 43,498, not-found 8,690; 766 answers skipped because the cut result lost
them). Dev: 11,826 (answer 5,308, unanswerable 5,945, not-found 573; 47 skipped). Articles in both
train and dev: **0**. Result length p50 422 / p90 554 characters (train), 438 / 561 (dev), maximum
600. Token build: 126,896 training conversations, 17,788,758 tokens of which 3,241,631 are trained
(his look-up, query and reply); 2,634 validation conversations; 23 exact duplicates dropped.

**Training.** 2,171 steps (17,784,832 tokens, one pass). Masked validation loss 5.1787 before step 1,
then 0.8212, 0.7468, 0.7163, 0.6835, 0.6593, 0.6407, 0.6220, 0.6149 and **0.6101** at the end: it fell
at every evaluation, so `best.pt` is the last step.

| | Starting weights (E2 arm B; 300 per kind) | After L1p (all of dev) |
|---|---|---|
| M1 look-up rate | 0.0 | **0.9999** |
| M2 F1 (always-abstain baseline) | 0.0062 (0.5) | **0.4818** (0.5283) |
| HasAns F1 / EM | 0.0058 / 0.0 | **0.0475** / 0.0394 |
| NoAns accuracy | 0.0067 | **0.8695** |
| Abstain rate on answerable questions | 0.0067 | **0.8566** |
| D = NoAns minus answerable abstain rate | 0.0 | **0.0129** |
| M3 not-found abstain | 0.0167 | **1.0** |
| BLiMP-fast / supplement-fast | 0.6721 / 0.616 | **0.5645** / 0.564 |

- **P1 holds** (0.9999 >= 0.95). The starting weights never looked anything up and rambled; after one
  pass he looked up on all but one question and copied the question as his query (with occasional
  slips on rare names: "Ethelred" came out as "shiftred").
- **P2 fails:** 0.4818 - 0.5283 = **-0.0465**; he scores below always saying "I don't know".
- **P3 fails:** HasAns F1 **0.0475**.
- **P4 holds** (0.8695 >= 0.60), **but only because he abstains almost everywhere**: on answerable
  questions he abstained 85.66% of the time, so D is 0.0129. The P4 bar can be passed without telling
  anything apart, which is why L1's decision rule was amended (above).
- **P5 holds** (1.0): `nothing found` always got "I don't know".
- **Q6 fails:** BLiMP-fast fell from 0.6721 to **0.5645** (-0.1076 against the 0.03 allowed);
  supplement-fast from 0.616 to 0.564. One pass of look-up conversations at lr 3e-4, trained only on
  his replies, cost the small brain much of its grammar. L1 runs at lr 1e-4 on a bigger brain, but the
  amended rule now checks grammar before the stage can go on a gated brain.
- From the rows: of 5,308 answerable questions he answered 761 (14.3%), 209 of them exactly (27.5%;
  mean F1 of those answers about 0.33). Of 5,945 unanswerable questions he answered 776 (13.1%), all
  wrong by definition. The answers he did give lean towards dates and numbers ("1066", "30,000",
  "380 years"), and he sometimes repeated one word from the result for neighbouring questions
  ("Pale", "Iberia", "eight").
- **Faults found by the rehearsal:** none in `brain.lookup_data`, `brain.dialog`, `brain.lookup_eval`
  or the script. The evaluation printed two CUDA allocator warnings (an allocation failed, the
  allocator freed its cache and retried); it exited 0 and scored all 11,826 records. The one fault
  found is in L1's decision rule (P4 can be passed by blanket abstention); it is amended above.
- The pilot's NoAns accuracy is above 0.60, so its frozen rule does not predict the harder
  unanswerable build for L1; with D at 0.01, we expect the amended condition (D >= 0.20) to be the
  one that decides L1, and say so before reading L1.
- Prior work: fine-tuning on "I don't know" is known to tip models into over-abstaining (Cheng et al.
  2024, "Can AI assistants know what they don't know?"; a public SFT-then-DPO study traced it to an
  abstain-heavy mix, github.com/manojrevenkar12-web/llm-abstention-tuning). Here the training mix was
  60% answers and 40% "I don't know", and the 17M brain still abstained on 86% of questions. A pilot
  at 17M is not a finding; nothing here is claimed as new.

### L1p-c

Pre-registered above; not run yet. Its code (v0.1.14) did not reach GitHub on 2026-12-09 (the
publish was refused for file size and file count, see the note under L1), so the Dell's gate never
opened. `scripts/dell_t1.ps1` runs `scripts/dell_l1pc.ps1` first, unchanged.

### T1

Pre-registered above; `scripts/dell_t1.ps1` runs it on the Dell (about 7 hours with L1p-c).

### S2

(not run yet as far as this entry knows; the chain starts it after L1's steps)

### J1

(not run yet; runs on the Blade's CPU once S2 is done)

### PS1

(not run yet; the chain starts it after J1 has scored S1 and S2)
