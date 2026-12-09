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

### S1 (in progress; milestones are progress, not the grade)

| When (UTC) | Session | Tokens seen | Best validation loss |
|---|---|---|---|
| 2026-12-05 22:43 | 2 (3.0 h) | 124.3M of 1,300M | 3.0161 |
| 2026-12-05 23:03 | 3 (0.24 h, gave the card back) | 134.3M | 2.9744 |
| 2026-12-06 00:56 | 4 (1.78 h, gave the card back) | 215.0M | 2.8528 |
| 2026-12-06 04:33 | 8 (1.90 h, gave the card back) | 298.2M | 2.7921 |
| 2026-12-06 07:31 | 9 (2.87 h, stopped before the quiet window) | 425.3M | 2.7354 |
| 2026-12-08 ~12:15 | after the 01:02Z restart; paused in the 08-13Z quiet window | step 10,141 = 664.6M | not collected |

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
  checkpoint; the Blade's card showed 97% use and 6.95 GB in use at 02:31Z, and 100%
  busy with 6.0 GB in use at 11:34Z (the machine-load file; it does not say which
  program holds the card).
- From 01:02Z to the quiet window the chain added about 239M tokens (step 6,489 to
  10,141), so S1 is about 51% done; about 635M tokens (roughly 15 GPU-hours at 11.5k
  tokens per second) remain.
- At 2026-12-08 23:57Z the Blade's card was again 97% busy with 6.97 GB in use (the
  machine-load file), consistent with S1 training after the quiet window; the step was
  not collected.
- A copy of S1's `best.pt` (390,190,819 bytes) and `summary.json` is on Inspiron
  (`~/mv2-brain/ckpt/base-100m-v1`), copied with Windows' ssh/scp; from WSL, ssh to
  Inspiron fails host-key verification, so the chain's own mirror step cannot run yet.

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

### E2

Pre-registered 2026-12-08; its code (v0.1.8, commit c2d796d) passed its tests at publish.
**Not started yet:** the 2026-12-08 16:53Z agent session meant to start it had no access to
the machines' thread tools and stopped by its own rule before touching anything; at 23:57Z
the Dell's GTX 1050 was idle (749 MB in use). `scripts/dell_e2.ps1` starts it.

### L1

Pre-registered 2026-12-09. The look-up data is built and its counts checked by a sealed CPU
job (`own-brain-squad-lookup-v1`) before any training; L1 itself waits for S1.

### S2

(not run yet; waits for S1 to finish)

### J1

(not run yet; runs on the Blade's CPU once S2 is done)

### PS1

(not run yet; the chain starts it after J1 has scored S1 and S2)
