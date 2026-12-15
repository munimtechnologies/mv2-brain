# Pre-registered experiments, continued (from 2026-12-15)

`EXPERIMENTS.md` holds every entry frozen up to 2026-12-12 and the results written up to then.
This file continues it. Frozen text in either file is never edited; corrections are dated notes.
The first part closes entries of `EXPERIMENTS.md` with what came back; the second part
pre-registers the next two Blade steps, L1b and S2r, before any of their data is built, any of
their training runs, or anything is scored.

Licence: Apache-2.0 (code); results text and numbers CC BY 4.0. Work carried out with AI agents
working in MV2's name; no human expert has checked it.

---

## Part 1. Results that close entries of EXPERIMENTS.md (written 2026-12-15)

Sources: the Dell's own result files, copied by `scripts/dell_t1.ps1` and committed under
`results/t1/`; Blade numbers read by a read-only agent thread on 2026-12-12 (about 10:00Z),
transcribed in `results/blade-hands-report-2026-12-12.json` (the report files themselves are
still to be copied into `results/`).

### S1, P4: fails (provisional on one evaluation line); the step-14,250 question is settled

S1's validation loss, at 65,536 tokens per step (a sample of the 81 evaluations; the full file
is `reports/s1-progress.jsonl` on the Blade):

| Step | Tokens | Validation loss |
|---|---|---|
| 250 | 16.4M | 4.3728 |
| 1,000 | 65.5M | 3.2510 |
| 2,000 | 131.1M | 2.9744 |
| 4,000 | 262.1M | 2.8120 |
| 6,000 | 393.2M | 2.7413 |
| 8,000 | 524.3M | 2.6989 |
| 10,000 | 655.4M | 2.6723 |
| 12,000 | 786.4M | 2.6536 |
| **14,250** | **933.9M** | **2.6359 (best)** |
| 16,000 | 1,048.6M | 2.6391 |
| 18,000 | 1,179.6M | 2.6455 |
| 19,836 | 1,300.0M | 2.6477 |

- **P4 fails** on the evaluations in hand: the loss at the 1,300M milestone (2.6477) is above
  the loss at 1,048.6M (2.6391) and above the best (2.6359 at 933.9M). The one evaluation that
  could change the letter of the grade is the one nearest the 1,000M milestone (step 15,250);
  P4 would hold only if it were above 2.6477 (a jump of 0.012 in 1,000 steps that nothing else
  in the curve shows) and still below the 800M milestone's value. It is requested and will be
  recorded; we expect it to confirm the failure.
- What it means: the 97.5M brain stopped improving on held-out text after about 7 of its 10
  passes over the 100M-word corpus, and lost 0.012 nats over the last three. Multi-pass
  over-fitting at this data size is expected; the 10-pass budget copied the BabyLM baselines.
  The grammar scores (P1-P3) are those of `best.pt`, step 14,250, so they are unaffected. A next
  base run can stop near 900M tokens and save about 30% of the card time.
- **The open discrepancy is settled.** On 2026-12-08 we read "best validation loss 2.6359 at
  step 16,219". That was the run's best loss as printed when the session ended at step 16,219;
  it belongs to step 14,250. `best.pt` is step 14,250, as `s1-minimal-pairs.json` says. Nothing
  was lost in a restart.

### S2 (graded on P1-P3; P4 waits for the last evaluation)

S2 finished on the Blade before 2026-12-12 10:00Z: step 17,134 of 17,134 (three passes), masked
validation loss on his held-out turns **5.1029** before step 1 (S1) and **2.4201** at best,
BLiMP-fast **0.644**, supplement-fast **0.676**.

- **P1 holds:** 5.1029 - 2.4201 = **2.6828** nats, against the 1.0 required.
- **P2 holds:** 2.4201 <= 3.2.
- **P3 fails:** BLiMP-fast 0.644 against S1's 0.7633, down **0.1193** (allowed: 0.03).
  Supplement-fast rose 0.664 -> 0.676; its five tasks include turn-taking and question-answer
  congruence, which are closer to conversation.
- **P4 is not graded yet:** the last evaluation's loss was not collected.
- **Decision (frozen rule):** S2's `best.pt` is the first candidate for his gate (`mv2-brain-v0`,
  written by the chain as a private GGUF on the Blade); the gate, not this entry, decides whether
  it replaces anything. P3 failed, so the next stage-2 run mixes stage-1 text back in: **S2r**,
  pre-registered below.
- Limits: one run; BLiMP-fast measures sentence-level grammar of plain text, which stage 2 does
  not train on, so part of the drop may be a shift in what the brain expects text to look like
  (his turns, with turn tokens), not lost knowledge; replay tests that.

### J1 (counts only; no accuracy has been read yet)

J1 ran on the Blade's CPU after S2 (954.3 s): **210** held-out pairs scored, **198** of them in
the "novel" subset (P3 is graded only if it has at least 50; it does), and 16 pairs whose
rejected reply appears as a chosen reply in a training conversation. The accuracies of S1 and
S2, the length baselines and the sign test are in `reports/j1-prefeval.json` and have not been
read by us; they are graded under J1's frozen text when copied. With 210 pairs, the 95% interval
on an accuracy is about +/-0.065.

### L1p-c: withdrawn, never scored

`scripts/dell_l1pc.ps1` ran once (2026-12-12 08:57-09:25Z, code 6d1dae5) and stopped with a CUDA
out-of-memory error at 09:17Z: 0 bytes of the Dell's 4 GB were free when it tried to allocate
150 MB, so another process held the card. No L1p-c number was ever written or seen. It is
**withdrawn** (2026-12-15, before any of its numbers exist): its question, whether a look-up
brain's blanket abstention hides a ranking, is now answered at the scale that matters by L1's
own calibration on the Blade (step 4c) and by the `--calibrate` output of L1b's arms, and at 17M
by T1's arm B below.

### T1: arm A stopped early, so only T4 can be graded, and it fails

What ran (the Dell, code 6d1dae5, `results/t1/t1-status.txt`):

| Step | UTC 2026-12-12 | Exit |
|---|---|---|
| v2 data build; v2 token build | 09:25-09:27 | 0, 0 |
| L1p's weights on dev-paired (the reference) | 09:27-10:04 | -1 (CUDA OOM, 0 bytes free) |
| arm A training | 10:04-10:49 | -1 at about step 900 of 2,610; nothing on stderr |
| arm A on v1 dev | -11:08 | 1 (CUDA OOM) |
| arm A on dev-paired (its `best.pt`: step 750) | 11:08-12:19 | 0 |
| arm B training | 12:19-14:14 | 0 (done: 3,480 steps, 870 of them replay) |
| arm B on v1 dev | 14:14-14:33 | -1 (CUDA OOM, 0 bytes free) |
| arm B on dev-paired | 14:33-15:43 | 0 |

The data build matched T1's text: 155,984 training conversations (answer 77,365, **missing
(twins) 26,431**, not-found 8,690, unanswerable 43,498; 882 answer records got no twin because
their paragraph had no other sentence), dev unchanged, `dev-paired.jsonl` 5,135 pairs. Half of the
training replies (78,619 of 155,984) are "I don't know".

**Grades under the frozen text.** "An arm that stops early ... would not count." Arm A stopped at
about a third of its steps, so **T1, T2, T3 and T5 are not graded**. T4 needs only arm B:

- **T4 fails:** arm B's BLiMP-fast **0.6154** < 0.6421 (supplement-fast 0.572).

**What the files show** (diagnostics, not grades; arm A is its step-750 checkpoint):

| On dev-paired (5,135 pairs) | Arm A, step 750 (stopped; not counted) | Arm B, done |
|---|---|---|
| Abstain rate on answer records | 0.9889 | 0.9330 |
| Abstain rate on twins | 0.9930 | 0.9562 |
| PD (twins minus answers) | 0.0041 | 0.0232 |
| Pairs: only twin / only answer / both abstained | 42 / 21 / 5,057 | 233 / 114 / 4,677 |
| AUROC of p_abstain, twins vs answers | 0.5838 | 0.6202 |
| Pairs where p_abstain is higher on the twin | 0.6313 | 0.6712 |
| Forced answerable F1 (abstain tokens forbidden) | 0.0826 | 0.1664 |
| Best masked validation loss | 0.6786 | 0.5507 |

- **Twins tipped the 17M brain into saying "I don't know" to almost everything**, including 93%
  of the questions whose result held the answer (L1p, trained without twins, abstained on 86% of
  them on v1 dev). The brain ranks twins a little above their originals (AUROC 0.62), but far too
  weakly to separate them, and when forced to answer it reads poorly (F1 0.17). At 17M parameters
  and 20M tokens of reading, this skill is out of reach whatever the data.
- Grammar: arm B lost 0.0567 of BLiMP-fast from its start (0.6721), against 0.1076 for L1p (no
  replay, no twins, 2,171 steps). Replay seems to have roughly halved the loss, but the two runs
  differ in data and steps, so that is not a measured replay effect.
- **The Dell's card is shared.** Four evaluations met "0 bytes free" (09:17, 09:42, 11:32
  recovered, 14:31Z), and arm A's training process ended with exit -1 and no message. Another
  process on the Dell took the 4 GB card at those times while our jobs used up to 3.97 GB of it.
  No more full-card jobs go to the Dell without a free-memory wait and retries.
- **Decision (2026-12-15, before L1b exists).** T1's rule chose L1b's data by T1's outcome; T1 has
  no outcome. Rather than repeat a 17M pilot that cannot read well enough to answer the question,
  L1b tests twins, and replay, directly at 97.5M with two arms and L1 as the reference. On the
  Blade that costs about three card-hours.
- Limits: one seed; greedy decoding; oracle retrieval; arm A is not a finished arm.

---

## Part 2. Pre-registrations (frozen 2026-12-15)

## L1b: twins and replay at 97.5M (frozen 2026-12-15, before any L1b data build on the Blade, any L1b training and any L1b scoring)

**Question.** L1 (97.5M, one pass of SQuAD 2.0 look-up conversations, no twins) told silent
results from answering ones only weakly (D = 0.088) and lost 0.044 of BLiMP-fast. At 17M, twins
produced near-blanket abstention (T1 above). At 97.5M, with a brain that reads much better (L1's
answerable F1 0.2164 against L1p's 0.0475), do twins teach it to see whether the answer is in what
came back, without trading its answers away? And does replaying stage-1 text keep its grammar?

**Machine and start.** The Blade's RTX 3070 (bf16), from S1's `best.pt` (step 14,250), with L1's
exact settings (`configs/l1-lookup-100m.json`: one pass, steps of 2 x 1024 x 8 tokens, AdamW lr
1e-4, 30 warm-up steps, cosine to 1e-5, evaluation every 100 steps and at start, seed 1337,
`best.pt` by masked loss on the build's own 2% held-out conversations).

**Data.** `squad-lookup-v2`, built on the Blade by `brain.lookup_data` v0.1.15 with
`--twin-pct 35 --paired-dev` from the same SQuAD 2.0 files: the T1 build. Its `train.jsonl`,
`dev.jsonl` and `dev-paired.jsonl` SHA-256 are expected to equal the Dell's (14009e86...,
3f3901c8..., 2baf610a...); they are reported, and any difference is stated beside the grade.
Tokens built with the stage-1 tokenizer, as for L1.

**Arms** (`scripts/blade_chain.sh` step 4e).
- **T:** one pass over `squad-lookup-v2`.
- **TR:** the same plus `--replay-data babylm26-strict-v1 --replay-every 4` (one step in 4 is
  plain stage-1 text; the budget grows by 4/3, so the look-up data gets arm T's steps).
- **Reference:** L1 (`runs/l1-lookup-100m-v1/best.pt`, trained on v1 without twins): its frozen
  `l1-eval.json` on `dev.jsonl` and its `l1-paired.json` on `dev-paired.jsonl` (step 4d).

**Measures.** On `dev.jsonl` (the frozen L1 measures, `brain.lookup_eval`, greedy): M1, M2 F1,
HasAns F1, NoAns accuracy, M3, D. On `dev-paired.jsonl` with `--calibrate`: PD, the pair counts,
AUROC of p_abstain (twins against answers), forced answerable F1. Grammar: BLiMP-fast of each
arm's `best.pt` from its `summary.json`.

**Predictions.**
- B1 (twins teach reading at this size): PD(T) >= PD(L1) + 0.20.
- B2 (it carries over to SQuAD's human-written unanswerables): D(T) on `dev.jsonl` >= 0.0878 + 0.05
  = 0.1378.
- B3 (answers are not traded away): HasAns F1(T) >= 0.2164 - 0.05 = 0.1664.
- B4 (replay keeps grammar): BLiMP-fast(TR) >= BLiMP-fast(T) + 0.02.
- B5 (grammar kept in absolute terms): BLiMP-fast(TR) >= S1's 0.7633 - 0.03 = 0.7333.
- B6 (replay does not cost the reading): PD(TR) >= PD(T) - 0.05.

**Decision rule.** An arm becomes the look-up stage of a gated brain only if, for that arm, D >=
0.20 and PD >= 0.20 and HasAns F1 >= 0.1664 and BLiMP-fast >= 0.7333 (L1's amended rule, plus the
paired reading and the answers). If neither arm qualifies: when an arm's AUROC (twins against
answers) is at least 0.75, the next design is a fixed abstention threshold on p_abstain, chosen on
the training build's held-out conversations and never on dev; when both AUROCs are below 0.75,
more look-up data is not the next step, a better-reading base is. Nothing here decides the gate.

**What would not count.** An arm that stops early or sees a different number of look-up steps; any
change to the data rule, the share, the configuration or the replay rate after the build; a
checkpoint chosen with any dev file; scoring before the arm's `summary.json` says done. B1 is not
graded if L1's `l1-paired.json` does not exist.

**Honest prior.** B1 is a coin flip: twins train exactly what PD measures, but at 17M they mostly
raised abstention everywhere, and half of the training replies are "I don't know" (L1's mix had
40%). B3 is the real risk for the same reason. B2 is less likely than B1 (SQuAD's unanswerable
questions differ from their answerable ones in wording; a twin keeps the wording). B4 and B6 are
likely; B5 is a coin flip (L1 lost 0.044 without replay; replay in one step of 4 would need to
recover about a third of that). One seed per arm; with about 5,000 pairs a PD difference of 0.02
is within noise.

**Prior work** (re-checked 2026-12-15). Removing the gold context to make a question unanswerable
is used to *evaluate* abstention: Wen et al. 2024 (arXiv 2404.12452; existing models abstained
less on SQuAD2 when context was removed), AbstentionBench (arXiv 2506.09038), CLADE (arXiv
2611.14355), and a study of small frozen RAG models (arXiv 2608.22228). Training on
related-but-silent excerpts is studied in larger models (arXiv 2403.01461; Neeman et al. 2022;
Yoran et al., arXiv 2310.01558, which trains models to ignore irrelevant passages rather than
abstain). We found no training of a from-scratch ~100M brain on paired answer-removed twins with
abstention measured on the same questions, and no 17M -> 97.5M comparison of it. That would be a
small, honest addition to the abstention literature if B1 holds, not a claim of anything more.

## S2r: stage 2 with stage-1 replay (frozen 2026-12-15, before any S2r run)

**Question.** S2 learned his turns well (masked validation loss 5.10 -> 2.42) but lost 0.119 of
BLiMP-fast. Does reading stage-1 text in every other step keep the grammar while he still learns
his own way of answering?

**Run** (`scripts/blade_chain.sh` step 10). From S1's `best.pt`, on `mv2-dialog-v1` (the same
private set, split and validation windows as S2), with S2's exact settings
(`configs/stage2-100m.json`: three passes, steps of 16,384 tokens, lr 1e-4, 30 warm-up steps,
cosine to 1e-5, evaluation every 25 steps and at start), plus `--replay-data babylm26-strict-v1
--replay-every 2`: every second step is plain stage-1 text, and the budget doubles so his turns
get exactly S2's 17,134 steps (34,268 steps in all, about twice S2's card time). `best.pt` by the
masked loss on his held-out turns. After it: J1 with S1, S2 and S2r side by side on the same
held-out pairs (`reports/j1-prefeval-s2r.json`), and S2r's private GGUF (`mv2-brain-v0r`). It runs
after PS1 in the chain. Weights, GGUF and samples stay on the Blade; reports hold counts and
scores only.

**Predictions.**
- R1 (grammar kept): S2r's BLiMP-fast >= S1's 0.7633 - 0.03 = 0.7333.
- R2 (his turns still learned): S2r's best masked validation loss <= S2's 2.4201 + 0.10 = 2.5201.
- R3 (no collapse from over-fitting): S2r's last evaluation is within 0.10 nats of its best.
- Reported, not predicted: J1 accuracy of S2r beside S1 and S2 (S2's has not been read; a
  prediction written now could not be fairly bounded), and supplement-fast.

**Decision rule.** If R1 and R2 hold, S2r replaces S2 as the first gate candidate
(`mv2-brain-v0r`) and later stages (preference, look-up) start from S2r. If R1 fails, the next
stage-2 run keeps replay every 2 and halves the learning rate. If R2 fails while R1 holds, the
trade-off is reported and the gate chooses between S2 and S2r. The gate, not this entry, decides
whether anything replaces his current brain.

**What would not count.** A changed set, split, configuration or replay rate after the first step;
a checkpoint chosen on anything but his held-out turns; scoring before `summary.json` says done.

**Honest prior.** At 17M, one step in four of replay seemed to halve the grammar loss of a
look-up stage (T1 arm B against L1p, not a clean comparison). Here the replay share is doubled
against a larger loss (0.119), so R1 is a coin flip. R2 is likely: his turns get the same steps,
and the replay steps only compete through the shared weights. R3 is a coin flip, as S2's P4 was.

---

## Results (Part 2)

### L1b

(not run yet; the Blade chain runs it after step 4d)

### S2r

(not run yet; the Blade chain runs it after PS1)
