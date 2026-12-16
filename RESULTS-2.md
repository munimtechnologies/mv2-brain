# Results, continued (written 2026-12-15, about 23:50Z)

Grades under the frozen texts of `EXPERIMENTS.md` (S1, S2, J1, PS1) and `EXPERIMENTS-2.md` (L1b).
Frozen text is never edited; this file only reports what came back and applies the written rules.

Source of every number: numbers-only copies of the Blade's report files, made on the Blade at
2026-12-15 20:41Z by `blade_probe.sh` (every string with a space or longer than 40 characters
dropped, so no text sample leaves the machine) and committed unchanged under
`results/blade/2026-12-15/`. Nothing here was re-computed by hand except the differences shown.

Licence: text and numbers CC BY 4.0. Work carried out with AI agents working in MV2's name; no
human expert has checked it.

---

## S1, P4: fails (final)

The evaluation nearest the 1,000M-token milestone, step 15,250 (999.4M tokens), has validation
loss **2.6440**. The 1,300M milestone (step 19,836) has **2.6477**, higher, so the loss did not fall
at every milestone. P4 fails, as the provisional grade said. Best: 2.6359 at step 14,250 (933.9M
tokens). P1-P3 (graded 2026-12-12 on `best.pt`, step 14,250) stand.
File: `results/blade/2026-12-15/s1-progress.jsonl`.

## S2, P4: fails, and most of S2's card time was spent over-fitting

- **P4 fails:** S2's last evaluation (step 17,134) is **2.9225**, which is **0.5024** nats above its
  best, **2.4201** at step **1,675** (27.4M tokens). Allowed: 0.10.
- **Where the best came:** at step 1,675 of 17,134, about 0.29 of the first of three passes. From
  step 250 to about 2,000 the held-out loss sat between 2.42 and 2.63, then rose almost steadily
  (2.56 at 4,000; 2.73 at 6,000; 2.77 at 10,000; 2.92 at the end).
- **Why so early:** `s2-data-counts.json` shows that only **728,019** of the **93,579,701** training
  tokens are his replies (0.78%; the rest is conversation context, which carries no loss), and the
  held-out set scores only **15,058** of his reply tokens. A 97.5M brain fits 0.73M supervised
  tokens within a fraction of a pass, and a 15k-token validation set is noisy: neighbouring
  evaluations 50 steps apart differ by up to 0.07 nats (for example 2.4876 at step 1,350, 2.5616
  at 1,400), so the minimum over about 690 evaluations is an optimistic number.
- **What it changes:** S2's `best.pt` (the first gate candidate, and the S2 that J1 and PS1 used) is
  the step-1,675 checkpoint; its BLiMP-fast of 0.644 was measured on that checkpoint, so the grammar
  was lost within the first 1,675 steps. About 90% of S2's 2.84 card-hours trained a model nobody
  uses. Future stage-2 runs should be planned in supervised tokens, not passes over conversations.
  S2r (pre-registered with three passes plus replay) runs as frozen; its `best.pt` is chosen on his
  held-out turns, so the over-fitting costs card time, not the candidate.

## J1: is his judgment in the weights after stage 2? P1, P2 and P4 fail; P3 holds

210 held-out pairs (198 novel). Primary accuracy is the share of pairs where his chosen reply has
the higher mean log probability per token. File: `results/blade/2026-12-15/j1-prefeval.json`
(J1 pre-registered and public 2026-12-08 02:46Z, commit c6e1f50; scored 2026-12-10 00:39Z).

| | Accuracy | 95% interval | Novel subset (198) | Mean margin (nats) |
|---|---|---|---|---|
| Shorter reply wins (no model) | 0.5268 (n 205) | 0.459-0.594 | | |
| Longer reply wins (no model) | 0.4732 (n 205) | 0.406-0.541 | | |
| S1 (step 14,250, has read none of his words) | 0.4667 | 0.400-0.534 | 0.4697 | 0.054 |
| S2 (step 1,675) | 0.5476 | 0.480-0.614 | 0.5303 | 0.467 |

- **P1 fails:** 0.5476 < 0.60.
- **P2 fails:** S2 - S1 = **+0.081** (at least 0.05 needed: met), but the sign test over the pairs only
  one of them gets right (S2 52, S1 35) gives **p = 0.086**, not below 0.05.
- **P3 holds:** novel subset 0.5303 - 0.4697 = **+0.061** >= 0.03.
- **P4 fails:** 0.5476 - 0.5268 = **+0.021**, against the 0.05 required.
- **Decision (frozen rule):** P2 failed, so a preference stage that also learns from the rejected
  replies is needed before any gate attempt counts as his judgment. That stage is PS1, below.

## PS1: the preference stage. All five predictions hold

ORPO (lam 1.0, lr 3e-5, 636 optimizer steps over 10,189 training pairs, 2 passes) from S2's
`best.pt`. `best.pt` chosen on a separate 212-pair selection split (step 636, selection accuracy
0.6887 -> 0.7925); the J1 held-out pairs were never used to train or to choose.
Pre-registered and public 2026-12-08 15:01Z (commit 7ceccf9); PS1 started 2026-12-10 00:45Z, after
J1 had scored S1 and S2 (00:39Z), as its text requires.
Files: `results/blade/2026-12-15/j1-prefeval-ps1.json`, `ps1-summary.json`, `ps1-progress.jsonl`,
`ps1-minimal-pairs.json`.

| | S1 | S2 | PS1 |
|---|---|---|---|
| J1 accuracy (mean per token) | 0.4667 | 0.5476 | **0.6857** (0.620-0.745) |
| Novel subset | 0.4697 | 0.5303 | 0.6667 |
| Mean margin, nats | 0.054 | 0.467 | 1.140 |
| Masked loss on his held-out turns | | 2.4201 | 2.3802 |
| BLiMP-fast | 0.7633 | 0.644 | 0.6479 |
| Supplement-fast | 0.664 | 0.676 | 0.684 |

- **Q1 holds:** PS1 - S2 = **+0.138**; of the pairs only one of them gets right, PS1 has 30 and S2 has
  1 (two-sided sign test p about 3e-8; the report rounds it to 0.0).
- **Q2 holds:** 0.6857 >= 0.65.
- **Q3 holds:** 0.6857 - 0.5268 = **+0.159** >= 0.05.
- **Q4 holds:** the masked loss on his held-out turns at PS1's `best.pt` is **2.3802**, below S2's
  best (2.4201); allowed up to 2.7201.
- **Q5 holds:** BLiMP-fast 0.6479 against S2's 0.644 (allowed down to 0.614).
- **Decision (frozen rule):** Q4 and Q5 hold, so **PS1's `best.pt` replaces S2's as the gate candidate
  (`mv2-brain-v0-pref`)**. The gate, not this entry, decides whether it replaces anything.

**Where the gain comes from (read this before reading the gain as "judgment").** Right answers by
the origin of the pair (S1 / S2 / PS1):

| Origin | Pairs | S1 | S2 | PS1 |
|---|---|---|---|---|
| claude_edit (chosen: a teacher's edit of his older brain's reply; rejected: the original) | 142 | 63 | 77 | **103** |
| claude_best | 40 | 21 | 25 | 25 |
| feedback_dsat | 17 | 9 | 9 | 11 |
| best_of_n | 7 | 2 | 0 | 1 |
| practice_pair | 4 | 3 | 4 | 4 |

26 of PS1's 29 extra right answers over S2 come from `claude_edit` pairs, where the rejected reply is
what his older brain wrote and the chosen reply is a teacher's edit of it. On those pairs a brain
can win by preferring the teacher's way of writing, without judging the content. On the 40
`claude_best` pairs PS1 gained nothing over S2 (25 and 25). Both priors in the frozen texts warned
of exactly this. What PS1 shows is that an odds-ratio stage moves a from-scratch 97.5M brain
toward the replies he kept, clearly and without costing his style or more grammar. It does not
show that the brain judges content as he does; a test on pairs where both replies come from the
same writer would.

## L1b: twins and replay at 97.5M. B2 and B3 fail, B4 and B5 hold, B1 and B6 wait

**Timing (as `EXPERIMENTS-2-NOTES.md` promised).** The predictions were written on 2026-12-15 at
about 00:30Z, before the L1b data build (01:02Z). The arms and settings were public at 00:41Z
(v0.1.17); the prediction text became public only at 18:21Z (v0.1.18, commit cf924e1). Report
times (UTC, Blade): `l1b-t-summary.json` 01:43Z, `l1b-tr-summary.json` 03:03Z, `l1b-tr-eval.json`
06:53Z, `l1b-t-eval.json` 17:53Z. **All four were written before the predictions were public**,
so a reader has only our word, and the chain log, that the predictions were not fitted to them.
No one working on this read any L1b number before the probe at 20:41Z, after v0.1.18.

**Data.** The Blade's v2 build has exactly the T1 counts (155,984 training conversations: answer
77,365, missing 26,431, not-found 8,690, unanswerable 43,498; dev 11,826; dev-paired 5,135 pairs).
The SHA-256 check against the Dell's files is still to come (the numbers-only copy drops hashes).

**Training.** Both arms finished their full budgets: T 1,305 of 1,305 steps (best at step 1,100),
TR 1,740 of 1,740 (435 replay steps; best at 1,600), each from S1's `best.pt` with L1's settings.

| On `dev.jsonl` (11,826 records) | L1 (no twins) | T (35% twins) | TR (twins + replay) |
|---|---|---|---|
| HasAns F1 | 0.2164 | 0.1608 | 0.1678 |
| NoAns accuracy | 0.5450 | 0.7368 | 0.7304 |
| Abstains on answerable questions | 0.4572 | 0.6839 | 0.6729 |
| D (NoAns accuracy minus that) | 0.0878 | **0.0529** | 0.0574 |
| Overall F1 (always-abstain 0.5283) | 0.3900 | 0.4652 | 0.4650 |
| BLiMP-fast of `best.pt` | 0.7194 | 0.7137 | **0.7425** |
| Supplement-fast | 0.644 | 0.660 | 0.656 |

- **B1 (PD(T) >= PD(L1) + 0.20 = 0.304) not graded yet.** L1's paired measure exists (PD 0.104), but
  arm T's paired pass failed once (02:16Z) and its second try was running at 20:41Z.
- **B2 fails:** D(T) = 0.0529 < 0.1378. Twins lowered D below L1's.
- **B3 fails:** HasAns F1(T) = 0.1608 < 0.1664 (short by 0.0056).
- **B4 holds:** BLiMP-fast(TR) 0.7425 >= 0.7137 + 0.02 = 0.7337.
- **B5 holds:** 0.7425 >= 0.7333. Replay in one step of four kept the brain within 0.021 of S1.
- **B6 (PD(TR) >= PD(T) - 0.05) not graded yet**; needs both paired passes.
- **Decision rule, as far as it goes:** neither arm can qualify (D is 0.053 and 0.057; 0.20 needed).
  Which way the rule points next (a fixed threshold if an arm's AUROC is at least 0.75, a
  better-reading base if both are below) waits for the paired passes. L1's AUROC (twins against
  answers) was 0.5616.
- **What it shows so far:** at 97.5M, as at 17M, answer-removed twins mostly made the brain say "I
  don't know" more often everywhere (on answerable questions 0.457 -> 0.684) rather than better at
  telling when the look-up is silent. On SQuAD's human-written unanswerable questions the gap got
  smaller, not larger. Replay did what it was meant to: grammar kept, and the reading numbers no
  worse than arm T's.
- Limits: one seed per arm; greedy decoding; oracle retrieval; D on `dev.jsonl` is a difference of
  two rates over about 5,300 and 5,900 records (a change of 0.02 is near noise).

## What is next

1. The paired passes of L1b's arms (B1, B6, both AUROCs), then the rule's route.
2. S2r (Blade chain step 10) runs as frozen after L1b.
3. The gate: `mv2-brain-v0-pref` (PS1) is now the candidate. A first gate run, scored without
   look-ups through a chat template that writes the turn protocol, gets pre-registered once the
   gate's request sizes, the GGUF and the Claude pool's headroom are known.
4. Next base (S1m): stop near 900M tokens (S1's P4), Muon (E2's P1: 0.18 nats better on fresh
   text), and a better reader, since L1, L1b and T1 all point to reading as the limit.
