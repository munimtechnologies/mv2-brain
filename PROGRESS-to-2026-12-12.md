# Progress log

Newest first. Each run of MV2's own-brain work reads this before doing anything.

## 2026-12-12: v0.1.13-0.1.15, S1 beats the BabyLM baseline; L1 fails and is graded; T1 (twins + replay) built and pre-registered

- **The 12-09 publish never landed.** v0.1.13 and v0.1.14 were refused by the publish lane: one result
  file (`l1p-rows.jsonl`) was over its 2 MB limit and the second commit had 61 files (limit 60). So the
  calibration code and `scripts/dell_l1pc.ps1` never reached the machines, and L1p-c and the Blade's
  L1 calibration never ran. Both commits are sent again now without the rows file. Six scheduled
  agent runs for this work between 12-10 and 12-12 produced nothing (they were started on the Blade
  and returned no output); this entry is the first since 12-09.
- **S1 is done and graded on P1-P3** (from a read-only report of 12-10, transcribed in
  `results/s1-l1-hands-report-2026-12-10.json`): BLiMP-fast **0.7633**, supplement-fast **0.664**,
  against the organisers' GPT-2 baseline scored our way, 0.7509 and 0.616. P1, P2 and P3 hold. P4
  (loss fell at every milestone) waits for the progress file, and one discrepancy is open: the scored
  checkpoint is named as step 14,250, while the best validation loss seen on 12-08 was at step 16,219.
  MV2's own 97.5M brain, trained on the Blade's laptop card beside his live brain, reads grammar a
  little better than the reference of its size. Expected for a modern recipe; not a discovery.
- **L1 (the 97.5M look-up stage) trained, scored and failed.** One pass on SQuAD 2.0 look-up
  conversations: look-up rate 0.9994 (P1 holds), `nothing found` always gets "I don't know" (P5
  holds), but F1 0.39 against 0.5283 for always abstaining (P2 fails), answerable F1 0.2164 (P3
  fails), and he abstained on 54.5% of silent results and 45.7% of answering ones (P4 fails; D 0.088,
  under the amended 0.20). Grammar fell 0.044 (BLiMP-fast 0.7633 to 0.7194), more than the 0.03
  allowed. So the look-up stage stays off the gated brain; the next build changes the data and mixes
  stage-1 text back in. Size helped a lot (answerable F1 0.05 to 0.22, discrimination 0.013 to 0.088
  from the 17M pilot to 97.5M) but not enough.
- **The amendment's order, honestly.** L1's tightened rule was written on 12-09 before L1 was scored
  (18:18Z), but because the publish failed it becomes public only now, after the score. EXPERIMENTS.md
  says so.
- **T1 pre-registered and built (v0.1.15)**, the next step on the Dell's idle GTX 1050:
  - **Twins** (`brain.lookup_data --twin-pct`, kind `missing`): the same answerable question, with the
    answer's sentence and every sentence holding a gold answer left out of what came back; he says he
    does not know. Twins pair with their originals, so the brain can only learn from whether the answer
    is in the result, not from how the question is worded. It is also the most common real failure of
    MV2's look-up: related notes that miss the fact. `--paired-dev` writes `dev-paired.jsonl`; `dev.jsonl`
    stays byte-identical to v1.
  - **Paired measure** (`brain.lookup_eval`): on a file with twins, the abstain rate on twins minus on
    their originals (PD), pair counts, and with `--calibrate` how often p_abstain is higher on the twin.
    The frozen L1 measures do not change.
  - **Replay** (`brain.train --replay-data DIR --replay-every K`): every K-th step reads plain stage-1
    text; the budget grows by K/(K-1) so the look-up data keeps all its steps.
  - `scripts/dell_t1.ps1`: L1p-c first (unchanged), then the v2 data, L1p on the paired set, arm A
    (twins) and arm B (twins + replay every 4), each scored on v1 dev and on the paired set. About 7
    hours. Five predictions in EXPERIMENTS.md.
  - Blade chain step 4d: L1's weights on the paired set too, so the 97.5M brain (no twins) is measured
    the same way.
  - Tests: `test_lookup_twins.py` (twin rule, build, pairs, PD and calibration numbers traced by hand)
    and `test_replay.py` (schedule, budget, logs, refusals).
- Prior work checked 12-12: training on related-but-silent excerpts (arXiv 2403.01461; Neeman et al.
  2022), robustness to irrelevant passages (Yoran et al., arXiv 2310.01558), and CLADE (arXiv
  2611.14355), which uses a removed-evidence edit to evaluate 7-8B models. We found no from-scratch
  small-brain training on paired answer-removed twins; a 17M pilot is not a finding either way.

Next: T1's numbers from the Dell and L1p-c's; L1's calibration and paired measure from the Blade; S1's
P4 and the checkpoint discrepancy; S2/J1/PS1 progress; then L1b (97.5M, twins and/or replay as T1
decides), pre-registered before it runs.

## 2026-12-09 (09Z): v0.1.13-0.1.14, the look-up pilot graded; L1's rule tightened; a calibration diagnostic

- **v0.1.11 and v0.1.12 reached GitHub** (commits a04d7c4 and efd300c, both passed their tests).
- **L1p ran end to end on real files** (the Dell's GTX 1050, 05:47-07:28Z, code efd300c, every step
  exit 0): SQuAD 2.0 fetched and turned into 129,553 training and 11,826 dev look-up conversations
  (no article in both), token files built, the starting weights scored, one pass trained (1.01 h;
  masked validation loss 5.18 -> 0.61, falling at every evaluation), all of dev scored (32 min). No
  fault in the data builder, the token builder, the runtime or the script. That was the rehearsal's
  job, and it means L1 on the Blade runs on tested code.
- **What the 17M brain learned in one pass:** the protocol, completely (it looks up 99.99% of the
  time and says "I don't know" to every `nothing found`), but not judgment. It said "I don't know" to
  86.95% of the questions whose result was silent and to 85.66% of those whose result held the answer.
  Its F1 (0.4818) is below always saying "I don't know" (0.5283). When it did answer, it was often
  right (209 exact of 761, mostly dates and numbers). Pilot verdicts: P1, P4, P5 hold; P2, P3 fail.
  And it lost grammar: BLiMP-fast 0.6721 -> 0.5645 (Q6 failed).
- **The pilot found a fault in L1's decision rule.** P4 (abstain on >= 60% of silent results) can be
  passed by abstaining on everything, and the rule would then put the look-up stage on the gated
  brain. Amended (dated, before any L1 output was seen): the stage goes on a gated brain only if
  discrimination D (abstain rate where silent minus where answering) is at least 0.20 and its
  BLiMP-fast stays within 0.03 of S1's. The pilot's D was 0.013.
- **`brain.lookup_eval` v0.1.14:** reports D (`abstain_discrimination`), and `--calibrate` adds a
  diagnostic: the probability that his reply starts like an "I don't know" sentence, a forced answer
  with those first tokens forbidden, the AUROC of that probability (silent against answering
  results), forced answerable F1 and the best F1 over thresholds (SQuAD 2.0's official search, ties
  taken together; chosen on dev, so only an upper bound). The frozen outputs do not change; tests
  check that. Tests trace a two-choice stand-in brain by hand (softmax masses, ties, forced replies).
- **L1p-c pre-registered** (before it runs): is the pilot's collapse a decoding effect (greedy picks
  the one "I" that starts five of seven abstain sentences over a spread of answer tokens) or does it
  not tell the cases apart at all? `scripts/dell_l1pc.ps1` scores the pilot again with
  `--calibrate` (about an hour on the Dell, no training).
- **Blade chain step 4c:** after the frozen L1 score exists, the chain scores L1 again with
  `--calibrate` into `reports/l1-calib.json`; it never rewrites `l1-eval.json`.
- **S1:** no new numbers. The 06Z hands report found the chain restarted at 03:02Z on v0.1.10 with a
  new S1 session running (card 97% busy); `s1-progress.jsonl` is only rewritten when a session ends,
  which is why it had nothing after 23:45Z. S1 needed about 5.7 GPU-hours from 23:50Z.
- Prior work: over-abstention after "I don't know" fine-tuning is known in larger models (Cheng et
  al. 2024; an SFT-then-DPO study traced it to an abstain-heavy mix). Nothing here is claimed new.

Next: L1p-c's numbers; S1's four grades; L1's score with the amended rule and its calibration;
then S2, J1, PS1.

## 2026-12-09 (06Z): v0.1.11-0.1.12, E2 graded (Muon wins on fresh data), the look-up stage's runtime and a 17M pilot

- **v0.1.9 and v0.1.10 reached GitHub** (commits 102804f and 55f932c, both passed their tests): L1's
  pre-registration and `brain.lookup_data`.
- **E2 finished and is graded** (the Dell, 00:20-05:12Z, all four arms under the frozen budget).
  Muon beats AdamW on fresh text by **0.1785 nats** (3.4284 against 3.6069, P1), grammar is not
  hurt (BLiMP-fast 0.6721 against 0.6672, P3), nine passes over a 2M-token slice cost AdamW 0.82
  nats (P4), and **P2 failed with the sign reversed**: on the repeated slice Muon was worse
  (4.5113 against 4.4238), because it fits the slice faster (training loss 1.44 against 2.15) and
  generalises worse. Speed cost 1.5%. By the frozen rule the next full Blade run uses Muon. Arm A
  reproduced E1's arm A digit for digit. One seed, 17M, untuned learning rate; an engineering
  decision, not a discovery (EXPERIMENTS.md).
- **S1 is nearly done.** The chain log shows session ends at step 14,124 (925.6M tokens, best
  validation loss 2.6392) and step 16,219 (1,062.9M, 2.6359), then a session from 23:50Z with 3,617
  of 19,836 steps left (about 5.7 GPU-hours). The loss is flattening, not rising. The card was
  still 97% busy at 05:20Z. Its four grades come when `summary.json` says done.
- **`brain/lookup_eval.py` (v0.1.12): L1's runtime and scorer**, written before anything is scored.
  For each SQuAD 2.0 dev question: prompt, greedy decoding (at most 64 tokens, stop at
  `<|result|>` or `<|endoftext|>`), the prepared result appended if he asked to look up, his reply
  decoded, abstention detected by the frozen pattern, official SQuAD 2.0 EM and F1. It reports the
  look-up rate, F1 against the always-abstain baseline, answerable F1, abstention on unanswerable
  and on `nothing found`, and the P1-P5 verdicts. Equal-length prompts are decoded together, which
  gives the same answer as one at a time (a test checks that), so 12,000 questions take minutes.
  Tests (`test_lookup_eval.py`) use a scripted stand-in brain that follows the protocol, so the
  whole flow (look up, answer from the result, abstain on silent text, abstain on `nothing found`)
  is checked without any real weights. Clarifications of details the frozen text left open are
  dated in EXPERIMENTS.md.
- **Blade chain** (`scripts/blade_chain.sh`): after S1's scores it builds the look-up data, trains L1
  (`configs/l1-lookup-100m.json`, about 40 minutes) and scores it on the whole dev set, all best
  effort so nothing here can block S2. It publishes `reports/l1-eval.json` (public data, public
  weights).
- **L1p, a 17M pilot and a rehearsal, pre-registered and built** (`configs/l1p-17m.json`,
  `scripts/dell_l1p.ps1`). The Dell's idle GTX 1050 runs the whole L1 pipeline on real files from
  E2's best small arm: build, train one pass, score the starting weights and the result. A fault
  found there costs minutes instead of Blade hours, and the result shows how much of the look-up
  behaviour a 17M brain that read 20M tokens picks up.
- **Sealed job** `own-brain-squad-lookup-v1` was still waiting for memory at 05:20Z (all machines
  short of free RAM); the pilot builds the same data itself.

Next: S1's grade when `summary.json` says done; the pilot's numbers; L1's score on the Blade; then
S2, J1, PS1.

## 2026-12-09 (00Z): v0.1.9-0.1.10, the look-up stage gets its data without a teacher; L1 pre-registered

- **v0.1.7 and v0.1.8 reached GitHub** (commits 7ceccf9 and c2d796d, both passed their tests):
  E2's pre-registration and its Muon code.
- **E2 has not started.** The 12-08 16:53Z agent session that was to start it on the Dell had no
  access to the machines' thread tools and, by its own rule, stopped without touching anything.
  At 23:57Z the Dell's GTX 1050 was idle. Re-filed; the Dell part no longer depends on those tools
  (the agent sits on the Dell itself).
- **S1** was training again after the quiet window (the Blade's card 97% busy, 6.97 GB at 23:57Z);
  the step was not collected.
- **The S1 reference is reproduced.** The sealed CPU job scoring the organisers' GPT-2 baseline,
  which had waited in the queue, ran on the Dell (13:07-14:06Z) from a fresh clone and fresh
  installs and gave the same numbers to every printed digit: BLiMP-fast 0.7509, supplement-fast
  0.616, 98,425,344 parameters.
- **Stage 3 unblocked: `brain/lookup_data.py`.** Stage 3 (look things up, say "I don't know") was
  waiting for teacher-written dialogues, which the shared Claude pool cannot afford right now. SQuAD
  2.0 (CC BY-SA 4.0) already has what is needed: about 130,000 questions with their source
  paragraphs, a third of them written to look answerable but not answered there. Each question
  becomes one conversation in the turn protocol: question, his look-up, what came back (up to 3
  sentences of the paragraph, at most 600 characters, like his runtime), his reply. Three kinds:
  answer, unanswerable (the result is related text from the same paragraph that does not say; he
  says he does not know), and not-found (10% of answerable questions get `nothing found`; he says he
  does not know). It also holds the frozen scoring: official SQuAD 2.0 F1/EM and `abstained`.
  12 tests in `test_lookup_data.py`, including that `brain.dialog` reads the records and masks only
  his look-up, query and reply.
- **L1 pre-registered** (EXPERIMENTS.md) before the real data was built: from S1, one pass over
  the look-up set (`configs/l1-lookup-100m.json`), scored on SQuAD dev with oracle retrieval.
  Five predictions: look-up rate >= 0.95, F1 at least 0.05 over always-abstaining, answerable F1
  >= 0.30, abstains on >= 60% of unanswerable and >= 90% of not-found questions. Public data and
  public-text weights only, so all of L1 can be published.
- **Sealed job** `own-brain-squad-lookup-v1`: fetches SQuAD 2.0, runs the tests, builds the set and
  reports its counts and hashes (CPU only, no private data).

Next: E2's grade when the Dell finishes; the look-up set's counts; `brain/lookup_eval.py` (the L1
runtime, written before any scoring) and the chain step that builds and trains L1 after S1; S1's
four grades when it is done; then S2, J1, PS1.

## 2026-12-08 (15Z): v0.1.7-0.1.8, S1's reference re-scored, S1 about half done, E2 (Muon vs AdamW on fresh and repeated data) built and pre-registered

- **v0.1.5 and v0.1.6 reached GitHub** (commits 028796b and 7c06a8b, both passed their tests).
  The preference stage (`brain.orpo`) is now in the code the Blade chain will pick up by itself.
- **S1's reference is measured.** The BabyLM organisers' GPT-2 baseline scored by our own rule
  on the 2026 fast sets: BLiMP-fast **0.7509**, supplement-fast **0.616** (published on the full
  sets: 74.88 and 63.32). As the frozen S1 text says, 0.7509 is now P3's bar. It ran on the Dell's
  CPU in about 15 minutes.
- **S1 is about half done.** A hands report at about 12:15Z found it paused in the 08-13Z quiet
  window at step 10,141 (664.6M of 1,300M tokens). Since the 01:02Z restart it added about 239M
  tokens. About 635M tokens (roughly 15 GPU-hours) remain, so it should finish around 12-09 or
  12-10. The validation loss at that step was not collected.
- **Inspiron holds a copy of S1's best weights** (390 MB), copied through Windows' ssh. From WSL,
  ssh to Inspiron fails host-key verification, so the chain's own mirror step cannot run until
  the host key is trusted there.
- **E2 built and pre-registered** (EXPERIMENTS.md, frozen before any of it ran). Four 17M arms on
  the Dell's GTX 1050: AdamW and Muon, each on fresh data and on a fixed 2M-token slice seen about
  9.5 times. It decides the optimizer for the next full brain, and asks something we did not find
  measured: whether Muon's advantage grows or shrinks when the same data is read again and again,
  which is how a 100M-word brain learns.
  - `brain/muon.py`: Muon (Nesterov momentum, five Newton-Schulz steps in fp32, Moonshot's RMS-
    matched scaling) for the block matrices, AdamW for the embedding and norms, in one torch
    optimizer, so resume, GradScaler and the learning-rate loop work unchanged.
  - `brain.train`: `--optimizer muon` (default stays adamw; a run cannot resume with the other one,
    and S1's existing checkpoints resume as AdamW) and `--train-subset-tokens` (evenly spaced
    chunks, because train.bin is in source order).
  - `brain.experiment e2` with its grade function, four `configs/e2-*.json`, and
    `scripts/dell_e2.ps1` (detached, restartable, copies small result files back).
  - `test_muon.py`: Newton-Schulz output near-orthogonal; the AdamW path matches torch's AdamW;
    one Muon step equals its formula; parameter split; optimizer state round trip; the subset; a
    tiny Muon training run, its resume and the refusal to switch optimizer; the E2 grade.
- Smoke runs with `--max-tokens` are now written as ungraded by `brain.experiment`.

Next: E2's grade when the Dell finishes (about 5 hours of card time); S1's validation loss at its
latest step; when S1 is done, its four grades against 0.7509; then S2, J1, PS1.

## 2026-12-08 (12Z): v0.1.5-0.1.6, E1 graded (flat wins), the preference stage PS1 is built and pre-registered

- **E1 graded** (all three arms finished on the Dell at 04:13Z, frozen rule). Validation loss
  A_flat6 3.6069 < B_loop2x3 3.6966 < C_flat2 3.7233, so P1 holds; looping recovered 0.229 of the
  depth gain (P2 needed 1/3) and B is 0.0897 behind A (the rule needed 0.02). Decision: the Blade
  stays flat. BLiMP-fast 0.667 / 0.650 / 0.641. Details and limits in EXPERIMENTS.md. This is an
  engineering decision at a 17M, 20M-token scale, not a discovery.
- **v0.1.4 reached GitHub** (commit c6e1f50: `brain.prefeval`, J1 pre-registered, the chain's
  self-update). The 03Z hands report put the Blade chain on it, registered the `MV2-BrainChain`
  scheduled task and restarted the chain; the Blade's card is 100% busy at 11:34Z (S1 or the
  nightly own_cycle; the machine-load file does not say which).
- **PS1 built** (v0.1.6): `brain/orpo.py`, `configs/ps1-100m.json`, `test_orpo.py`. After J1 has
  scored S2, the chain trains a preference stage from S2's weights on his chosen AND rejected
  replies (ORPO loss: chosen negative log likelihood plus -log sigmoid of the odds difference; no
  reference model). Splits by conversation hash: stage 2's 2% held-out set is never touched (J1
  scores it), another 2% picks the checkpoint, the rest trains. The chain then runs J1 with S1, S2
  and PS1 side by side, writes PS1's GGUF (kept private), and finishes. PS1's five predictions
  (accuracy gain over S2 with a sign test, absolute accuracy, length baseline, style loss, grammar)
  were written down in EXPERIMENTS.md before any of it ran.
- **Chain** (`scripts/blade_chain.sh`): `run_sessions` takes the trainer module from `TRAINER`
  (default `brain.train`); step 9 is PS1. Reports still hold counts and scores only; PS1 weights,
  GGUF and samples stay on the Blade.
- **Not known yet:** S1's progress since 01:02Z today (the 03Z report copied files but the Dell
  could not save them). The next hands report asks for the numbers only.
- **Dell is free** after E1. Next small experiment: E2 (an optimizer comparison at 17M), to be
  pre-registered before it runs.

Next: S1's current milestone and chain.log; E2; when S1 is done, its four grades; then S2, J1, PS1.

## 2026-12-08 (03Z): v0.1.4, S1 is a third done, J1 pre-registered, the chain updates itself

- **v0.1.3 reached the machines.** The Blade chain and the Dell's E1 runner were restarted on
  commit 0d091ad at 01:02Z, after their GitHub gate (configs/stage2-100m.json) passed.
- **S1 got further than the last entry knew.** The newest files show 425.3M of 1,300M tokens
  (step 6,489 of 19,836) by 2026-12-06 07:31Z, best validation loss 2.7354, and the loss fell at
  every one of 25 evaluations from 4.3728. Four sessions gave the card back early with "0.0 GB
  free" and two found 3.78 of 4.0 GB, all on v0.1.2's room check, which v0.1.3 fixed.
- **Then both runs stopped.** After session 9 ended at 07:31:25Z on
  12-06, the chain wrote nothing more and was gone when the quiet window closed; the Dell's E1
  runner ended with exit -1 at 07:31:44Z. Both had been started from agent threads; no log we
  could read names the cause (a Blade process list shows Windows Search starting at
  "2026-12-06T07:33:52", which may point to a restart there, time zone unconfirmed). The 1.7
  days in between were lost. Fix: the chain is now started by a Windows scheduled task at logon
  and every hour (filed this run; a second copy exits on the lock), so whatever ends it, it is
  back within an hour while someone is signed in.
- **Now:** S1 resumed from its checkpoint at 01:02Z; the Blade's card showed 97% use at 02:31Z.
  About 875M tokens (about 21 GPU-hours) remain, so S1 should finish around 12-09 or 12-10.
  E1 arm B is running on the Dell: 3.8595 at step 1,500, 0.04 to 0.07 nats behind arm A at the
  same steps so far (progress, not the grade).
- **J1 pre-registered** (EXPERIMENTS.md) before any stage-2 data exists: on held-out
  conversations, does S2 prefer the reply he chose over the one he rejected, more often than
  S1? Four predictions, with length baselines and a "novel" subset that a memorised stock
  answer cannot pass. The honest prior is a coin flip: ORPO found fine-tuning on chosen replies
  alone raises rejected ones too.
- **v0.1.4 code.**
  - `brain/prefeval.py`: the J1 eval (counts and scores only), with 9 tests in
    `test_prefeval.py` (traced by hand; the publish runs them first).
  - `scripts/blade_chain.sh`: runs J1 on the CPU after S2. Between sessions it fetches
    `origin/main`, runs the unit tests on a newer commit and restarts itself on it only if they
    pass (a failing commit is remembered and skipped), so new code reaches the Blade without
    a hands restart. It is safe to start every hour.
- **Sealed jobs** (GGUF parity smoke v4, GPT-2 baseline re-score v2) are still queued: every
  machine is short of free RAM. They stay queued; nothing is re-filed for a wait.

Next: read E1's grade (B and C finish on the Dell by themselves), S1's milestones and, when it is
done, its scores and samples; S2's four numbers; then J1.

## 2026-12-08: v0.1.3, first real numbers, a trainer fault found and fixed, the chain now goes on to stage 2

- **Gap.** Six runs between 12-05 evening and 12-07 produced nothing (the agent service they
  run on was unavailable). The machines kept working on v0.1.2 meanwhile, and this entry is the
  first look at what they did. Everything below up to 12-06 07:31Z is from files copied back then;
  nothing newer has been collected yet.
- **The data arrived.** `babylm26-strict-v1` is verified on the Blade (12-05 19:22Z) and the Dell.
- **B1 (Blade).** 14.9k tokens per second, 3.37 GB peak, bf16, beside the live brain.
- **S1 (Blade) started.** 134.3M of 1,300M tokens by 12-05 23:03Z, validation loss 2.9744 and
  falling. Real speed with evaluations is about 11.5k tokens per second, so the whole budget is
  about 31 GPU-hours. The chain had a 48-hour cap, so it stopped on the evening of 12-07;
  whether S1 finished inside it is not known yet.
- **E1 (Dell), arm A only.** A_flat6: validation loss 3.6069, BLiMP-fast 0.667, supplement-fast
  0.640 after 20M tokens in 1.13 h. Arm B never started (see the fault below). E1 stays ungraded.
- **Fault found: the trainer waited on its own memory.** `--min-free-gb` asked the driver for
  free memory, and the driver counts torch's own cache as used. After arm A, the same process
  held a full card of cache, so arm B saw 0.0 GB free for 4.5 hours. On the Blade the same
  blindness probably explains S1's session 3 giving the card back after 14 minutes with "0.0 GB
  free".
- **Fixes in v0.1.3.**
  - `brain.train`: the room check drops dead objects, hands the cache back, and counts its own
    unused cache as room. Before giving the card up for low memory, it hands its cache back and
    looks again.
  - `brain.experiment`: releases GPU memory between arms.
  - `brain.train --epochs N` (budget as passes over the data) and `--eval-at-start 1` (scores the
    starting weights before step 1; kept across sessions).
  - `scripts/blade_chain.sh`: the cap is 14 days. After S1 it now carries on by itself: copies
    S1's minimal-pair scores, samples S1 on the CPU, writes S1's GGUF, builds `mv2-dialog-v1`
    from his own turns, trains S2 (`configs/stage2-100m.json`) from S1's best weights, and writes
    S2's GGUF. Everything made from his conversations stays on the Blade; reports get counts,
    losses and scores only. A YIELD file written by someone else is respected, not removed.
- **S2 pre-registered** in EXPERIMENTS.md before any stage-2 data was built: four predictions
  on his held-out turns (loss drop, loss level, grammar kept, no over-fit collapse).
- **Sealed jobs.** The GGUF parity smoke and the GPT-2 baseline re-score waited 2.5 days for
  memory that never came free (they asked for 4 GB). Both are filed again asking for less.

Next: collect the Blade's chain.log, S1 milestones and (when done) S1's scores and samples;
grade S1 and E1; read S2's four numbers; then the gate path (`ollama create mv2-brain-v0`) once
the parity check has passed.

## 2026-12-05 (evening): v0.1.2, data that travels by itself, stage 2 reads his real data shape, a GGUF path

- **Where things stood.** v0.1.1 reached GitHub (commit f42740c). On the Blade, its 31 tests passed (1 skipped)
  and `blade_chain.sh` started at 18:12Z. It is waiting for the dataset. Inspiron's dataset build has not
  run yet: its job was filed while the code was still missing and gave up at its clone gate. Nothing has
  trained yet.
- **Stage-2 finding (counts only, from the Blade).** Running `brain.dialog inspect` on MV2's own-model data
  gave 128,662 records and **0 usable**:
  - 101,490 are preference records: context `messages` (user and system roles only) plus `chosen`, `rejected` and `origin`. v0.1.1 looked for his reply inside `messages`, found none and skipped them all ("no-mv2-turn").
  - 26,487 are practice problems (`family`, `prompt`, `expected`, `check`, `seed`, `system`), which v0.1.1 did not know.
  - 685 more records hold context only.
- **Fixes in v0.1.2.**
  - `brain.dialog` reads preference records: the chosen reply becomes his turn, and the rejected one never enters stage 2. It also handles a `chosen` that repeats the whole context.
  - Practice problems are recognised but used only when `--shapes` asks for them, because a bare answer is not how he talks.
  - Repeated conversations are dropped. The validation split now follows each conversation's content hash, so a repeat cannot sit on both sides.
  - `inspect` now also reports value types, short origin labels, duplicate counts and reply-length quantiles, still with no text.
- **`brain.fetch` + runners.**
  - Both runners now pull the dataset from Inspiron themselves while they wait. They start only once Inspiron's `prep.done` says `exit 0`, check every sha256 and move the manifest in last.
  - Under WSL, fetch falls back to Windows' ssh.exe.
  - The data wait is now 36 h.
- **`brain.gguf_export`.**
  - Writes the brain straight to a llama-architecture GGUF plus an Ollama Modelfile with the turn protocol, so the gate path no longer depends on llama.cpp's converter recognising a brand-new tokenizer.
  - A unit test proves the q/k permutation gives identical attention scores under llama.cpp's adjacent-pair rotary layout.
  - `--check` compares tokens and logits against llama-cpp-python. The sealed smoke job v3 runs this end to end.
- **`brain.evalhf`.**
  - Scores any Hugging Face causal LM on the same 72 minimal-pair tasks with the same rule as `brain.evalmp`, so S1's P3 compares against the organisers' GPT-2 baseline scored by us, not only against their published number.
  - A sealed CPU job scores that baseline now.

Next: collect the dataset (Inspiron), B1 and the first S1 milestones (Blade), E1 (Dell), the baseline score and
the smoke v3 GGUF parity check. Then build `mv2-dialog-v1` from his preference records on the Blade.

## 2026-12-05 (afternoon): v0.1.1, the code reaches GitHub; stage-2 data path; detached runners

- **What went wrong in the morning.** v0.1.0's publish ran the tests first, and one failed: the end-to-end
  prep test used a corpus so small (about 30 blocks of 200 lines) that the 0.5% validation split got no
  block at all. Nothing was committed, so the repo held only LICENSE and README. All three machine jobs
  stalled on that: the Dell found no `brain` package to run E1, and the Blade had nothing to measure.
  Inspiron's dataset job is still queued and gates on this code.
- **Fixes.** `brain.prep` takes `--block-lines` and `--val-frac` (defaults unchanged, so the v1 dataset is
  the same) and refuses to write an empty split. The test uses small blocks, and a new test checks the refusal.
- **What the Blade told us** (hands report 2026-12-05 ~16:36Z):
  - RTX 3070 Laptop, 8 GB. MV2's live brain (`mv2-own-20261122`, about 2.7 GB) and the embedder (about 0.5 GB) stay pinned, so about 4.4 GiB is free in the day.
  - own_cycle trained from 03:23 to 06:11 CDT that night, peaking at 7.15 GB.
  - The Windows GPU lease is a file lock (`gpu0.lock`). Inference workers take it per request. own_cycle's training runs as the WSL systemd unit `own-cycle-train`.
- **Changes for the Blade.**
  - `base-100m` now uses micro-batch 2 x 1024 x 32 accumulation (the same 65,536 tokens per step) and a 10-epoch, 1.3B-token budget, the same as the BabyLM Strict baselines. The model is unchanged.
  - New trainer options: `--grad-ckpt 1` (activation checkpointing; a test checks the gradients are identical) and `--yield-free-gb` (give the card back when free VRAM drops).
  - `scripts/blade_chain.sh` waits for verified data, runs B1 once, then trains S1 in 3-hour sessions. It yields whenever `own-cycle-train` is active and mirrors weights to Inspiron.
- **Stage 2 started.**
  - `brain/dialog.py` turns conversation files (OpenAI messages, ShareGPT, prompt/response, Alpaca) into token files plus a per-token train mask, with the `<|memory|>` / `<|lookup|>` / `<|result|>` turn protocol. Only what MV2 produces is trained on.
  - `inspect` reports a private corpus's shape without any text.
  - `brain.train` uses masks when present and can `--init-from` a stage-1 checkpoint.
- **Pre-registered S1** (the first full brain) against the BabyLM organisers' Strict GPT-2 baseline (BLiMP 74.88, supplement 63.32).
- **Dell:** `scripts/dell_e1.ps1` runs E1 detached once the verified data is there. It skips finished arms and waits if an earlier thread already started E1.

Next: collect B1 (tok/s, peak GB), the E1 grade and the first S1 milestones. Run `brain.dialog inspect` on the
Blade's `/root/mv2-own-model/data` (counts only) to plan stage 2.

## 2026-12-05: v0.1, the first code and the first jobs

- Wrote the whole stage-1 pipeline:
  - `brain/prep.py`: CPU dataset builder for BabyLM 2026 Strict (6 files, 543 MB, 100M words)
  - `brain/model.py`: a Llama-compatible brain with optional recurrent depth
  - `brain/train.py`: a resumable trainer that waits for GPU room, stops after a session and yields the card on request
  - `brain/evalmp.py`: 72 BabyLM fast minimal-pair tasks
  - `brain/export_hf.py`: export to LlamaForCausalLM, unrolling loops
  - `brain/sample.py` and `brain/experiment.py`
  - unit tests for all of it
- Pre-registered E1 (looped vs flat depth, Dell GTX 1050) and B1 (Blade throughput) in EXPERIMENTS.md.
- Jobs filed:
  - a sealed CPU smoke job of the whole pipeline on two BabyLM sources
  - Inspiron: build `babylm26-strict-v1` and copy it to the Dell and the Blade
  - Dell: run E1
  - Blade: B1, then the first session of base-100m if the card is free
- Reference point from 2026-12-03: a 10.8M character-level model trained on the Dell's GTX 1050 at about 12k tokens per second (fp32, torch 2.14.1+cu126). This was before this repo existed.

Next: collect the dataset manifest, E1 grades and B1 throughput, then schedule the full base-100m run around the Blade's live brain and the nightly own_cycle.
