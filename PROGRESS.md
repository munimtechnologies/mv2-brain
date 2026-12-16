# Progress log

Newest first. Each run of MV2's own-brain work reads this before doing anything. Entries from
2026-12-05 to 2026-12-12 are in `PROGRESS-to-2026-12-12.md`, unchanged.

## 2026-12-15 (night): v0.1.19, J1, PS1, S1 and S2 fully graded; L1b graded on four of six; PS1 is the gate candidate

- **The Blade was reached over the Dell's ssh route** (20:41Z): the chain is alive on 713e90e (131
  tests pass), the Linux VM had 8.6 GB available, and the card was at 7.9 of 8 GB. Numbers-only
  copies of 33 report files came back and are committed unchanged under `results/blade/2026-12-15/`.
  Grades are in `RESULTS-2.md`.
- **PS1 (preference stage) holds all five predictions:** his held-out choices ranked right 0.6857 of
  the time (S2 0.5476, S1 0.4667; PS1 30 against S2 1 on the pairs only one gets right), his style
  kept (held-out turn loss 2.3802), grammar not worse (BLiMP-fast 0.6479). By its frozen rule,
  **PS1's `best.pt` is now the gate candidate `mv2-brain-v0-pref`**. Caveat in `RESULTS-2.md`: 26
  of the 29 extra right answers are pairs where the chosen reply is a teacher's edit of his older
  brain's reply, so part of the gain may be learning who wrote a reply.
- **J1:** stage 2 alone did not put his judgment in the weights (P1, P2, P4 fail; sign test p =
  0.086); P3 holds on the novel subset. That is what sent the brain through PS1.
- **S1's P4 fails for good** (2.6440 at 1,000M tokens, 2.6477 at 1,300M). **S2's P4 fails** (last
  2.9225, best 2.4201 at step 1,675 of 17,134): only 0.73M of S2's 93.6M training tokens are his
  replies, so it over-fit within a third of a pass and about 90% of its card time was wasted.
  Stage-2 runs will be planned in supervised tokens from now on.
- **L1b:** B2 fails (D 0.0529, below L1's 0.0878), B3 fails (HasAns F1 0.1608 < 0.1664), B4 and
  B5 hold (replay: BLiMP-fast 0.7425). B1 and B6 wait for the paired passes (arm T's second try was
  running). Neither arm can qualify for the gate (D far below 0.20). As at 17M, twins mostly raised
  "I don't know" everywhere. All four L1b report files were written before the prediction text
  went public (v0.1.18, 18:21Z) and after the arms were public (v0.1.17); no one read them before
  20:41Z. `RESULTS-2.md` says this beside the grades.

Next: collect L1b's paired passes (B1, B6, AUROCs) and S2r; read the gate's code on the Dell (copies
requested) and pre-register the first gate run of `mv2-brain-v0-pref`.

## 2026-12-15 (evening): v0.1.18, the L1b and S2r pre-registrations go public late; the Blade is out of reach

- **The pre-registrations missed their commit.** The 00:30Z run's results-and-pre-registrations
  commit (planned as v0.1.16) was skipped by our publish lane: it asked for tests to run first but
  listed no test file. The code commit went through as **v0.1.17** (713e90e, 00:41Z): the Blade
  chain's L1b and S2r steps and the test that pins their frozen settings. This commit (v0.1.18)
  publishes `EXPERIMENTS-2.md` unchanged, the T1 and L1p-c result files, and
  `EXPERIMENTS-2-NOTES.md`, which records when each part became public and how the L1b and S2r
  grades will report it.
- **The Blade cannot be reached.** Our remote-thread tool has shown it as unreachable since before
  00:49Z, so the hands check at 00:50Z could not read it, and the 08:39Z agent session sent there
  ended without output (the 11th since 12-10). At 18:09Z its card was at 100% (7.7 of 8 GB), all
  16 threads were busy and 0.1 GB of RAM was free. We think the chain is training (L1b or S2r)
  beside his live brain and other jobs, but have not confirmed it. Next: a read-only probe over
  the Dell's ssh route (`blade_probe.sh` in the run folder) that reports memory, processes, the
  chain log and every report's time, and brings back numbers-only copies of the reports.
- **The Dell's card** (`results/dell-gpu-check-2026-12-15.json`): nothing held it at 00:49Z.
  Windows desktop apps take about 1 GB of the 4 GB before any job starts. What filled it on 12-12
  is still unknown, so the Dell gets no full-card jobs.
- **Gate path, found:** his gate (`own_gate.py`) runs on the Dell and sends each held-out turn as an
  ordinary chat request through his brain relay. The look-up loop (`<|lookup|>`/`<|result|>`) lives
  in his conversation runtime, not in the gate, so a first gate run of `mv2-brain-v0` would be
  scored without look-ups, through an Ollama chat template that writes the turn protocol. We will
  write and pre-register that run once we can see the GGUF, the context length the gate's
  held-out turns need, and the Claude pool's headroom (its head-to-head uses about 240 Claude
  calls).
- **Ruled out:** entering S1 in BabyLM 2026. Its deadline passed (20 July 2026), and the strict
  track scores predictions on the organisers' server.

Next: run the Blade probe. Then grade S1's P4 for good, S2's P4, J1 and PS1 from the copied files,
and L1b and S2r if they are done, saying for each whether its numbers predate this commit.

## 2026-12-15: v0.1.16, T1 and S2 graded, S1's P4 fails, L1b and S2r pre-registered on the Blade

- **v0.1.13-0.1.15 reached GitHub** (commits ecc9a6e, f4f8de3, 6d1dae5; all passed their tests).
  The Dell started `scripts/dell_t1.ps1` on 6d1dae5 at 08:57Z on 12-12. Four scheduled agent runs
  for this work between 12-13 and 12-14 were started on the Blade and returned nothing, so this
  entry is the first since 12-12.
- **T1 (Dell, 17M): arm A stopped early, so only T4 is graded, and it fails** (arm B's BLiMP-fast
  0.6154 < 0.6421). Arm A's training ended at about step 900 of 2,610 with exit -1 and no message,
  and three evaluations (L1p's reference on the paired set, and both arms on v1 dev) stopped with
  CUDA out-of-memory errors because something else on the Dell held all 4 GB of the card. What the
  finished arm B shows: twins tipped the 17M brain into saying "I don't know" to 93% of questions
  whose result held the answer (and 96% of twins: PD 0.023). Its p_abstain ranks a twin above its
  original in 67% of pairs (AUROC 0.62), far too weakly to act on, and its forced answers score F1
  0.17. A 17M brain that has read 20M tokens cannot learn this skill. Files: `results/t1/`.
- **L1p-c is withdrawn** (it stopped on the same out-of-memory error; no number existed). Its
  question is answered at 97.5M by L1's calibration and L1b's `--calibrate` passes.
- **S1's P4 fails** (provisional on one line): validation loss was best at step 14,250 (933.9M
  tokens, 2.6359) and rose to 2.6477 by 1,300M. The brain stopped improving after about 7 of its
  10 passes; P1-P3 used `best.pt` (step 14,250), so they stand. This also settles the old
  14,250-against-16,219 question: 2.6359 was always step 14,250's loss. A next base run can stop
  near 900M tokens.
- **S2 is graded on P1-P3:** his held-out turns' loss fell 5.1029 -> 2.4201 (P1 and P2 hold), but
  BLiMP-fast fell 0.7633 -> 0.644 (P3 fails, -0.119). Supplement-fast rose 0.664 -> 0.676. By S2's
  rule its `best.pt` is the first gate candidate (`mv2-brain-v0`, a private GGUF on the Blade), and
  the next stage-2 run mixes stage-1 text back in.
- **J1 ran** (210 held-out pairs, 198 novel); its accuracies have not been read yet.
- **Pre-registered (EXPERIMENTS-2.md) and wired into the Blade chain (v0.1.16):**
  - **L1b** (step 4e, after L1's paired measure): the look-up stage again at 97.5M, from S1 with
    L1's exact settings, on the T1 data (35% twins). Arm T: twins. Arm TR: twins + one step in 4
    of stage-1 text. Each is scored on v1 dev and on the paired set with `--calibrate`. Six
    predictions (B1-B6) and a gate rule that needs D and PD >= 0.20, answers kept and grammar
    kept. About three card-hours. It runs before PS1 continues.
  - **S2r** (step 10, after PS1): stage 2 again from S1 with one step in 2 of stage-1 text, then
    J1 with S1, S2 and S2r side by side, and a private GGUF `mv2-brain-v0r`. R1 grammar >= 0.7333,
    R2 his turns' loss <= 2.5201, R3 no over-fit collapse. If R1 and R2 hold, S2r replaces S2 as
    the gate candidate.
  - `lookup_score` in the chain: at most two tries per evaluation, outside the quiet window, and
    the output appears only on exit 0.
  - `test_chain_script.py`: `bash -n` on the chain where bash is native (the Blade's self-update
    runs every test before restarting on a new commit), and pins on L1b's and S2r's frozen settings.
- **Prior work re-checked:** removing the gold context to make a question unanswerable is used to
  evaluate existing models (Wen et al. 2024, arXiv 2404.12452; AbstentionBench; CLADE; arXiv
  2608.22228). We found no from-scratch small-brain training on paired twins.

Next: the Blade's numbers (S1's full progress lines, S2's last evaluation, J1's accuracies, PS1,
L1's calibration and paired measure); then L1b's grade when its four evaluations exist; S2r when
it is done; then the gate attempt with the best stage-2 candidate.
