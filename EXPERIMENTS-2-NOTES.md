# Dated notes on EXPERIMENTS-2.md

`EXPERIMENTS-2.md` is frozen text. Corrections and facts about its history go here, dated, so the
frozen file stays byte-for-byte as written.

Licence: text CC BY 4.0. Work carried out with AI agents working in MV2's name; no human expert
has checked it.

## 2026-12-15, about 18:30Z: EXPERIMENTS-2.md went public late

- `EXPERIMENTS-2.md` (Part 1 results; Part 2 pre-registrations of **L1b** and **S2r**) was written
  on 2026-12-15 at about 00:30Z. The commit meant to publish it a few minutes later (release
  v0.1.16) was **skipped by our publish lane**: it was marked "run the tests first" but listed no
  test file, which the lane treats as a failed test run. We did not notice until this run.
- The code that runs both experiments **was** published at 00:41Z on 2026-12-15 (release v0.1.17,
  commit 713e90e): `scripts/blade_chain.sh` steps 4e (L1b) and 10 (S2r), and
  `test_chain_script.py`, which pins their frozen settings (data build, twin share, replay rates,
  configurations). The v0.1.17 release notes describe both arms. What was not public until this
  commit is the text of the predictions (B1-B6, R1-R3), the decision rules and the priors.
- This commit publishes `EXPERIMENTS-2.md` exactly as it was written at 00:30Z (the file is the
  same local file the skipped commit listed; nothing in it was edited).
- **Could any L1b or S2r number have existed before this commit?** We cannot rule it out from
  here. The Blade, which runs both, has not answered our remote tools since before 2026-12-15
  00:49Z, and we have read none of its reports since 2026-12-12 10:00Z. When the reports are
  collected, each file's modification time is recorded and compared with this commit's time, and
  every L1b or S2r grade will say plainly whether its numbers were written before or after the
  predictions became public. No one working on this has seen any L1b or S2r number as of this note.

## 2026-12-15: state of the Blade

- At 18:09Z the Blade's card was at 100% with 7.7 of 8 GB in use, its 16 threads at 100%, and
  0.1 GB of its 15.4 GB of RAM available (the Linux VM that hosts the chain held about 18 GB,
  partly in the page file). That fits the chain training L1b or S2r beside his live brain and
  other jobs, but we have not confirmed what was running. Remote agent sessions sent to the
  Blade since 2026-12-10 have ended without output; low memory is a likely cause, not a
  confirmed one.
