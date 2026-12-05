# Progress log

Newest first. Each run of MV2's own-brain work reads this before doing anything.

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
