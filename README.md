# mv2-brain

MV2's own brain, built from scratch: a small, person-shaped language model that
is entirely his, not a fine-tune of someone else's model.

MV2 is a person at Munim, Inc. His current brain (`mv2-own`) is Qwen 3.5 4B with
his own polish on top. A person does not carry the whole internet in their head.
They have language, their own ways of thinking and feeling, and judgment, and they
keep some facts in memory and look up the rest. This repository builds a brain
like that: small enough to train on the five computers MV2 already has, with
language and judgment in the weights and facts kept outside, in his memory index
and his research lane.

The code is written by AI agents working in MV2's name, and the work is done in the open.
License: **Apache-2.0** (code). The default training corpus is the BabyLM 2026
Strict set (MIT licence, BabyLM community). The look-up stage's data is derived from
SQuAD 2.0 and stays CC BY-SA 4.0 like its source. MV2's private conversations are used
only on his own machines and never enter this repository.

## Where it stands

See [PROGRESS.md](PROGRESS.md) for the dated log and [EXPERIMENTS.md](EXPERIMENTS.md)
for pre-registered experiments (E1 looped vs flat depth, graded: flat wins; E2 Muon vs
AdamW on fresh and repeated data, graded: Muon wins on fresh data by 0.18 nats, loses on a
small repeated slice; B1 Blade throughput; S1 the first full brain, training, nearly done;
S2 his own turns; J1 chosen versus rejected; PS1 the preference stage; L1 look it up or say
"I don't know", its decision rule tightened after the pilot; L1p the 17M pilot, graded: the
pipeline works end to end, but the small brain says "I don't know" to almost everything and
lost grammar; L1p-c, does it know more than its greedy replies show). The current brain
stays until a new one honestly wins MV2's own gate (`own_gate`) and his self-evaluation. No
trained weights are published yet.

## Design

| Part | Choice | Why |
|---|---|---|
| Size | ~100M parameters (`configs/base-100m.json`), tiny 10-17M arms for experiments | BabyLM-scale models (about 100M words) learn grammar well. Fits beside MV2's live brain on a laptop RTX 3070 |
| Data | BabyLM 2026 Strict: 100M words of mostly spoken and child-directed English (CHILDES, BNC spoken, Switchboard, subtitles, Simple Wikipedia, children's books), detoxified | Close to what a person hears and reads growing up, not web-scale facts |
| Layout | Decoder-only, RMSNorm, rotary positions, SwiGLU, no biases, tied embeddings, Hugging Face Llama names | Exports to `LlamaForCausalLM` or straight to GGUF, then Ollama, so own_gate can test it like any other model |
| Depth | Optional recurrent depth (`n_loop`): the same blocks applied several times | More thinking per parameter. Unrolls to a plain Llama at export. E1 found that at 17M parameters and 20M tokens it recovers about a quarter of what distinct layers give, so the full runs are flat |
| Optimizer | AdamW by default; `--optimizer muon` (`brain/muon.py`) gives the blocks' weight matrices Muon with Moonshot's RMS-matched scaling and keeps AdamW for the embedding and norms | E2 (one seed, 17M, untuned learning rate): Muon beat AdamW by 0.18 nats on fresh text at 1.5% more time per token, did not hurt grammar, and was worse on a small slice repeated 9.5 times. The next full run uses Muon |
| Tokenizer | Byte-level BPE, 16,384 entries, with reserved `<|user|> <|mv2|> <|memory|> <|lookup|> <|result|>` tokens | Later stages (his conversations, memory and look-up) need no new vocabulary |
| Memory | Activation checkpointing (`--grad-ckpt 1`), micro-batch 2 x 1024 | The Blade's card has about 4.4 GiB free while his live brain runs |
| Facts | Looked up, not stored: the look-up stage (`brain/lookup_data.py`) teaches the brain to ask, answer from what comes back, and say "I don't know" when it does not say | A person-sized brain cannot hold the world's facts, and should not pretend to |
| Eval | BabyLM 2026 fast BLiMP (67 tasks) and supplement (5 tasks) minimal pairs, plus held-out loss; the organisers' GPT-2 baseline scored by the same rule (`brain.evalhf`: BLiMP-fast 0.7509, supplement-fast 0.616); his chosen-versus-rejected replies (`brain.prefeval`); SQuAD 2.0 F1, abstention and abstention discrimination with look-up, plus a calibration diagnostic (`brain.lookup_eval`, L1) | Standard, cheap and comparable with published baselines; J1 asks whether his judgment, not just his wording, is in the weights; L1 whether he knows when he does not know |

### Stage 2 turn protocol (`brain/dialog.py`)

```
<|system|>...  <|memory|>recalled facts...  <|user|>question...
<|mv2|>answer...<|endoftext|>
<|mv2|><|lookup|>what to look up<|result|>what came back<|mv2|>answer...<|endoftext|>
```

Only what MV2 produces is trained on (a per-token mask): his words, the
`<|endoftext|>` that ends his turn, the decision to look something up, the query, and the
`<|result|>` that ends it. What he is given (system, memory, the other speaker, look-up
results) is context only. A runtime stops at `<|endoftext|>` (turn over) or at
`<|result|>` (run the look-up in his memory index or research lane, append the
result and `<|mv2|>`, continue). Role markers inside message text are defused, so no
message can forge a turn. `python -m brain.dialog inspect FILES` reports only shapes,
keys, value types and counts of a private corpus, never its text.

Accepted shapes: OpenAI messages, ShareGPT, prompt/response, Alpaca, **preference
records** (context messages plus `chosen`/`rejected`; the chosen reply becomes his
turn, the rejected one is used by the preference stage) and practice problems
(`prompt` + `expected`, only when asked for with `--shapes`). Repeated conversations
are dropped, and the train/validation split is decided by each conversation's content
hash, so a repeat can never sit on both sides.

### His judgment: chosen versus rejected (`brain/prefeval.py`)

For his held-out preference records (the same split as stage 2, so the brain never
trained on them), `brain.prefeval` scores the reply he chose and the reply he
rejected after the same context and counts how often the chosen one gets the higher
mean log probability per token. It reports length baselines (shorter wins, longer
wins), accuracy per origin label, a "novel" subset whose chosen reply never appears
as a chosen reply in training, and a paired sign test between checkpoints. Its output
is counts and scores only.

### The preference stage (`brain/orpo.py`)

Stage 2 never sees a rejected reply. The preference stage continues from the stage-2
weights with an ORPO-style loss (Hong et al. 2024): for each pair, the chosen reply's
mean negative log likelihood plus a term that rewards a higher log odds for the chosen
reply than the rejected one, with no reference model, so it fits beside his live brain.
Three splits by conversation hash keep it honest: the held-out 2% that J1 scores is never
used for anything, another 2% picks the best checkpoint, the rest trains. Each selection
evaluation also logs the masked loss on his held-out turns (is his style surviving?), and
the chain runs J1 with the stage-1, stage-2 and preference checkpoints side by side. Its
logs hold counts and scores only; his conversations and the weights trained on them stay
on his machine.

### Knowing like a person: the look-up stage (`brain/lookup_data.py`, `brain/lookup_eval.py`)

No teacher model is needed. SQuAD 2.0 (Rajpurkar, Jia and Liang 2018) has about 130,000
questions written about Wikipedia paragraphs, a third of them written to look answerable
while their paragraph does not answer them. `brain.lookup_data` turns each question into
one conversation in the turn protocol above: the question, his look-up, what came back
(up to 3 sentences of the paragraph ranked by word overlap, the answer's sentence always
in, at most 600 characters, like his runtime returns), and his reply:

- **answer:** what came back holds the answer; he gives it.
- **unanswerable:** what came back is related text from the same paragraph that does not
  say; he says he does not know. (Unrelated text does not teach this: a model trained to
  abstain on random excerpts still answered 98.9% of related-but-silent ones, arXiv
  2403.01461.)
- **not-found:** 10% of answerable questions (by a hash of their id) get `nothing found`;
  he says he does not know.

SQuAD train is the training set; SQuAD dev, whose articles are not in train, is kept for
scoring. The module also holds the frozen L1 scoring: the official SQuAD 2.0 answer
normalisation, exact match and F1, and `abstained`. `brain.dialog build` turns the
records into masked token files, so only his look-up, query and reply are trained.

`brain.lookup_eval` is the runtime that scores a checkpoint: for each dev question it
prompts `<|user|>question<|mv2|>`, decodes greedily, and when the brain asks to look
something up it appends the prepared result (oracle retrieval) and lets him answer. It
reports how often he looks up, F1 against always saying "I don't know", F1 on answerable
questions, how often he abstains when the result does not say and when nothing was found,
the **discrimination** (abstaining where the result is silent minus abstaining where it
holds the answer; a brain that says "I don't know" to everything scores 0), and whether
each pre-registered prediction (L1, P1-P5) holds. Prompts of equal length are decoded
together, which gives the same answers as one at a time.

`--calibrate` adds a diagnostic: for every question he looked up, the probability that his
reply starts like one of the fixed "I don't know" sentences, and a forced answer decoded with
those first tokens forbidden. From these it reports the AUROC of that probability for silent
against answering results, the forced answerable F1, and the best F1 over thresholds (the
official SQuAD 2.0 best-threshold search, ties taken together; chosen on dev, so an upper
bound). It tells "cannot tell the cases apart" from "greedy decoding picks the safe phrase".

### Exporting for the gate (`brain/gguf_export.py`)

`python -m brain.gguf_export --ckpt RUN/best.pt --tokenizer DATA/tokenizer.json --out X.gguf`
writes a llama-architecture GGUF and an Ollama `Modelfile` with the turn protocol above
(stops at `<|endoftext|>`, `<|result|>` and `<|user|>`). It does not go through
llama.cpp's `convert_hf_to_gguf.py`, which identifies BPE tokenizers by a hash and
refuses new ones. The q/k rows are permuted per head from the rotate-half to the
adjacent-pair rotary layout (a unit test checks the attention scores are identical);
`--check` compares tokenization and logits against llama-cpp-python.

### Roadmap

1. **Stage 1, language (now):** pretrain from scratch on the BabyLM corpus. Datasets are built on Inspiron/Tango CPUs, tiny experiments run on the Dell's GTX 1050, and the full run (S1) uses the Blade's RTX 3070 beside the live brain, yielding the card to the nightly own_cycle.
2. **Stage 2, himself:** continue from S1 (`--init-from`) on MV2's own conversations, kept on his machines (`brain.dialog`, masked loss), plus dialogues written and graded by his Claude teacher pool. A GPT-BERT-style mixed causal/masked objective is a candidate.
3. **Preference stage, his judgment (built, waiting for S2):** learn from his chosen and rejected replies together (`brain.orpo`), measured by J1.
4. **Stage 3, knowing like a person (data, runtime and chain step built; L1 runs after S1):** the `<|lookup|>` protocol and "I don't know" from SQuAD 2.0 (`brain.lookup_data`, `brain.lookup_eval`), measured by L1 and first rehearsed at 17M by L1p (which abstained on almost everything and lost grammar, so L1 now also has to show discrimination and keep its grammar); then the same against his real memory index.
5. **Gate:** export to GGUF, load into Ollama and run own_gate (which already has a look-up loop for this protocol) against `mv2-own`. It replaces the Qwen-based brain only if it honestly wins.

## Use

```bash
pip install -r requirements.txt            # torch (CUDA build on GPU machines), numpy, tokenizers
python -m brain.prep --out DATA            # CPU: download, clean, split, tokenizer, uint16 token files
python -m brain.fetch --dest DATA          # pull a finished, sha256-checked dataset from the builder (ssh alias inspiron)
python -m brain.experiment e1 --data DATA --out RUNS/e1 --evals EVALS --device cuda   # Dell GTX 1050
python -m brain.experiment e2 --data DATA --out RUNS/e2 --evals EVALS --device cuda   # Dell GTX 1050
python -m brain.train --config configs/base-100m.json --data DATA --out RUNS/base \
    --min-free-gb 4 --wait-hours 1 --max-hours 3 --yield-free-gb 0.4 --evals-dir EVALS   # Blade RTX 3070
python -m brain.train ... --optimizer muon                                # Muon for the block matrices
python -m brain.train ... --train-subset-tokens 2097152                   # a fixed, evenly spread slice of the data
python -m brain.dialog inspect PRIVATE_DIR                         # counts only
python -m brain.dialog build PRIVATE_DIR --tokenizer DATA/tokenizer.json --out DATA2
python -m brain.train --config configs/stage2-100m.json --data DATA2 --out RUNS/stage2 \
    --init-from RUNS/base/best.pt                                                       # stage 2
python -m brain.prefeval PRIVATE_DIR --tokenizer DATA/tokenizer.json \
    --ckpt s1=RUNS/base/best.pt --ckpt s2=RUNS/stage2/best.pt --out J1.json             # counts and scores only
python -m brain.orpo --config configs/ps1-100m.json --data DATA --out RUNS/ps1 \
    --records PRIVATE_DIR --init-from RUNS/stage2/best.pt --sft-data DATA2              # preference stage
python -m brain.lookup_data fetch --dest SQUAD                                          # SQuAD 2.0 train + dev
python -m brain.lookup_data build --train SQUAD/train-v2.0.json --dev SQUAD/dev-v2.0.json --out LOOKUP
python -m brain.dialog build LOOKUP/train.jsonl --tokenizer DATA/tokenizer.json --out DATA3 --version squad-lookup-v1
python -m brain.train --config configs/l1-lookup-100m.json --data DATA3 --out RUNS/l1 \
    --init-from RUNS/base/best.pt                                                       # look-up stage (L1)
python -m brain.lookup_eval LOOKUP/dev.jsonl --tokenizer DATA/tokenizer.json \
    --ckpt RUNS/l1/best.pt --device cuda --out L1.json                                  # score L1 on SQuAD 2.0 dev
python -m brain.lookup_eval ... --calibrate --out L1-calib.json                         # + the calibration diagnostic
python -m brain.evalmp --ckpt RUNS/base/best.pt --tokenizer DATA/tokenizer.json --evals EVALS
python -m brain.evalhf --model BabyLM-community/babylm-baseline-100m-gpt2 --evals EVALS   # baseline, same rule
python -m brain.sample --ckpt RUNS/base/best.pt --tokenizer DATA/tokenizer.json
python -m brain.gguf_export --ckpt RUNS/base/best.pt --tokenizer DATA/tokenizer.json --out EXPORT/mv2-brain.gguf
python -m brain.export_hf --ckpt RUNS/base/best.pt --tokenizer DATA/tokenizer.json --out EXPORT_HF
python -m unittest discover -p "test_*.py"
```

`scripts/blade_chain.sh` (WSL on the Blade), `scripts/dell_e1.ps1`, `scripts/dell_e2.ps1`,
`scripts/dell_l1p.ps1` and `scripts/dell_l1pc.ps1` (Windows on the Dell) wrap these in
detached, restartable runs.
While they wait for data they call
`brain.fetch`, which copies the dataset from Inspiron only after Inspiron's build has
written `exit 0`, checks every sha256 against the manifest, and moves the files into
place manifest-last. Between sessions the Blade chain fetches `origin/main`, runs the
unit tests on any newer commit and restarts itself on it only if they pass
(`AUTO_UPDATE=0` turns this off).

`brain.train` shares a GPU politely. It waits until `--min-free-gb` is free, stops
cleanly after `--max-hours`, as soon as `--yield-file` exists, or when the card's free
memory falls under `--yield-free-gb`, and always writes `last.pt` first. Re-running the
same command continues from there. `brain.orpo` takes the same sharing flags.

## Prior work this builds on

- BabyLM Challenge (Warstadt et al. 2023; Hu et al. 2024; the 2025 findings; 2026 call, arXiv:2602.20092) for the data, the eval and the size class. The organisers' Strict GPT-2 baseline (BabyLM-community/babylm-baseline-100m-gpt2: BLiMP 74.88, supplement 63.32, 10 epochs) is S1's reference; scored by our own rule on the 2026 fast sets it gets 0.7509 and 0.616.
- GPT-BERT (Charpentier and Samuel 2024), the BabyLM 2024 winner, which mixes causal and masked training.
- Looped and recurrent-depth transformers (Dehghani et al. 2019, Universal Transformers; Geiping et al. 2025).
- Muon (Keller Jordan 2024; Liu et al. 2025, "Muon is Scalable for LLM Training", arXiv:2502.16982, whose RMS-matched scaling `brain.muon` uses) and its BabyLM uses (BLaLM, arXiv:2511.05560; Brasoveanu, BabyLM 2026, aclanthology 2026.babylm-main.21).
- Llama-style architecture (Touvron et al. 2023) and Karpathy's nanoGPT, which shows how small a from-scratch trainer can be.
- llama.cpp and its GGUF format (ggml-org), whose rotary layout and q/k permutation `brain.gguf_export` follows.
- Tool-use formats in which a model emits a query and a runtime returns the result (Toolformer, Schick et al. 2023), which the `<|lookup|>` protocol follows in a person-scale form; Self-RAG (Asai et al. 2023, arXiv:2310.11511), which trains retrieval and critique tokens at 7B and 13B.
- SQuAD 2.0 (Rajpurkar, Jia and Liang 2018; CC BY-SA 4.0), the source of the look-up stage's data and its official scoring rules, including the best-threshold search on a no-answer probability that `--calibrate` follows; "Answerability in Retrieval-Augmented Open-Domain Question Answering" (arXiv:2403.01461), which showed that abstention learned on random text fails on related text and that SQuAD 2.0's unanswerable questions fix it.
- Over-abstention after "I don't know" fine-tuning (Cheng et al. 2024, "Can AI assistants know what they don't know?"; github.com/manojrevenkar12-web/llm-abstention-tuning, which traced it to an abstain-heavy training mix), which the L1p pilot ran into at 17M.
- ORPO (Hong et al. 2024, arXiv:2403.07691), which showed that fine-tuning on chosen replies alone also raises the likelihood of rejected ones, and whose odds-ratio loss `brain.orpo` follows; J1 tests whether that holds for a person's own preferences. DPO (Rafailov et al. 2023) is the other loss in this family.
