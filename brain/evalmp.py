# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Minimal-pair grammar eval (BabyLM 2026 fast BLiMP + supplement sets).

A pair is right when the brain gives the grammatical sentence a higher total log
probability than the ungrammatical one (each scored after a leading <|endoftext|>).
Chance is 50%. These are the official BabyLM 2026 "fast" eval files, fetched from
huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals.

  python -m brain.evalmp --ckpt RUN/best.pt --tokenizer DATA/tokenizer.json --evals EVALS --out RUN/mp.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

EVAL_BASE = ("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals/"
             "resolve/main/evaluation_data/fast_eval/")
BLIMP = """adjunct_island anaphor_gender_agreement anaphor_number_agreement animate_subject_passive
animate_subject_trans causative complex_NP_island coordinate_structure_constraint_complex_left_branch
coordinate_structure_constraint_object_extraction determiner_noun_agreement_1 determiner_noun_agreement_2
determiner_noun_agreement_irregular_1 determiner_noun_agreement_irregular_2 determiner_noun_agreement_with_adj_2
determiner_noun_agreement_with_adj_irregular_1 determiner_noun_agreement_with_adj_irregular_2
determiner_noun_agreement_with_adjective_1 distractor_agreement_relational_noun
distractor_agreement_relative_clause drop_argument ellipsis_n_bar_1 ellipsis_n_bar_2
existential_there_object_raising existential_there_quantifiers_1 existential_there_quantifiers_2
existential_there_subject_raising expletive_it_object_raising inchoative intransitive
irregular_past_participle_adjectives irregular_past_participle_verbs irregular_plural_subject_verb_agreement_1
irregular_plural_subject_verb_agreement_2 left_branch_island_echo_question left_branch_island_simple_question
matrix_question_npi_licensor_present npi_present_1 npi_present_2 only_npi_licensor_present only_npi_scope
passive_1 passive_2 principle_A_c_command principle_A_case_1 principle_A_case_2 principle_A_domain_1
principle_A_domain_2 principle_A_domain_3 principle_A_reconstruction regular_plural_subject_verb_agreement_1
regular_plural_subject_verb_agreement_2 sentential_negation_npi_licensor_present sentential_negation_npi_scope
sentential_subject_island superlative_quantifiers_1 superlative_quantifiers_2 tough_vs_raising_1
tough_vs_raising_2 transitive wh_island wh_questions_object_gap wh_questions_subject_gap
wh_questions_subject_gap_long_distance wh_vs_that_no_gap wh_vs_that_no_gap_long_distance wh_vs_that_with_gap
wh_vs_that_with_gap_long_distance""".split()
SUPPLEMENT = "hypernym qa_congruence_easy qa_congruence_tricky subject_aux_inversion turn_taking".split()


def fetch_evals(dest: Path, tries: int = 4) -> list[Path]:
    """Download the fast BLiMP + supplement files once (about 5 MB); returns their paths."""
    paths = []
    for group, names in (("blimp_fast", BLIMP), ("supplement_fast", SUPPLEMENT)):
        for n in names:
            p = dest / group / f"{n}.jsonl"
            paths.append(p)
            if p.exists() and p.stat().st_size > 0:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"{EVAL_BASE}{group}/{n}.jsonl"
            for attempt in range(1, tries + 1):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "mv2-brain/0.1"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        body = r.read()
                    p.with_suffix(".part").write_bytes(body)
                    p.with_suffix(".part").replace(p)
                    break
                except Exception:
                    if attempt == tries:
                        raise
                    time.sleep(5 * attempt)
    return paths


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            good, bad = rec.get("sentence_good"), rec.get("sentence_bad")
            if isinstance(good, str) and isinstance(bad, str):
                pairs.append((good, bad))
    return pairs


def sequence_logprobs(model, seqs: list[list[int]], device: str = "cpu", batch_size: int = 64) -> list[float]:
    """Sum of log p(token_t | tokens_<t) for t >= 1 of each sequence (the first id is the context)."""
    import torch
    import torch.nn.functional as F
    ctx = model.config.ctx
    out: list[float] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = [s[: ctx + 1] for s in seqs[i:i + batch_size]]
            width = max(len(s) for s in chunk)
            if width < 2:
                out.extend(0.0 for _ in chunk)
                continue
            x = torch.zeros(len(chunk), width, dtype=torch.long)
            mask = torch.zeros(len(chunk), width - 1)
            for j, s in enumerate(chunk):
                x[j, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[j, :len(s) - 1] = 1.0
            x = x.to(device)
            logits, _ = model(x[:, :-1])
            lp = F.log_softmax(logits.float(), dim=-1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
            out.extend((lp.cpu() * mask).sum(dim=1).tolist())
    return out


def score_pairs(model, encode, pairs, bos_id: int, device: str = "cpu") -> float:
    seqs = []
    for good, bad in pairs:
        seqs.append([bos_id] + list(encode(good)))
        seqs.append([bos_id] + list(encode(bad)))
    lps = sequence_logprobs(model, seqs, device=device)
    right = sum(1 for k in range(0, len(lps), 2) if lps[k] > lps[k + 1])
    return right / max(1, len(pairs))


def run_minimal_pairs(ckpt: Path, tokenizer: Path, evals_dir: Path, device: str = "cpu",
                      limit: int = 0) -> dict:
    from tokenizers import Tokenizer
    from .model import load_brain
    model, _cfg, blob = load_brain(str(ckpt), device=device)
    tok = Tokenizer.from_file(str(tokenizer))
    bos = tok.token_to_id("<|endoftext|>")

    def encode(text):
        return tok.encode(text).ids

    paths = fetch_evals(Path(evals_dir))
    per_task = {}
    for p in paths:
        pairs = load_pairs(p)
        if limit:
            pairs = pairs[:limit]
        if pairs:
            per_task[f"{p.parent.name}/{p.stem}"] = round(score_pairs(model, encode, pairs, bos, device), 4)
    blimp = [v for k, v in per_task.items() if k.startswith("blimp_fast/")]
    supp = [v for k, v in per_task.items() if k.startswith("supplement_fast/")]
    return {"ckpt": str(ckpt), "step": blob.get("step"), "tokens": blob.get("tokens"),
            "blimp_macro": round(sum(blimp) / len(blimp), 4) if blimp else None,
            "supplement_macro": round(sum(supp) / len(supp), 4) if supp else None,
            "n_tasks": len(per_task), "limit_per_task": limit, "per_task": per_task}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--evals", required=True, help="folder to cache the eval files in")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="pairs per task; 0 = all (200 each)")
    a = ap.parse_args(argv)
    res = run_minimal_pairs(Path(a.ckpt), Path(a.tokenizer), Path(a.evals), a.device, a.limit)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("blimp_macro", "supplement_macro", "n_tasks", "step")}), flush=True)
    return res


if __name__ == "__main__":
    main()
