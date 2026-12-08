# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Run a pre-registered experiment (see EXPERIMENTS.md): every arm, then the grade.

  python -m brain.experiment e1 --data DATA --out RUNS/e1 --evals EVALS [--device cuda]
  python -m brain.experiment e2 --data DATA --out RUNS/e2 --evals EVALS [--device cuda]

Arms that already finished (summary.json status "done") are skipped, so the same
command resumes after an interruption. Writes <out>/<name>_results.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = {
    "e1": {
        "title": "Looped vs flat depth at BabyLM scale on a 4 GB Pascal card",
        "arms": {"A_flat6": "configs/e1-flat6.json",
                 "B_loop2x3": "configs/e1-loop2x3.json",
                 "C_flat2": "configs/e1-flat2.json"},
    },
    "e2": {
        "title": "Muon vs AdamW on fresh and on repeated data at BabyLM scale",
        "arms": {"A_adamw_fresh": "configs/e2-adamw-fresh.json",
                 "B_muon_fresh": "configs/e2-muon-fresh.json",
                 "C_adamw_rep": "configs/e2-adamw-rep.json",
                 "D_muon_rep": "configs/e2-muon-rep.json"},
    },
}


def grade_e1(arms: dict) -> dict:
    """Pre-registered predictions for E1 (frozen 2026-12-05, EXPERIMENTS.md)."""
    try:
        a, b, c = (arms[k]["best_val_loss"] for k in ("A_flat6", "B_loop2x3", "C_flat2"))
    except (KeyError, TypeError):
        return {"graded": False, "reason": "an arm is missing or unfinished"}
    if None in (a, b, c):
        return {"graded": False, "reason": "an arm has no validation loss"}
    p1 = a < b < c
    gap = c - a
    recovered = (c - b) / gap if gap > 0 else None
    p2 = recovered is not None and recovered >= 1 / 3
    loop_choice = "loop" if (b - a) <= 0.02 else "flat"
    return {"graded": True, "val_loss": {"A": a, "B": b, "C": c},
            "P1_order_A_lt_B_lt_C": p1,
            "P2_loop_recovers_at_least_a_third_of_depth_gain": p2,
            "fraction_of_depth_gain_recovered_by_looping": None if recovered is None else round(recovered, 4),
            "decision_for_blade_second_arm": loop_choice}


E2_ARMS = ("A_adamw_fresh", "B_muon_fresh", "C_adamw_rep", "D_muon_rep")


def grade_e2(arms: dict) -> dict:
    """Pre-registered predictions for E2 (frozen 2026-12-08, EXPERIMENTS.md)."""
    try:
        runs = [arms[k] for k in E2_ARMS]
    except KeyError:
        return {"graded": False, "reason": "an arm is missing"}
    if any(r.get("status") != "done" for r in runs):
        return {"graded": False, "reason": "an arm is unfinished"}
    a, b, c, d = (r.get("best_val_loss") for r in runs)
    if None in (a, b, c, d):
        return {"graded": False, "reason": "an arm has no validation loss"}
    gain_fresh = a - b
    gain_rep = c - d
    out = {"graded": True, "val_loss": {"A": a, "B": b, "C": c, "D": d},
           "muon_gain_fresh": round(gain_fresh, 4), "muon_gain_repeated": round(gain_rep, 4),
           "repetition_cost_adamw": round(c - a, 4), "repetition_cost_muon": round(d - b, 4),
           "P1_muon_beats_adamw_fresh_by_0.03": gain_fresh >= 0.03,
           "P2_muon_gain_larger_on_repeated_data": gain_rep > gain_fresh,
           "P4_repetition_costs_adamw_at_least_0.05": (c - a) >= 0.05}
    ba, bb = runs[0].get("blimp_fast"), runs[1].get("blimp_fast")
    out["P3_muon_blimp_not_below_adamw_by_more_than_0.01"] = (
        None if ba is None or bb is None else bb >= ba - 0.01)
    ta, tb = runs[0].get("median_tok_per_s"), runs[1].get("median_tok_per_s")
    ratio = (ta / tb) if ta and tb else None  # time per token, Muon over AdamW
    out["muon_time_per_token_ratio"] = None if ratio is None else round(ratio, 3)
    use = bool(out["P1_muon_beats_adamw_fresh_by_0.03"] and out["P3_muon_blimp_not_below_adamw_by_more_than_0.01"]
               and ratio is not None and ratio <= 1.25)
    out["decision_optimizer_for_next_full_run"] = "muon" if use else "adamw"
    return out


GRADERS = {"e1": grade_e1, "e2": grade_e2}


def median_tok_per_s(run: Path):
    """Median of the logged training speeds (robust to a burst of other work on the machine)."""
    p = Path(run) / "log.jsonl"
    if not p.exists():
        return None
    vals = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("tok_per_s") and rec.get("step", 0) > 1:
            vals.append(float(rec["tok_per_s"]))
    return round(statistics.median(vals)) if vals else None


def release_gpu() -> None:
    """Give the finished arm's GPU memory back before the next arm asks for room.

    The arms run in one process, and torch keeps a finished arm's memory in its cache;
    on 2026-12-06 arm B waited hours for room that arm A's cache was holding.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - never let cleanup stop the experiment
        pass


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=sorted(EXPERIMENTS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--evals", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument("--wait-hours", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=0, help="override the arms' budget (smoke tests only)")
    a = ap.parse_args(argv)
    from . import train
    exp = EXPERIMENTS[a.name]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm, cfg in exp["arms"].items():
        run = out / arm
        summ_path = run / "summary.json"
        if summ_path.exists() and json.loads(summ_path.read_text(encoding="utf-8")).get("status") == "done":
            results[arm] = json.loads(summ_path.read_text(encoding="utf-8"))
            results[arm]["median_tok_per_s"] = median_tok_per_s(run)
            continue
        args = ["--config", str(ROOT / cfg), "--data", a.data, "--out", str(run), "--device", a.device]
        if a.evals:
            args += ["--evals-dir", a.evals]
        if a.min_free_gb:
            args += ["--min-free-gb", str(a.min_free_gb), "--wait-hours", str(a.wait_hours)]
        if a.max_tokens:
            args += ["--max-tokens", str(a.max_tokens)]
        t0 = time.time()
        results[arm] = train.main(args)
        results[arm]["wall_hours"] = round((time.time() - t0) / 3600, 3)
        results[arm]["median_tok_per_s"] = median_tok_per_s(run)
        release_gpu()
        if results[arm].get("status") != "done":
            break
    grader = GRADERS.get(a.name)
    grade = grader(results) if grader else {}
    if a.max_tokens:
        grade = {"graded": False, "reason": "smoke run with --max-tokens", "would_be": grade}
    report = {"experiment": a.name, "title": exp["title"], "arms": results, "grade": grade,
              "smoke_override_max_tokens": a.max_tokens or None,
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / f"{a.name}_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"experiment": a.name, "grade": grade}), flush=True)
    return report


if __name__ == "__main__":
    main()
