"""
mathverify_rankings.py: Compare MATH grading with math_equal vs Math-Verify, and the resulting teacher rankings.
Stages (--stages): agreement (per-teacher confusion and flip rates), flips (random flipped examples), rankings (FOTU /
SOTU / regression rate per teacher under each grader, with Spearman / Kendall agreement).
Inputs: the Math-Verify score DB (MV_SIDE_DB) and the main trace DB (read-only). Other scripts import its SOTU helpers.
"""
import argparse
import getpass
import json
import logging
import math
import os
import random
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.tu_unification import (PURow, RIGHT_EDGE_GRID, aggregate_teacher_curve,  # noqa: E402
                                      compute_teacher_scalars, compute_trace_curve)

logger = logging.getLogger(__name__)

from analysis import paths as _P  # noqa: E402
MAIN_DB = Path(_P.DB_PATH)
SIDE_DB = Path(os.environ.get("MV_SIDE_DB", _P.data("db", "mathverify_scores.db")))
OUT_JSON = Path(os.environ.get("MV_OUT_JSON", os.path.join(_P.RESULTS, "mathverify_rankings.json")))
STUDENTS = {
    "microsoft_phi_3_mini_128k": "pu_math_microsoft_phi_3_mini_128k",
    "meta_llama_llama_3_2_1b": "pu_math_meta_llama_llama_3_2_1b",
    "microsoft_phi_3_5_mini": "pu_math_microsoft_phi_3_5_mini",
}
PHI_MISMATCHED = {"Qwen_Qwen3-4B", "Qwen_Qwen3-8B", "openai_gpt-oss-20b", "openai_gpt-oss-120b"}
OK = ("ok", "unparseable")
SEED = 20261015


def setup_logging() -> Path:
    """Log to $LEGIVAL_OUT_ROOT/logs/ and stderr; returns the log path."""
    path = Path(_P.LOG_DIR) / f"mathverify_rankings_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stderr)])
    return path


def status_class(s: str) -> str:
    """Collapse raw grader status into ok / timeout / error."""
    if s in OK:
        return "ok"
    if s in ("timeout", "queue_timeout"):
        return "timeout"
    return "error"


def pct_to_right_edge_bin(p: float) -> int:
    """Right-edge hazard bin (2..100) of a percentage_complete, as in the database cache; 0 maps to bin 2."""
    p = float(p or 0.0)
    if p <= 1.0001:
        p *= 100.0
    p = max(0.0, min(100.0, p))
    return min(100, max(2, int(math.ceil(p / 2.0) * 2)))


def hazard_entropy(hp: list) -> float:
    """SOTU: normalized entropy of the hazard mass on the 50-bin grid (0 if there is no mass)."""
    m = np.array(hp, dtype=float)
    if m.sum() <= 0:
        return 0.0
    q = m / m.sum()
    return float(-np.sum(q * np.log(q + 1e-12)) / math.log(len(q)))


def agreement(side: sqlite3.Connection) -> dict:
    """Confusion of math_equal vs Math-Verify scores per (table, teacher)."""
    out = defaultdict(dict)
    q_tr = ("SELECT model, old_score>0.5, mv_score, mv_status, 0, COUNT(*) FROM mv_traces GROUP BY 1,2,3,4")
    q_pu = ("SELECT table_name||'|'||teacher_model, old_score>0.5, mv_score, mv_status, "
            "old_grading_error IS NOT NULL AND old_grading_error!='', COUNT(*) FROM mv_pu GROUP BY 1,2,3,4,5")
    for q, is_tr in ((q_tr, True), (q_pu, False)):
        acc = defaultdict(lambda: defaultdict(int))
        for key, old, mv, st, gerr, n in side.execute(q):
            a = acc[key]
            a["n"] += n
            c = status_class(st)
            a[f"mv_{c}"] += n
            if st == "unparseable":
                a["mv_unparseable"] += n
            if gerr:
                a["old_grading_error"] += n
                if mv is not None and mv > 0.5:
                    a["old_grading_error_and_mv_correct"] += n
            o = int(old or 0)
            if mv is None:
                a[f"old{o}_mvfail"] += n
            else:
                a[f"old{o}_mv{int(mv > 0.5)}"] += n
        for key, a in acc.items():
            table, teacher = ("traces", key) if is_tr else key.split("|", 1)
            a = dict(a)
            n = a["n"]
            a["flip_0to1"] = a.get("old0_mv1", 0) / n
            a["flip_1to0"] = a.get("old1_mv0", 0) / n
            a["flip_rate"] = (a.get("old0_mv1", 0) + a.get("old1_mv0", 0)) / n
            a["mv_fail_rate"] = (a.get("mv_timeout", 0) + a.get("mv_error", 0)) / n
            a["old_acc"] = (a.get("old1_mv1", 0) + a.get("old1_mv0", 0) + a.get("old1_mvfail", 0)) / n
            a["mv_acc"] = (a.get("old1_mv1", 0) + a.get("old0_mv1", 0)) / n
            out[table][teacher] = a
    return dict(out)


def flip_samples(side: sqlite3.Connection, k: int = 20) -> dict:
    """Up to k random examples per flip direction, for traces and for the pooled student tables."""
    rng = random.Random(SEED)
    out = {}
    tr = side.execute("SELECT model, trace_index, extracted_answer, ground_truth, old_score, mv_score, mv_canonical "
                      "FROM mv_traces WHERE mv_score IS NOT NULL AND (old_score>0.5) != (mv_score>0.5)").fetchall()
    pu = side.execute("SELECT p.table_name, p.teacher_model, p.trace_index, p.num_steps, p.extracted_answer, "
                      "t.ground_truth, p.old_score, p.mv_score, p.mv_canonical, p.old_grading_error, p.ran_second_pass "
                      "FROM mv_pu p JOIN mv_traces t ON t.model=p.teacher_model AND t.trace_index=p.trace_index "
                      "WHERE p.mv_score IS NOT NULL AND (p.old_score>0.5) != (p.mv_score>0.5)").fetchall()
    for name, rows, cols in (
            ("traces", tr, ["model", "trace_index", "pred", "gold", "old", "mv", "mv_canonical"]),
            ("pu", pu, ["table", "teacher", "trace_index", "num_steps", "pred", "gold", "old", "mv", "mv_canonical",
                        "old_grading_error", "ran_second_pass"])):
        oi, mi = cols.index("old"), cols.index("mv")
        d01 = [r for r in rows if not (r[oi] or 0) > 0.5 and r[mi] > 0.5]
        d10 = [r for r in rows if (r[oi] or 0) > 0.5 and not r[mi] > 0.5]
        out[name] = {"0to1_total": len(d01), "1to0_total": len(d10),
                     "0to1": [dict(zip(cols, r)) for r in rng.sample(d01, min(k, len(d01)))],
                     "1to0": [dict(zip(cols, r)) for r in rng.sample(d10, min(k, len(d10)))]}
        # distinct-pair view: how concentrated are flips
        pi, gi = cols.index("pred"), cols.index("gold")
        for dname, dl in (("0to1", d01), ("1to0", d10)):
            cnt = defaultdict(int)
            for r in dl:
                cnt[(r[pi], r[gi])] += 1
            out[name][f"{dname}_distinct_pairs"] = len(cnt)
            out[name][f"{dname}_top_pairs"] = [[p, g, c] for (p, g), c in
                                                sorted(cnt.items(), key=lambda x: -x[1])[:15]]
    return out


def teacher_metrics(rows: list, teacher_ok: set) -> dict:
    """FOTU, SOTU and regression rate (percent) for one teacher x student.

    rows: (trace_index, percentage_complete, num_steps, score) tuples; teacher_ok: teacher-correct trace indices.
    """
    per = defaultdict(list)
    for ti, pc, ns, sc in rows:
        if ti in teacher_ok:
            per[ti].append(PURow(percentage_complete=float(pc or 0.0), score=float(sc or 0.0), num_steps=int(ns or 0)))
    if not per:
        return {"fotu": None, "sotu": None, "sotu_full": None, "rr": None, "n_traces": 0}
    hazard = {x: 0 for x in RIGHT_EDGE_GRID}
    curves, rates = [], []
    for ti, pl in per.items():
        fc = [p.percentage_complete for p in pl if p.score > 0.5]
        if fc:
            hazard[pct_to_right_edge_bin(min(fc))] += 1
        tc = compute_trace_curve(pl, dataset="math", grid=RIGHT_EDGE_GRID)
        curves.append(tc)
        if tc["trace_regression_rate"] is not None and tc["n_samples"] >= 2:
            rates.append(tc["trace_regression_rate"])
    agg = aggregate_teacher_curve(curves, grid=RIGHT_EDGE_GRID)
    sc = compute_teacher_scalars(agg["bins"])
    # As in the database cache, hazard mass is kept only for bins with a defined curve value. Bin 2 usually has none
    # (0% rows are not part of the curves), so 'sotu' omits traces first solved at 0%; 'sotu_full' keeps them.
    defined = {b["bin_center"] for b in agg["bins"] if b["mean_correct"] is not None and b["count_traces"] > 0}
    hp = [hazard[x] / len(per) if x in defined else 0.0 for x in RIGHT_EDGE_GRID]
    hp_full = [hazard[x] / len(per) for x in RIGHT_EDGE_GRID]
    return {"fotu": sc["fotu"], "sotu": hazard_entropy(hp), "sotu_full": hazard_entropy(hp_full), "rr": 100.0 * float(np.mean(rates)) if rates else 0.0,
            "n_traces": len(per)}


def cached_metrics(main: sqlite3.Connection, student: str, teacher: str) -> dict:
    """Cached FOTU, SOTU and regression rate for one (student, teacher) from the main DB."""
    b = main.execute("SELECT bin_center, mean_correct, hazard_prob FROM pu_percentage_bins WHERE dataset='math' "
                     "AND student_model=? AND teacher_model=? ORDER BY bin_center", (student, teacher)).fetchall()
    if not b:
        return {"fotu": None, "sotu": None, "rr": None}
    hp = {x: 0.0 for x in RIGHT_EDGE_GRID}
    for x, _, h in b:
        hp[int(x)] = h
    rr = main.execute("SELECT regression_percentage FROM pu_regression_cache WHERE dataset='math' AND student_model=? "
                      "AND teacher_model=?", (student, teacher)).fetchone()
    return {"fotu": float(np.mean([m for _, m, _ in b])), "sotu": hazard_entropy([hp[x] for x in RIGHT_EDGE_GRID]),
            "rr": rr[0] if rr else None}


def rank_compare(a: dict, b: dict) -> dict:
    """Spearman / Kendall and per-teacher rank change between two teacher -> value maps (a is the baseline)."""
    ts = [t for t in a if a[t] is not None and b.get(t) is not None]
    if len(ts) < 3:
        return {"n": len(ts)}
    va, vb = [a[t] for t in ts], [b[t] for t in ts]
    rho, prho = spearmanr(va, vb)
    tau, ptau = kendalltau(va, vb)
    ra = {t: i + 1 for i, t in enumerate(sorted(ts, key=lambda t: -a[t]))}
    rb = {t: i + 1 for i, t in enumerate(sorted(ts, key=lambda t: -b[t]))}
    return {"n": len(ts), "spearman": float(rho), "spearman_p": float(prho), "kendall": float(tau),
            "kendall_p": float(ptau), "rank_a": ra, "rank_b": rb,
            "max_abs_rank_change": max(abs(ra[t] - rb[t]) for t in ts),
            "n_rank_changed": sum(ra[t] != rb[t] for t in ts)}


def rankings(side: sqlite3.Connection, main: sqlite3.Connection) -> dict:
    """Per-student teacher metrics under math_equal, Math-Verify and mixed grading, with rank comparisons."""
    tr_old, tr_mv = defaultdict(set), defaultdict(set)
    for m, ti, o, v in side.execute("SELECT model, trace_index, old_score, mv_score FROM mv_traces"):
        if (o or 0) > 0.5:
            tr_old[m].add(ti)
        if v is not None and v > 0.5:
            tr_mv[m].add(ti)
    res = {}
    for student, table in STUDENTS.items():
        teachers = [r[0] for r in main.execute("SELECT DISTINCT teacher_model FROM pu_percentage_bins "
                                               "WHERE dataset='math' AND student_model=?", (student,))]
        per = {}
        for t in sorted(teachers):
            rows = side.execute("SELECT trace_index, percentage_complete, num_steps, old_score, mv_score, "
                                "old_teacher_score FROM mv_pu WHERE table_name=? AND teacher_model=?",
                                (table, t)).fetchall()
            if not rows:
                logger.warning(f"{student}/{t}: no side-DB rows")
                continue
            # (a) uses the student table's own teacher_score column, as the cache does
            old_filter = {r[0] for r in rows if (r[5] or 0) > 0.5}
            old_rows = [(r[0], r[1], r[2], r[3]) for r in rows]
            mv_rows = [(r[0], r[1], r[2], r[4] if r[4] is not None else 0.0) for r in rows]
            n_mv_null = sum(r[4] is None for r in rows)
            a = teacher_metrics(old_rows, old_filter)
            b = teacher_metrics(mv_rows, tr_mv[t])
            stud_only = teacher_metrics(mv_rows, old_filter)
            filt_only = teacher_metrics(old_rows, tr_mv[t])
            cached = cached_metrics(main, student, t)
            per[t] = {"a_old": a, "b_mv": b, "mv_student_only": stud_only, "mv_filter_only": filt_only,
                      "cached": cached, "n_mv_null_rows_scored_0": n_mv_null,
                      "filter_old_vs_traces_old_equal": old_filter == (tr_old[t] & {r[0] for r in rows}),
                      "phi_sample_mismatch": (student == "microsoft_phi_3_mini_128k" and t in PHI_MISMATCHED),
                      "sanity_abs_diff": {k: (abs(a[k] - cached[k]) if a[k] is not None and cached[k] is not None
                                              else None) for k in ("fotu", "sotu", "rr")}}
            logger.info(f"{student}/{t}: FOTU old {a['fotu']:.4f} (cache {cached['fotu']}) -> MV {b['fotu']:.4f}; "
                        f"n {a['n_traces']}->{b['n_traces']}")
        comp = {}
        for metric in ("fotu", "sotu", "sotu_full", "rr"):
            va = {t: per[t]["a_old"][metric] for t in per}
            comp[metric] = {
                "a_vs_b": rank_compare(va, {t: per[t]["b_mv"][metric] for t in per}),
                "a_vs_student_only": rank_compare(va, {t: per[t]["mv_student_only"][metric] for t in per}),
                "a_vs_filter_only": rank_compare(va, {t: per[t]["mv_filter_only"][metric] for t in per}),
            }
            if student == "microsoft_phi_3_mini_128k":
                keep = [t for t in per if t not in PHI_MISMATCHED]
                comp[metric]["a_vs_b_excl_phi_mismatched"] = rank_compare(
                    {t: va[t] for t in keep}, {t: per[t]["b_mv"][metric] for t in keep})
        res[student] = {"per_teacher": per, "compare": comp}
    cross = {}
    s1, s2 = "microsoft_phi_3_mini_128k", "meta_llama_llama_3_2_1b"
    for metric in ("fotu", "sotu", "sotu_full", "rr"):
        for cond in ("a_old", "b_mv"):
            p1 = {t: v[cond][metric] for t, v in res[s1]["per_teacher"].items()}
            p2 = {t: v[cond][metric] for t, v in res[s2]["per_teacher"].items()}
            cross[f"{metric}_{cond}"] = {k: v for k, v in rank_compare(p1, p2).items() if not k.startswith("rank_")}
            keep = [t for t in p1 if t not in PHI_MISMATCHED]
            cross[f"{metric}_{cond}_excl_phi_mismatched"] = {
                k: v for k, v in rank_compare({t: p1[t] for t in keep}, {t: p2.get(t) for t in keep}).items()
                if not k.startswith("rank_")}
    res["cross_student_phi_vs_llama"] = cross
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stages", default="agreement,flips,rankings")
    ap.add_argument("--flips-out", default=None, help="optional extra path for the flip samples JSON")
    args = ap.parse_args()
    log = setup_logging()
    logger.info(f"Starting {__name__}: timestamp={datetime.now()}, user={getpass.getuser()}, cuda=False, log={log}")
    side = sqlite3.connect(f"file:{SIDE_DB}?mode=ro", uri=True)
    main_db = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    out = json.load(open(OUT_JSON)) if OUT_JSON.exists() else {}
    out["meta"] = {"script": "analysis/lib/mathverify_rankings.py",
                   "side_db": str(SIDE_DB), "main_db": f"{MAIN_DB} (mode=ro)",
                   "side_db_meta": dict(side.execute("SELECT key, value FROM mv_meta").fetchall()),
                   "log": str(log), "seed": SEED, "phi_mismatched_teachers": sorted(PHI_MISMATCHED),
                   "mv_null_policy": "rows with MV timeout/error scored 0 in TU (as the default grader does for timeouts)"}
    stages = args.stages.split(",")
    if "agreement" in stages:
        out["agreement"] = agreement(side)
    if "flips" in stages:
        out["flips"] = flip_samples(side)
        if args.flips_out:
            json.dump(out["flips"], open(args.flips_out, "w"), indent=1, default=str)
    if "rankings" in stages:
        out["rankings"] = rankings(side, main_db)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1, default=str)
    logger.info(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
