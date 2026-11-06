"""Transfer-utility (TU) curve math shared by migration and analysis: score normalization, right-edge
percentage bins, per-trace curves, and teacher-level aggregation."""

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


logger = logging.getLogger(__name__)


RIGHT_EDGE_GRID: List[int] = list(range(2, 101, 2))


@dataclass(frozen=True)
class PURow:
    """Minimal PU row needed for TU curve computations."""

    percentage_complete: float
    score: float
    num_steps: int


def assign_right_edge_bin(pct: float, *, eps: float = 1e-9) -> Optional[int]:
    """Map percentage_complete to its right-edge bin x in {2,4,...,100}, covering (x-2, x]; None if pct <= 0."""
    if pct is None:
        return None

    try:
        pct_f = float(pct)
    except Exception:
        return None

    if pct_f <= 0:
        return None

    if pct_f > 100:
        logger.warning(f"percentage_complete > 100 encountered ({pct_f}); clamping to 100")
        pct_f = 100.0

    # Small epsilon so pct=2.0 maps to 2 (not 4) under float noise.
    right_edge = int(math.ceil((pct_f - eps) / 2.0) * 2)
    if right_edge < 2:
        right_edge = 2
    if right_edge > 100:
        right_edge = 100
    return right_edge


def normalize_connections_score_value(val: float, *, eps: float = 1e-6) -> float:
    """Normalize a Connections score to [0,1]: values above 1 are treated as raw 0-4 group counts and divided by 4."""
    try:
        v = float(val)
    except Exception:
        v = 0.0

    if v > 1.0 + eps:
        v = v / 4.0

    if v < 0.0:
        v = 0.0
    if v > 1.0:
        v = 1.0
    return v


def normalize_pu_score(dataset: str, score: float) -> float:
    """Normalize a PU row score to [0,1] (binary datasets: 1 if score > 0)."""
    ds = (dataset or '').lower()
    if ds == 'connections':
        return normalize_connections_score_value(score)

    # Binary datasets: y = 1[score > 0].
    try:
        s = float(score)
    except Exception:
        s = 0.0
    return 1.0 if s > 0 else 0.0


def _rows_to_step_sequence(rows: List[PURow], dataset: str) -> Tuple[List[int], List[float]]:
    """Collapse PU rows into a per-step mean sequence ordered by num_steps."""
    by_step: Dict[int, List[float]] = {}
    for r in rows:
        by_step.setdefault(int(r.num_steps), []).append(normalize_pu_score(dataset, r.score))

    steps_sorted = sorted(by_step.keys())
    y_seq = [sum(by_step[s]) / len(by_step[s]) for s in steps_sorted]
    return steps_sorted, y_seq


def compute_trace_curve(rows: List[PURow], *, dataset: str, grid: List[int] = RIGHT_EDGE_GRID) -> Dict[str, Any]:
    """Compute one trace's TU curve on the right-edge grid from its PU rows (one dataset, teacher, student, trace).

    Interior gaps are linearly interpolated and bins past the last observation carry the last value forward.
    """
    # Aggregate observed values per bin.
    bin_scores: Dict[int, List[float]] = {}
    for r in rows:
        x = assign_right_edge_bin(r.percentage_complete)
        if x is None:
            continue
        bin_scores.setdefault(x, []).append(normalize_pu_score(dataset, r.score))

    observed_bins = sorted(bin_scores.keys())
    trace_curve: Dict[int, Optional[float]] = {x: None for x in grid}
    for x in observed_bins:
        ys = bin_scores[x]
        trace_curve[x] = float(sum(ys) / len(ys)) if ys else None

    max_observed_x = max(observed_bins) if observed_bins else None

    # Fill interior gaps by linear interpolation when we have at least 2 observed bins.
    if len(observed_bins) >= 2:
        for x in grid:
            if trace_curve[x] is not None:
                continue
            if x <= observed_bins[0] or x >= observed_bins[-1]:
                continue

            left_candidates = [b for b in observed_bins if b < x]
            right_candidates = [b for b in observed_bins if b > x]
            if not left_candidates or not right_candidates:
                continue

            x0 = left_candidates[-1]
            x1 = right_candidates[0]
            y0 = trace_curve[x0]
            y1 = trace_curve[x1]
            if y0 is None or y1 is None or x1 == x0:
                continue

            t = (x - x0) / (x1 - x0)
            trace_curve[x] = float((1 - t) * y0 + t * y1)

    # Carry-forward beyond max observed bin if we have at least one observed bin.
    if max_observed_x is not None:
        last_val = trace_curve[max_observed_x]
        if last_val is not None:
            for x in grid:
                if x > max_observed_x and trace_curve[x] is None:
                    trace_curve[x] = float(last_val)

    # Clamp
    for x in grid:
        y = trace_curve[x]
        if y is None:
            continue
        if y < 0.0:
            trace_curve[x] = 0.0
        elif y > 1.0:
            trace_curve[x] = 1.0

    defined_vals = [v for v in trace_curve.values() if v is not None]
    trace_fotu = float(sum(defined_vals) / len(defined_vals)) if defined_vals else None

    # Regression rate on the observed sampled sequence (no interpolation).
    _, y_seq = _rows_to_step_sequence(rows, dataset)
    if len(y_seq) >= 2:
        regressions = sum(1 for i in range(len(y_seq) - 1) if y_seq[i + 1] < y_seq[i])
        trace_reg_rate = float(regressions / (len(y_seq) - 1))
    else:
        regressions = 0
        trace_reg_rate = None

    return {
        'trace_curve': trace_curve,
        'trace_fotu': trace_fotu,
        'trace_regression_rate': trace_reg_rate,
        'max_observed_x': int(max_observed_x) if max_observed_x is not None else None,
        'n_samples': int(len(y_seq)),
        'n_regressions': int(regressions),
    }


def aggregate_teacher_curve(trace_curves: List[Dict[str, Any]], *, grid: List[int] = RIGHT_EDGE_GRID) -> Dict[str, Any]:
    """Aggregate trace-level curves into a teacher-level curve (trace-weighted)."""
    per_bin: Dict[int, List[float]] = {x: [] for x in grid}

    for tc in trace_curves:
        curve = tc.get('trace_curve') or {}
        for x in grid:
            y = curve.get(x)
            if y is None:
                continue
            per_bin[x].append(float(y))

    bins: List[Dict[str, Any]] = []
    for x in grid:
        vals = per_bin[x]
        if not vals:
            mean = None
            std = None
            count = 0
        else:
            mean = float(sum(vals) / len(vals))
            if len(vals) >= 2:
                mu = mean
                std = float(math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)))
            else:
                std = 0.0
            count = int(len(vals))
        bins.append({'bin_center': x, 'mean_correct': mean, 'std_correct': std, 'count_traces': count})

    return {'bins': bins}


def compute_teacher_scalars(teacher_bins: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute FOTU and SOTU (OLS R^2) from pooled teacher curve points."""
    xs: List[float] = []
    ys: List[float] = []
    for b in teacher_bins:
        y = b.get('mean_correct')
        if y is None:
            continue
        xs.append(float(b['bin_center']))
        ys.append(float(y))

    if not ys:
        return {'fotu': None, 'sotu_r2': None}

    fotu = float(sum(ys) / len(ys))

    if len(xs) < 2:
        return {'fotu': fotu, 'sotu_r2': None}

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0:
        return {'fotu': fotu, 'sotu_r2': 0.0}

    a = sum((xs[i] - x_mean) * (ys[i] - y_mean) for i in range(len(xs))) / denom
    b = y_mean - a * x_mean
    y_pred = [a * x + b for x in xs]
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((ys[i] - y_pred[i]) ** 2 for i in range(len(ys)))
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

    return {'fotu': fotu, 'sotu_r2': r2}
