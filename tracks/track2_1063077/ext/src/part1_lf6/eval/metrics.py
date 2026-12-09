"""Official Track 02 scoring, reimplemented from `tracks/bci_decoding/objective.py` + `benchmark_utils/metrics.py`
(competition repo commit 442edcd8, archived under evidence/official_20261014/).

Semantics that matter:
* ``balanced_accuracy`` = unweighted mean recall over the classes present in truth ∪ prediction. A class that is
  predicted but absent from the truth counts with recall 0 (torchmetrics multiclass macro Accuracy). This differs
  from sklearn's balanced_accuracy_score, which ignores such classes.
* The ranking score is the mean of per-cell balanced accuracy, one cell per (participant, session, interface).
  Every cell counts equally regardless of its number of windows.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

CLASS_NAMES = {0: "MI", 1: "CALC", 2: "WORD"}
REQUIRED_COLUMNS = ("participant", "session", "context", "truth", "prediction")


def balanced_accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("truth/prediction length mismatch")
    classes = np.union1d(y_true, y_pred)
    if not len(classes):
        return float("nan")
    recalls = [np.mean(y_pred[y_true == c] == c) if np.any(y_true == c) else 0.0 for c in classes]
    return float(np.mean(recalls))


def group_scores(metric, y_true, y_pred, groups):
    """One score per distinct group key (sorted key order), as the official ``group_scores``."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if not len(y_true):
        return np.array([])
    keys = np.asarray(groups).reshape(len(y_true), -1)
    if keys.dtype.kind in "OUS":  # string keys: sorted factor codes per column keep the official sorted-key order
        keys = np.stack([pd.factorize(pd.Series(keys[:, j]), sort=True)[0] for j in range(keys.shape[1])], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    return np.array([metric(y_true[inverse == g], y_pred[inverse == g]) for g in range(inverse.max() + 1)])


def validate_table(table: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"prediction table lacks columns {missing}")
    if table.empty:
        raise ValueError("empty prediction table")
    t = table.copy()
    for c in ("participant", "session", "context"):
        t[c] = t[c].astype(str)
    for c in ("truth", "prediction"):
        if not np.issubdtype(np.asarray(t[c]).dtype, np.integer):
            vals = np.asarray(t[c], dtype=float)
            if not np.all(np.isfinite(vals)) or not np.all(vals == np.round(vals)):
                raise ValueError(f"column {c} must hold integer class indices")
            t[c] = vals.astype(int)
    return t


def score_table(table: pd.DataFrame) -> dict:
    """Official-style scores from a per-window prediction table.

    Returns a JSON-serialisable dict with the ranking score ``cell_mean`` and diagnostics. ``cells`` lists every
    (participant, session, context) cell with its BA, n, per-class recall/support and confusion matrix.
    """
    t = validate_table(table)
    y_true = t["truth"].to_numpy()
    y_pred = t["prediction"].to_numpy()
    cells = []
    for (p, s, c), part in t.groupby(["participant", "session", "context"], sort=True):
        yt, yp = part["truth"].to_numpy(), part["prediction"].to_numpy()
        classes = sorted(set(CLASS_NAMES) | set(yt.tolist()) | set(yp.tolist()))
        conf = [[int(((yt == a) & (yp == b)).sum()) for b in classes] for a in classes]
        support = {int(a): int((yt == a).sum()) for a in classes}
        recall = {int(a): (float(np.mean(yp[yt == a] == a)) if support[int(a)] else None) for a in classes}
        cells.append(dict(participant=p, session=s, context=c, n=int(len(part)), balanced_accuracy=balanced_accuracy(yt, yp),
                          accuracy=float(np.mean(yt == yp)), classes=[int(a) for a in classes], support=support, recall=recall,
                          confusion=conf, missing_truth_classes=[int(a) for a in CLASS_NAMES if support.get(a, 0) == 0]))
    cell_ba = np.array([c["balanced_accuracy"] for c in cells])
    sessions = group_scores(balanced_accuracy, y_true, y_pred, t[["participant", "session"]].to_numpy())
    per_participant = {}
    for c in cells:
        per_participant.setdefault(c["participant"], []).append(c["balanced_accuracy"])
    per_participant = {p: float(np.mean(v)) for p, v in sorted(per_participant.items())}
    per_context = {}
    for c in cells:
        per_context.setdefault(c["context"], []).append(c["balanced_accuracy"])
    per_context = {k: float(np.mean(v)) for k, v in sorted(per_context.items())}
    per_class_recall = {int(k): float(np.mean(y_pred[y_true == k] == k)) if np.any(y_true == k) else None for k in CLASS_NAMES}
    return dict(
        protocol="official_cell_mean_v1",
        cell_mean=float(cell_ba.mean()),
        session_mean=float(sessions.mean()),
        pooled_balanced_accuracy=balanced_accuracy(y_true, y_pred),
        accuracy=float(np.mean(y_true == y_pred)),
        n_windows=int(len(t)), n_cells=int(len(cells)), n_sessions=int(len(sessions)),
        per_participant=per_participant, per_context=per_context, per_class_recall=per_class_recall,
        worst_participant=min(per_participant, key=per_participant.get),
        cells=cells,
    )


def paired_participant_comparison(baseline: pd.DataFrame, candidate: pd.DataFrame, key_columns=("participant", "session", "context", "window_index")) -> dict:
    """Promotion check: same evaluation window, participant-level paired comparison.

    Both tables must cover exactly the same windows (matched on ``key_columns`` when present, else on row count and
    truth sequence). Returns per-participant deltas, the count improved, and the rule verdict
    (≥7 of 10 participants improved AND mean cell score improved; thresholds configurable by caller).
    """
    b, c = validate_table(baseline), validate_table(candidate)
    keys = [k for k in key_columns if k in b.columns and k in c.columns]
    if keys:
        bk = b[keys].astype(str).agg("|".join, axis=1)
        ck = c[keys].astype(str).agg("|".join, axis=1)
        if sorted(bk) != sorted(ck):
            raise ValueError("baseline and candidate do not cover the same evaluation windows")
    else:
        if len(b) != len(c) or not np.array_equal(b["truth"].to_numpy(), c["truth"].to_numpy()):
            raise ValueError("baseline and candidate are not aligned on the same evaluation windows")
    sb, sc = score_table(b), score_table(c)
    parts = sorted(set(sb["per_participant"]) | set(sc["per_participant"]))
    deltas = {p: sc["per_participant"][p] - sb["per_participant"][p] for p in parts}
    improved = sum(d > 0 for d in deltas.values())
    return dict(n_participants=len(parts), n_improved=int(improved), per_participant_delta=deltas,
                baseline_cell_mean=sb["cell_mean"], candidate_cell_mean=sc["cell_mean"],
                mean_delta=sc["cell_mean"] - sb["cell_mean"])


def promotion_verdict(comparison: dict, min_improved: int = 7, n_required: int = 10) -> dict:
    ok = comparison["n_participants"] >= n_required and comparison["n_improved"] >= min_improved and comparison["mean_delta"] > 0
    return dict(promoted=bool(ok), rule=f">={min_improved}/{n_required} participants improved and cell_mean improved",
                n_improved=comparison["n_improved"], mean_delta=comparison["mean_delta"])


def score_file(path, out=None) -> dict:
    """Score a saved predictions CSV (columns: participant, session, context, truth, prediction, ...)."""
    table = pd.read_csv(path, dtype={"participant": str, "session": str, "context": str})
    result = score_table(table)
    result["source"] = str(path)
    if out:
        Path(out).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="Recompute official-style scores from saved predictions")
    ap.add_argument("predictions_csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", default=None, help="baseline predictions CSV for a paired participant comparison")
    a = ap.parse_args()
    r = score_file(a.predictions_csv, a.out)
    summary = {k: r[k] for k in ("cell_mean", "session_mean", "pooled_balanced_accuracy", "accuracy", "n_windows", "n_cells", "per_participant", "per_context", "per_class_recall")}
    if a.compare:
        cmp = paired_participant_comparison(pd.read_csv(a.compare, dtype=str), pd.read_csv(a.predictions_csv, dtype=str))
        summary["comparison"] = cmp
        summary["verdict"] = promotion_verdict(cmp)
    json.dump(summary, sys.stdout, indent=2)
    print()
