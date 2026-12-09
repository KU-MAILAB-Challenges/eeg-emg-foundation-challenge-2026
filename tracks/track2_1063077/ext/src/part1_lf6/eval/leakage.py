"""Leakage / contract checks for a candidate model under the streaming protocol.

Each check takes a *model object* (the thing ``load_model`` returns: exposes ``predict``, optionally ``reset_state``)
and official-style loaders. Checks are deterministic-model checks: run them with fixed seeds; models with
intentional stochastic inference must expose ``seed``/deterministic mode for the check.

1. session_independence  — predictions of a stream must be identical whether it is evaluated alone, first, or after
   other streams. Proves no state crosses session boundaries (deepcopy + reset_state work).
2. original_untouched    — the original model object must be byte-identical (pickle hash) after streaming.
3. causality             — predictions of the first k windows of a stream must be identical when the stream is
   truncated after k windows (no use of future windows).
4. split_disjointness    — fit/eval session sets of a fold are disjoint; U folds separate participants; S folds put
   only earlier sessions in fit.
"""
from __future__ import annotations
import hashlib, pickle
import numpy as np
from .streaming import predict_streams, SessionStreamLoader
from .splits import check_disjoint


def _hash_model(model) -> str:
    try:
        return hashlib.sha256(pickle.dumps(model)).hexdigest()
    except Exception:
        state = getattr(model, "state_dict", None)
        if callable(state):
            import io, torch
            buf = io.BytesIO(); torch.save({k: v.cpu() for k, v in state().items()}, buf)
            return hashlib.sha256(buf.getvalue()).hexdigest()
        raise


def _per_stream(y_pred, info):
    out = {}
    for sid in np.unique(info["stream_id"]):
        out[int(sid)] = np.asarray(y_pred)[info["stream_id"] == sid]
    return out


def check_session_independence(model, sessions, **loader_kw) -> dict:
    """Evaluate all sessions forward, reversed and each alone; per-session predictions must agree."""
    base = SessionStreamLoader(sessions, **loader_kw)
    _, pf, inf_f = predict_streams(model, base)
    forward = _per_stream(pf, inf_f)
    rev = SessionStreamLoader(list(reversed(sessions)), **loader_kw)
    _, pr, inf_r = predict_streams(model, rev)
    reversed_map = _per_stream(pr, inf_r)
    n = len(sessions)
    mismatches = []
    for sid in range(n):
        if not np.array_equal(forward[sid], reversed_map[n - 1 - sid]):
            mismatches.append(dict(session=sid, order="reversed"))
        alone = SessionStreamLoader([sessions[sid]], **loader_kw)
        _, pa, inf_a = predict_streams(model, alone)
        if not np.array_equal(forward[sid], _per_stream(pa, inf_a)[0]):
            mismatches.append(dict(session=sid, order="alone"))
    return dict(check="session_independence", passed=not mismatches, mismatches=mismatches, n_sessions=n)


def check_original_untouched(model, sessions, **loader_kw) -> dict:
    before = _hash_model(model)
    predict_streams(model, SessionStreamLoader(sessions, **loader_kw))
    after = _hash_model(model)
    return dict(check="original_untouched", passed=before == after, before=before, after=after)


def check_causality(model, session, k=None, **loader_kw) -> dict:
    """Truncate the single session after k windows and compare the common prefix."""
    full = SessionStreamLoader([session], **loader_kw)
    _, pf, _ = predict_streams(model, full)
    n = len(pf)
    k = n // 2 if k is None else int(k)
    truncated = _truncate_session(session, k)
    _, pt, _ = predict_streams(model, SessionStreamLoader([truncated], **loader_kw))
    same = np.array_equal(pf[:k], pt[:k]) and len(pt) == k
    return dict(check="causality", passed=bool(same), k=k, n=n)


def _truncate_session(session, k):
    records = sorted(session["records"], key=lambda r: int(r["run"]))
    out, left = [], k
    for rec in records:
        if left <= 0:
            break
        order = np.argsort(np.asarray(rec["onset"], dtype=float), kind="stable")
        take = min(left, len(order))
        sel = order[:take]
        out.append(dict(rec, X=np.asarray(rec["X"])[sel], y=np.asarray(rec["y"])[sel], onset=np.asarray(rec["onset"], dtype=float)[sel]))
        left -= take
    return dict(session, records=out)


def check_split_disjointness(fold) -> dict:
    try:
        check_disjoint(fold)
        return dict(check="split_disjointness", passed=True, fold=fold["fold"])
    except ValueError as err:
        return dict(check="split_disjointness", passed=False, fold=fold["fold"], error=str(err))


def run_all(model, sessions, fold=None, **loader_kw) -> dict:
    results = [check_session_independence(model, sessions, **loader_kw), check_original_untouched(model, sessions, **loader_kw),
               check_causality(model, sessions[0], **loader_kw)]
    if fold is not None:
        results.append(check_split_disjointness(fold))
    return dict(passed=all(r["passed"] for r in results), results=results)
