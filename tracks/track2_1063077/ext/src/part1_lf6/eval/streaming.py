"""Streaming evaluator reimplementing the official `benchmark_utils/streaming.py::predict_streams` contract.

* One stream = one participant × session. Windows of a stream are contiguous, recordings (runs) in acquisition order,
  windows chronological within a recording — violations raise.
* Every stream runs on ``copy.deepcopy(model)`` whose optional ``reset_state()`` is called first. The original model
  object is never called.
* ``predict`` receives exactly one window ``(1, C, T)`` per call and must return one prediction.

The loader protocol is the official one: an iterable of ``(X, y, info)`` batches where ``info`` holds per-window
``stream_id``, ``record_id``, ``onset`` and (for PROTEUS) ``context_id``. ``X`` may be a torch tensor or a numpy array.
"""
from __future__ import annotations
import copy
import numpy as np

STREAM_KEYS = ("stream_id", "record_id", "onset")


def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def fresh_model(model):
    try:
        clone = copy.deepcopy(model)
    except Exception as err:  # pragma: no cover - mirrors official error text
        raise TypeError(f"streamed evaluation deep-copies the model for every stream; deepcopy failed: {err!r}") from err
    reset = getattr(clone, "reset_state", None)
    if callable(reset):
        reset()
    return clone


def _columns(info, n):
    columns = {}
    for key, value in info.items():
        value = np.asarray(to_numpy(value)).reshape(-1)
        if len(value) == n:
            columns[key] = value
    missing = [k for k in STREAM_KEYS if k not in columns]
    if missing:
        raise KeyError(f"streamed evaluation needs info{missing} for every window; got {sorted(info)}")
    return columns


def predict_streams(model, loader, on_window=None):
    """Return ``(y_true, y_pred, info)`` with one row per window in loader order.

    ``on_window(i, stream_id, pred)`` is an optional progress callback.
    """
    y_true, y_pred, infos = [], [], []
    current = None
    stream = record = None
    finished_streams, finished_records = set(), set()
    last_onset = -np.inf
    count = 0
    for X, y, info in loader:
        n = len(X)
        columns = _columns(info, n)
        streams, records = columns["stream_id"], columns["record_id"]
        onsets = columns["onset"].astype(np.float64)
        for i in range(n):
            if streams[i] != stream:
                if streams[i] in finished_streams:
                    raise ValueError(f"stream {streams[i]} resumes after another stream started; streams must be contiguous")
                if stream is not None:
                    finished_streams.add(stream)
                stream = streams[i]
                current = None
                current = fresh_model(model)
            if records[i] != record:
                if records[i] in finished_records:
                    raise ValueError(f"recording {records[i]} resumes after another recording started")
                if record is not None:
                    finished_records.add(record)
                record, last_onset = records[i], -np.inf
            if onsets[i] < last_onset:
                raise ValueError(f"recording {record}: window at {onsets[i]} after {last_onset}; windows must be in time order")
            last_onset = onsets[i]
            pred = np.asarray(to_numpy(current.predict(X[i:i + 1])))
            if pred.ndim == 0 or pred.shape[0] != 1:
                raise ValueError(f"predict(X) must return one prediction per window; got shape {pred.shape}")
            y_pred.append(pred[0])
            y_true.append(to_numpy(y[i]))
            if on_window is not None:
                on_window(count, stream, pred[0])
            count += 1
        infos.append(columns)
    if not y_true:
        raise ValueError("the loader yielded no window")
    info = {k: np.concatenate([c[k] for c in infos]) for k in infos[0]}
    return np.stack(y_true), np.stack(y_pred), info


class SessionStreamLoader:
    """Build an official-style loader from in-memory session data.

    ``sessions``: list of dicts ``{participant, session, records: [ {run:int, interface:str, X:(n,C,T), y:(n,), onset:(n,)} ]}``.
    Records are emitted in ascending ``run`` order, windows in ascending onset. ``stream_id`` is a dense integer per
    session, ``record_id`` a dense integer per run, ``context_id`` 0 for Graz and 1 for BrainHero. ``meta`` lists the
    string identities for building prediction tables.
    """
    CONTEXTS = {"Graz": 0, "BrainHero": 1}

    def __init__(self, sessions, batch_size=1, as_torch=True, device="cpu"):
        self.sessions = sessions
        self.batch_size = int(batch_size)
        self.as_torch = as_torch
        self.device = device
        self.meta = []

    def __iter__(self):
        self.meta = []
        rec_counter = 0
        for sid, sess in enumerate(self.sessions):
            records = sorted(sess["records"], key=lambda r: int(r["run"]))
            for rec in records:
                order = np.argsort(np.asarray(rec["onset"], dtype=float), kind="stable")
                X = np.asarray(rec["X"])[order]
                y = np.asarray(rec["y"])[order]
                onset = np.asarray(rec["onset"], dtype=float)[order]
                ctx = self.CONTEXTS[rec["interface"]]
                for start in range(0, len(X), self.batch_size):
                    sl = slice(start, start + self.batch_size)
                    xb = X[sl]
                    if self.as_torch:
                        import torch
                        xb = torch.as_tensor(xb, dtype=torch.float32, device=self.device)
                    n = len(y[sl])
                    info = dict(stream_id=np.full(n, sid), record_id=np.full(n, rec_counter), onset=onset[sl],
                                context_id=np.full(n, ctx), subject_id=np.full(n, sid))
                    for j in range(n):
                        self.meta.append(dict(participant=sess["participant"], session=sess["session"], context=rec["interface"],
                                              run=int(rec["run"]), onset=float(onset[sl][j]), window_index=len(self.meta)))
                    yield xb, y[sl], info
                rec_counter += 1


def predictions_table(loader: SessionStreamLoader, y_true, y_pred):
    """Combine loader metadata with streamed outputs into the canonical prediction table."""
    import pandas as pd
    t = pd.DataFrame(loader.meta)
    t["truth"] = np.asarray(y_true).astype(int)
    t["prediction"] = np.asarray(y_pred).astype(int)
    return t
