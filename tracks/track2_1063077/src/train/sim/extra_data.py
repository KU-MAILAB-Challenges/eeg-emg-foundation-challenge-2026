"""Optional TRAINING-ONLY extra data for leaderboard recipes (2026-10-19).

The official rules let participants train on the public PROTEUS release with their own windows / preprocessing and
on the resting-state runs; the evaluation input is always the (1, 41, 480) window. On this leaderboard part of the
public data is the round's TEST data, so recipes may not read the raw files themselves (rule R2). Instead, a recipe
whose fit() has an `extra` parameter receives a TrainExtra object that opens ONLY the round's training sessions
(every run of those sessions: acquisition, online, and the two resting-state runs). Anything else raises
PermissionError.

  extra.sessions                      training sessions of this round, e.g. ["P01_s1", "P04_s1", ...]
  extra.runs(sess=None)               DataFrame: sess, subject, session, run, task, kind, iface, n_samples
                                      kind in {acquisition, online, rest_eyes_open, rest_eyes_closed}
  extra.load(sess, run, task)         dict(X=(41, T) float32 uV at 120 Hz (official chain on the whole run),
                                           events=DataFrame(onset_s, code, y))   code: mi/sub/word/start_feedback/...
  extra.epochs(tmin=1.0, tmax=5.0)    cue-locked windows of every training task run: X (n, 41, L) at 120 Hz, y (n,),
                                      info DataFrame (same columns as fit's info). tmin=1, tmax=5 gives exactly the
                                      official windows; e.g. tmin=0.5, tmax=5.5 allows real time-shift crops.
                                      Trials whose window leaves the run are dropped.
  extra.rest(sess)                    dict(eyes_open=(41, T), eyes_closed=(41, T)) at 120 Hz, official chain
  extra.raw500(sess, run, task)       unfiltered 41-channel EEG at 500 Hz in uV (MNE read of the EDF), for custom
                                      preprocessing. Slow (reads the EDF); cache it yourself inside fit if needed.
The cache is built by scripts/build_train_extra.py (identical to the official windows, correlation >= 0.99999999).
"""
from pathlib import Path
import json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "sim" / "_extra" / "proteus"
BIDS = ROOT / "data" / "Dreyer2026Proteus" / "download" / "nm000290"
SF = 120.0


class TrainExtra:
    def __init__(self, sessions):
        self._allowed = frozenset(sessions)
        idx = pd.read_csv(CACHE / "index.csv")
        self._idx = idx[idx.sess.isin(self._allowed)].reset_index(drop=True)

    @property
    def sessions(self):
        return sorted(self._allowed)

    def _check(self, sess):
        if sess not in self._allowed:
            raise PermissionError(f"session {sess!r} is not a training session of this round (allowed: {self.sessions})")

    def runs(self, sess=None):
        if sess is not None: self._check(sess); return self._idx[self._idx.sess == sess].drop(columns="file").reset_index(drop=True)
        return self._idx.drop(columns="file").copy()

    def _row(self, sess, run, task):
        self._check(sess)
        r = self._idx[(self._idx.sess == sess) & (self._idx.run == run) & ((self._idx.task == task) if task else True)]
        if len(r) != 1: raise KeyError(f"no unique run sess={sess} run={run} task={task} (use runs({sess!r}) to list)")
        return r.iloc[0]

    def load(self, sess, run, task=None):
        r = self._row(sess, run, task); z = np.load(CACHE / r.file, allow_pickle=True)   # our own cache (event names are a str object array)
        ev = pd.DataFrame(dict(onset_s=z["onset_s"], code=z["code"], y=z["y"]))
        return dict(X=z["X"], events=ev, sfreq=SF, task=r.task, kind=r.kind, iface=r.iface)

    def epochs(self, tmin=1.0, tmax=5.0, kinds=("acquisition", "online")):
        L = int(round((tmax - tmin) * SF)); Xs, ys, rows = [], [], []
        for _, r in self._idx[self._idx.kind.isin(kinds)].iterrows():
            d = self.load(r.sess, r.run, r.task); cue = d["events"][d["events"].y >= 0]
            for _, e in cue.iterrows():
                a = int(round((e.onset_s + tmin) * SF))
                if a < 0 or a + L > d["X"].shape[1]: continue
                Xs.append(d["X"][:, a:a + L]); ys.append(int(e.y))
                rows.append(dict(subject=r.subject, session=r.session, sess=r.sess, run=r.run, start=round(e.onset_s + 1.0, 3), context=r.iface))
        info = pd.DataFrame(rows)
        return (np.stack(Xs).astype(np.float32) if Xs else np.zeros((0, 41, L), np.float32)), np.asarray(ys, np.int64), info

    def rest(self, sess):
        self._check(sess); out = {}
        for _, r in self._idx[(self._idx.sess == sess) & self._idx.kind.str.startswith("rest")].iterrows():
            out[r.kind.replace("rest_", "")] = self.load(sess, r.run, r.task)["X"]
        return out

    def raw500(self, sess, run, task=None):
        r = self._row(sess, run, task)
        import mne
        mne.set_log_level("ERROR")
        edf = BIDS / f"sub-{r.subject}" / f"ses-{r.session}" / "eeg" / f"sub-{r.subject}_ses-{r.session}_task-{r.task}_run-{r.run}_eeg.edf"
        ch = json.loads((ROOT / "results" / "analysis" / "ch_names.json").read_text())
        raw = mne.io.read_raw_edf(str(edf), preload=True); raw.pick(ch); raw.reorder_channels(ch)
        return dict(X=(raw.get_data() * 1e6).astype(np.float32), sfreq=float(raw.info["sfreq"]))


def wants_extra(fit):
    """True if the recipe's fit() accepts an `extra` argument (keyword or **kwargs)."""
    import inspect
    p = inspect.signature(fit).parameters
    return "extra" in p or any(v.kind == v.VAR_KEYWORD for v in p.values())
