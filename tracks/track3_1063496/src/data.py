"""Builds the data caches and defines the splits.

    python data.py            data/muse.npz: all Muse recordings through the official kit pipeline
    python data.py psg        data/psg.npz: the part before first N2 of the public PSG nights (HMC, PhysioNet 2018)
    python data.py psgstage   data/psg_stage.npz: sleep stage of every PSG window (needed by gsscfeat_gpu.py to choose the GSSC input scale;
                              never a model input or target)

One window = 5 s at 128 Hz, channels TP9 AF7 AF8 TP10 in microvolts, no filter; windows of a recording are in chronological order.
y = seconds from that window to first N2, clipped to 0-600.
Model inputs: current and earlier windows of the same recording and the number of windows received.
Not model inputs: the length of the recording, the position relative to its end, later windows, timestamps, identifiers (name, subject and
session are used only for the split).  In the public data first N2 is always 300 s before the end of the recording, so its length or the
position relative to its end would give the answer away."""
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ["T3_ROOT"]) if os.environ.get("T3_ROOT") else Path(__file__).resolve().parent   # work root ($T3_ROOT; the folder of this file if it is not set)
KIT = REPO / "competition"                                  # official starter kit, not modified
RAW = KIT / "tracks/sleep_onset/data/neural_compet"         # data folder of the kit (holds Interaxon2026Muse)
NB_CACHE = REPO / "data/nb_cache"                           # intermediate cache of neuralset
CACHE = REPO / "data/muse.npz"
SPLITS = ("train", "val", "test")   # val = unseen participants, test = new night of seen participants
NF, SEED = 5, 20261026              # five-fold cross-validation


def build():
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    sys.path.insert(0, str(KIT))
    from neuralbench.data import Data
    from benchmark_utils.nb_task import _channel_names, _quiet_neuro_logs, _task_data_config

    cache = {f"{k}.infra.folder": str(NB_CACHE) for k in ("study.source", "neuro")}
    cfg = _task_data_config("eeg", "_sleep_onset_stream", None, RAW,
                            {"num_workers": 0, "pin_memory": False, "persistent_workers": False, **cache})
    _quiet_neuro_logs()
    loaders = Data(**cfg).prepare()

    X, y, rec, names, split = [], [], [], [], []
    for sp in SPLITS:
        ds = loaders[sp].dataset
        assert _channel_names(ds) == ["TP9", "AF7", "AF8", "TP10"], _channel_names(ds)
        tl = ds.triggers["timeline"].astype(str).to_numpy()
        start = np.r_[0, np.flatnonzero(tl[1:] != tl[:-1]) + 1]
        assert len(start) == len(set(tl)), f"{sp}: a recording is not contiguous"
        for i in range(0, len(ds), 512):
            b = ds[i:i + 512].data
            X.append(b["neuro"].numpy().astype(np.float32))
            y.append(b["target"].numpy().reshape(-1).astype(np.float32))
        rec.append(len(names) + np.cumsum(np.isin(np.arange(len(tl)), start)) - 1)
        names += list(tl[start]); split += [sp] * len(start)
        print(f"[data] {sp}: recordings {len(start)} · windows {len(tl)}", flush=True)

    names = np.array(names)
    subject = np.array([re.search(r"subject=([^,]+)", n).group(1) for n in names])
    session = np.array([re.search(r"session=([^,]+)", n).group(1) for n in names])
    X, y = np.concatenate(X), np.concatenate(y)
    assert X.shape[1:] == (4, 640) and len(X) == len(y) and np.isfinite(y).all()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, X=X, y=y, rec=np.concatenate(rec).astype(np.int32), name=names,
             subject=subject, session=session, split=np.array(split))
    os.replace(tmp, CACHE)
    print(f"[data] {CACHE} · recordings {len(names)} · windows {len(y)}", flush=True)


def load():
    """X (N,4,640) · y (N,) · rec (N,) recording index · per recording: name, subject, session, split."""
    with np.load(CACHE) as z:
        return {k: z[k] for k in z.files}       # every key is read once


# ---- Public PSG for pretraining: HMC (151 nights) and the PhysioNet 2018 training set (994 records), both with mastoid references ----
# Only the part before the first N2 epoch is used, at most 1,500 s as in the Muse data; it is fetched from PhysioNet's S3 bucket by byte range.
# Derivations that resemble the Muse channels (X - Fpz): TP9 ~ M1 - F4, TP10 ~ M2 - F3 (HMC: M2 - C3), AF7 ~ E1 - F3 (HMC: E1 - F4),
# AF8 ~ E1 - F4 (HMC: E2 - F4); where an eye channel (recorded against M2) is combined with F4 (against M1), the result also contains M1 - M2.
# Resampled to 128 Hz (resample_poly), microvolts, no other filter.
PSG = REPO / "data/psg.npz"
PSG_PART = REPO / "data/psg_part"                           # one file per record, so that an interrupted download can continue
S3 = "https://physionet-open.s3.amazonaws.com/"
PRE_S = 1500


def _get(url, lo=None, hi=None, tries=6):
    import time
    import urllib.request
    for k in range(tries):
        try:
            rq = urllib.request.Request(S3 + url, headers={"Range": f"bytes={lo}-{hi - 1}"} if lo is not None else {})
            with urllib.request.urlopen(rq, timeout=120) as r:
                b = r.read()
            assert lo is None or len(b) == hi - lo, (url, lo, hi, len(b))
            return b
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def _edf(url, t0, t1):
    """Fetches the seconds [t0, t1) of an EDF file -> {label: (signal in microvolts, sampling rate)}."""
    h = _get(url, 0, 256)
    ns, nh = int(h[252:256]), int(h[184:192])
    full = _get(url, 0, nh)
    f = lambda off, w: [full[256 + off * ns + i * w:256 + off * ns + (i + 1) * w].decode("latin1").strip()
                        for i in range(ns)]
    lab, dim = f(0, 16), f(96, 8)
    pmin, pmax, dmin, dmax, n = (np.array(f(o, 8), float) for o in (104, 112, 120, 128, 216))
    dur, nrec = float(h[244:252]), int(h[236:244])
    n = n.astype(int)
    r0, r1 = max(int(t0 // dur), 0), min(int(-(-t1 // dur)), nrec)
    raw = np.frombuffer(_get(url, nh + r0 * 2 * n.sum(), nh + r1 * 2 * n.sum()), "<i2").reshape(r1 - r0, n.sum())
    out, c = {}, np.r_[0, np.cumsum(n)]
    for i in range(ns):
        fs = n[i] / dur
        x = raw[:, c[i]:c[i + 1]].reshape(-1).astype(np.float64)
        x = (x - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]
        x *= 1000.0 if dim[i] == "mV" else 1.0
        a = int(round((t0 - r0 * dur) * fs))
        out[lab[i]] = (x[a:a + int(round((t1 - t0) * fs))], fs)
    return out


def _psg_one(ds, name):
    """One record -> (n, 4, 640) float16 windows, the last one ending where the first N2 epoch starts; None if there is no N2 or fewer than two windows before it."""
    from scipy.signal import resample_poly
    if ds == "hmc":
        txt = _get(f"hmc-sleep-staging/1.1/recordings/{name}_sleepscoring.txt").decode()
        on = [float(r.split(",")[2]) for r in txt.splitlines()[1:] if r.split(",")[4:5] == [" Sleep stage N2"]]
        if not on:
            return None
        t_on = min(on)
        n = min(int(t_on // 5), PRE_S // 5)
        s = _edf(f"hmc-sleep-staging/1.1/recordings/{name}.edf", t_on - 5 * n, t_on)
        g = lambda k: s[k][0]
        fs = s["EEG F4-M1"][1]
        mus = [-g("EEG F4-M1"), g("EOG E1-M2") - g("EEG F4-M1"), g("EOG E2-M2") - g("EEG F4-M1"), -g("EEG C3-M2")]
    else:
        import tempfile
        import wfdb
        base = f"challenge-2018/1.0.0/training/{name}/{name}"
        hea = _get(base + ".hea").decode().splitlines()
        nsig, fs = int(hea[0].split()[1]), float(hea[0].split()[2])
        sig = {r.split()[-1]: i for i, r in enumerate(hea[1:nsig + 1])}
        gain = [float(r.split()[2].split("/")[0].split("(")[0]) for r in hea[1:nsig + 1]]
        assert all("/uV" in hea[1 + sig[k]].split()[2] and "(" not in hea[1 + sig[k]].split()[2]
                   for k in ("F3-M2", "F4-M1", "E1-M2")), name
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, name + ".arousal").write_bytes(_get(base + ".arousal"))
            an = wfdb.rdann(str(Path(tmp, name)), "arousal")
        on = [int(t) for t, k in zip(an.sample, an.aux_note) if k == "N2"]
        if not on:
            return None
        s_on = min(on)
        n = min(int(s_on / fs // 5), PRE_S // 5)
        s0 = s_on - int(5 * n * fs)
        off = int(hea[1].split()[1].split("+")[1])
        raw = np.frombuffer(_get(base + ".mat", off + 2 * nsig * s0, off + 2 * nsig * s_on), "<i2").reshape(-1, nsig)
        g = lambda k: raw[:, sig[k]].astype(np.float64) / gain[sig[k]]
        mus = [-g("F4-M1"), g("E1-M2") - g("F3-M2"), g("E1-M2") - g("F4-M1"), -g("F3-M2")]
    if n < 2:
        return None
    up, down = {256.0: (1, 2), 200.0: (16, 25)}[fs]
    x = resample_poly(np.stack(mus), up, down, axis=-1)
    assert x.shape[1] == 640 * n, (ds, name, x.shape, n)
    return x.reshape(4, n, 640).transpose(1, 0, 2).astype(np.float16)


def build_psg(workers=16):
    from concurrent.futures import ThreadPoolExecutor
    PSG_PART.mkdir(parents=True, exist_ok=True)
    hmc = [f"SN{i:03d}" for i in range(1, 155) if i not in (14, 64, 135)]
    pn = [r.strip("/") for r in _get("challenge-2018/1.0.0/training/RECORDS").decode().split()]
    todo = [("hmc", r) for r in hmc] + [("pn18", r) for r in pn]

    def one(job):
        ds, name = job
        f = PSG_PART / f"{ds}_{name}.npz"
        if not f.exists():
            x = _psg_one(ds, name)
            np.savez(f.with_suffix(".tmp.npz"), X=np.zeros((0, 4, 640), np.float16) if x is None else x)
            os.replace(f.with_suffix(".tmp.npz"), f)
        return job

    with ThreadPoolExecutor(workers) as ex:
        for i, (ds, name) in enumerate(ex.map(one, todo)):
            if i % 50 == 0:
                print(f"[psg] {i + 1}/{len(todo)} {ds} {name}", flush=True)
    X, y, rec, names, dsl = [], [], [], [], []
    for ds, name in todo:
        with np.load(PSG_PART / f"{ds}_{name}.npz") as z:
            x = z["X"]
        if len(x) < 2:
            continue
        n = len(x)
        X.append(x)
        y.append(np.minimum(5.0 * (n - 1 - np.arange(n)), 600.0).astype(np.float32))
        rec.append(np.full(n, len(names), np.int32))
        names.append(name)
        dsl.append(ds)
    X = np.concatenate(X)
    tmp = PSG.with_suffix(".tmp.npz")
    np.savez(tmp, X=X, y=np.concatenate(y), rec=np.concatenate(rec), name=np.array(names), dataset=np.array(dsl))
    os.replace(tmp, PSG)
    print(f"[psg] {PSG} · recordings {len(names)} (hmc {dsl.count('hmc')} · pn18 {dsl.count('pn18')}) · windows {len(X)}", flush=True)


PSG_STAGE = REPO / "data/psg_stage.npz"


def _psg_stage(ds, name, n):
    """One record of psg.npz (n windows, the last one ending at first N2) -> sleep stage of every window (stage at the window centre):
    W, N1 or R, or ? before scoring starts (PhysioNet 2018 is scored from lights-off)."""
    if ds == "hmc":
        rows = [r.split(",") for r in _get(f"hmc-sleep-staging/1.1/recordings/{name}_sleepscoring.txt").decode()
                .splitlines()[1:]]
        ev = [(float(c[2]), c[4].strip().split()[-1]) for c in rows if len(c) > 4 and c[4].strip().startswith("Sleep stage")]
    else:
        import tempfile
        import wfdb
        base = f"challenge-2018/1.0.0/training/{name}/{name}"
        fs = float(_get(base + ".hea").decode().split()[2])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, name + ".arousal").write_bytes(_get(base + ".arousal"))
            an = wfdb.rdann(str(Path(tmp, name)), "arousal")
        ev = [(s / fs, k) for s, k in zip(an.sample, an.aux_note) if k in ("W", "N1", "N2", "N3", "R")]
    t_on = min(t for t, k in ev if k == "N2")
    ts = np.array([t for t, _ in ev])
    k = np.searchsorted(ts, t_on - 5.0 * (n - np.arange(n)) + 2.5, side="right") - 1
    return np.array([ev[j][1] if j >= 0 else "?" for j in k])


def build_psg_stage(workers=16):
    from concurrent.futures import ThreadPoolExecutor
    with np.load(PSG) as z:
        names, dss, n = z["name"], z["dataset"], np.bincount(z["rec"])
    with ThreadPoolExecutor(workers) as ex:
        st = np.concatenate(list(ex.map(_psg_stage, dss, names, n)))
    np.savez(PSG_STAGE, stage=st)
    print(f"[psg] {PSG_STAGE} · windows {len(st)} · " + " · ".join(f"{k} {int((st == k).sum())}" for k in np.unique(st)))


# MUSE_SD: d = load(); w = np.flatnonzero(split(d)[d["rec"]] == "train"); j = np.sort(np.random.default_rng(0).choice(w, 20000, replace=False)); np.median(d["X"][j].std(-1), 0)
MUSE_SD = np.array([10.149, 5.637, 5.2, 10.105])    # median window SD per channel (microvolts) of 20,000 windows of the official training split (seed 0)


def load_psg():
    """X (M,4,640) float16 · y (M,) · rec (M,) recording index · per recording: name, dataset.
    Every channel is multiplied by one factor per dataset, so that its median window SD (20,000 windows, seed 0) equals MUSE_SD
    (AF7 and AF8 of the PSG contain an eye electrode and are 2-5 times larger than in Muse)."""
    with np.load(PSG) as z:
        out = {k: z[k] for k in z.files}
    ds = out["dataset"][out["rec"]]
    rng = np.random.default_rng(0)
    for name in np.unique(out["dataset"]):
        j = np.flatnonzero(ds == name)
        x = out["X"][np.sort(rng.choice(j, min(20000, len(j)), replace=False))].astype(np.float32)
        sd = np.median((x - x.mean(-1, keepdims=True)).std(-1), 0)
        for c in range(4):
            out["X"][j, c] = (out["X"][j, c].astype(np.float32) * (MUSE_SD[c] / sd[c])).astype(np.float16)
        print(f"[psg] {name} channel factors " + " · ".join(f"{MUSE_SD[c] / sd[c]:.3f}" for c in range(4)), flush=True)
    return out


def split(d, fold=-1):
    """'train', 'val' or 'test' for every recording.  fold -1 = official split of the kit, 0-4 = cross-validation, NF (= 5, 'all') = all training.

    Fold k: val = every night of the participants of group k (unseen participants), test = one night of each multi-night participant of
    group k+1 (seen participants, new night), the rest = train.  Participants are dealt into the five groups in turn, after a seeded
    shuffle within each cell (part of the official split x number of nights).
    """
    if fold < 0:
        return d["split"].copy()
    if fold >= NF:                                  # final models: all 540 recordings are training data
        return np.full(len(d["subject"]), "train", dtype="<U5")
    subj, sess, orig = d["subject"], d["session"], d["split"]
    S = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
    src = {s: "val" if (orig[j] == "val").any() else "test" if (orig[j] == "test").any() else "train"
           for s, j in S.items()}
    rng, G, c = np.random.default_rng(SEED), {}, 0
    for o in ("val", "test", "train"):
        for n in range(1, 6):
            cell = sorted(s for s in S if src[s] == o and len(S[s]) == n)
            for i in rng.permutation(len(cell)):
                G[cell[i]] = c % NF
                c += 1
    assert len(G) == len(S)
    rng2 = np.random.default_rng(SEED + 1)
    out = np.full(len(subj), "train", dtype="<U5")
    for s in sorted(S):
        if G[s] == fold:
            out[S[s]] = "val"
        if len(S[s]) >= 2:
            js = sorted(S[s], key=lambda j: sess[j])
            pick = js[int(rng2.integers(len(js)))]
            if G[s] == (fold + 1) % NF:
                out[pick] = "test"
    return out


def score_fold(fold):
    """Split used for the scores at the end of a run: a run with fold 'all' is scored on val and test of the official split (in-sample)."""
    return -1 if fold >= NF else fold


if __name__ == "__main__":
    {"psg": build_psg, "psgstage": build_psg_stage}.get(sys.argv[1] if sys.argv[1:] else "", build)()
