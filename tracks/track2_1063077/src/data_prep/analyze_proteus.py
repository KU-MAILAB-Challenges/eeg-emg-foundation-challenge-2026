"""PROTEUS (NEMAR nm000290 v1.0.0) dataset analysis.
Part 1 reads the raw BIDS events; part 2 reads the exact model-facing windows of
NeuralBench 0.4.0 eeg/_motor_imagery_stream (41 ch, 120 Hz, uV, cue+1..+5 s) with
the official subject split (SklearnSplit by subject, 60/20/20, random_state 33)."""
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]); OUT = ROOT / "results" / "analysis"; OUT.mkdir(parents=True, exist_ok=True)
BIDS = ROOT / "data/Dreyer2026Proteus/download/nm000290"
CLS = {"mi": 0, "sub": 1, "word": 2}
IFACE = {"AcquisitionBH": "BrainHero", "OnlineRawBH": "BrainHero", "AcquisitionGraz": "Graz", "OnlineRawGraz": "Graz"}
MODE = {"AcquisitionBH": "acq", "AcquisitionGraz": "acq", "OnlineRawBH": "online", "OnlineRawGraz": "online"}

# ---------- Part 1: BIDS inventory ----------
rows, trials = [], []
for ev in sorted(BIDS.glob("sub-*/ses-*/eeg/*_events.tsv")):
    m = re.match(r"sub-(P\d+)_ses-(\d+)_task-(\w+)_run-(\d+)_events.tsv", ev.name)
    sub, ses, task, run = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    e = pd.read_csv(ev, sep="\t")
    js = json.loads(Path(str(ev).replace("_events.tsv", "_eeg.json")).read_text())
    ch = pd.read_csv(str(ev).replace("_events.tsv", "_channels.tsv"), sep="\t")
    cues = e[e.trial_type.isin(CLS)].copy()
    rows.append(dict(subject=sub, session=ses, task=task, run=run, dur_s=js.get("RecordingDuration"),
                     n_cues=len(cues), **{f"n_{k}": int((cues.trial_type == k).sum()) for k in CLS},
                     n_bad_ch=int((ch.status != "good").sum()), n_ch=len(ch)))
    fb = e[e.trial_type == "start_feedback"].onset.to_numpy(); et = e[e.trial_type == "end_trial"].onset.to_numpy()
    for i, r in enumerate(cues.itertuples()):
        nxt_fb = fb[fb >= r.onset]; nxt_et = et[et >= r.onset]
        trials.append(dict(subject=sub, session=ses, task=task, run=run, onset=r.onset, cls=r.trial_type,
                           cue_to_feedback=(nxt_fb[0] - r.onset) if len(nxt_fb) else np.nan,
                           cue_to_end=(nxt_et[0] - r.onset) if len(nxt_et) else np.nan))
runs = pd.DataFrame(rows); tr = pd.DataFrame(trials)
tr["iti"] = tr.groupby(["subject", "session", "run"]).onset.diff()
runs.to_csv(OUT / "bids_runs.csv", index=False); tr.to_csv(OUT / "bids_trials.csv", index=False)
cued = runs[runs.task.isin(IFACE)].copy(); cued["iface"] = cued.task.map(IFACE); cued["mode"] = cued.task.map(MODE)
rep = {}
rep["n_subjects"] = runs.subject.nunique(); rep["n_sessions"] = runs.groupby(["subject", "session"]).ngroups
rep["n_runs"] = len(runs); rep["n_cued_runs"] = len(cued); rep["n_cues"] = int(cued.n_cues.sum())
rep["cues_per_class"] = {k: int(cued[f"n_{k}"].sum()) for k in CLS}
rep["cues_per_iface"] = cued.groupby("iface").n_cues.sum().to_dict()
rep["cues_per_mode"] = cued.groupby("mode").n_cues.sum().to_dict()
rep["cues_per_task_run_typical"] = cued.groupby("task").n_cues.agg(["min", "median", "max"]).to_dict("index")
rep["short_runs"] = cued[cued.n_cues < cued.groupby("task").n_cues.transform("median")][["subject", "session", "task", "run", "n_cues", "n_mi", "n_sub", "n_word"]].to_dict("records")
rep["bad_channels_total"] = int(runs.n_bad_ch.sum())
rep["timing_s"] = {c: tr[c].describe()[["mean", "std", "min", "max"]].round(3).to_dict() for c in ["cue_to_feedback", "cue_to_end", "iti"]}
per_ss = cued.groupby(["subject", "session"]).agg(cued_runs=("run", "count"), cues=("n_cues", "sum"), mi=("n_mi", "sum"), sub=("n_sub", "sum"), word=("n_word", "sum")).reset_index()
per_ss.to_csv(OUT / "per_subject_session.csv", index=False)
rep["per_subject_session"] = per_ss.to_dict("records")
# within-run class sequence: max run of identical consecutive classes (block structure?)
def maxrun(s):
    b, m, c = None, 0, 0
    for x in s:
        c = c + 1 if x == b else 1; b = x; m = max(m, c)
    return m
rep["max_consecutive_same_class_per_run"] = tr.groupby(["subject", "session", "run"]).cls.apply(maxrun).describe().round(2).to_dict()

# ---------- Part 2: model-facing windows ----------
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.data import Data
c = build_experiment_configs("eeg", "_motor_imagery_stream", model="eegnet")[0]
d = dict(c["data"]); d["num_workers"] = 0; d["persistent_workers"] = False
L = Data(**d).prepare()
Xs, metas = [], []
for split in ["train", "val", "test"]:
    ds = L[split].dataset
    for i, seg in enumerate(ds.segments):
        b = ds[i].data
        x = np.asarray(b["neuro"], dtype=np.float32).reshape(-1, *np.asarray(b["neuro"]).shape[-2:])[0]
        y = int(np.asarray(b["target"]).reshape(-1, 3)[0].argmax())
        t = dict(kv.split("=") for kv in seg.timeline.split(":", 1)[1].split(","))
        Xs.append(x); metas.append(dict(split=split, subject=t["subject"], session=int(t["session"]), task=t["task"], run=int(t["run"]), start=seg.start, y=y))
X = np.stack(Xs); M = pd.DataFrame(metas); M["iface"] = M.task.map(IFACE); M["mode"] = M.task.map(MODE)
ch_names = [n for n, _ in sorted(L["test"].dataset.extractors["neuro"]._channels.items(), key=lambda kv: kv[1])]
np.save(OUT / "windows_X.npy", X); M.to_csv(OUT / "windows_meta.csv", index=False)
(OUT / "ch_names.json").write_text(json.dumps(ch_names))
rep["model_input_shape"] = list(X.shape)
rep["split_subjects"] = M.groupby("split").subject.unique().apply(sorted).to_dict()
rep["split_windows"] = M.groupby(["split", "y"]).size().unstack().to_dict("index")
rep["split_sessions"] = M.groupby("split").apply(lambda g: g.groupby(["subject", "session"]).ngroups).to_dict()
# amplitude statistics on the exact input (uV)
sd = X.std(-1); mu = X.mean(-1)
M["win_med_ch_std"] = np.median(sd, 1); M["win_med_abs_mean"] = np.median(np.abs(mu), 1); M["win_max_abs"] = np.abs(X).max((1, 2))
amp = M.groupby(["subject", "session"]).agg(med_ch_std_uV=("win_med_ch_std", "median"), med_abs_mean_uV=("win_med_abs_mean", "median"),
                                             p99_max_abs_uV=("win_max_abs", lambda v: np.percentile(v, 99)), n=("y", "size")).round(2).reset_index()
amp.to_csv(OUT / "amplitude_per_session.csv", index=False); rep["amplitude_per_session"] = amp.to_dict("records")
rep["amplitude_ratio_max_over_min_session_std"] = float(amp.med_ch_std_uV.max() / amp.med_ch_std_uV.min())
rep["windows_over_100uV_frac"] = float((M.win_max_abs > 100).mean()); rep["windows_over_500uV_frac"] = float((M.win_max_abs > 500).mean())
(OUT / "analysis_report.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str)[:6000])
