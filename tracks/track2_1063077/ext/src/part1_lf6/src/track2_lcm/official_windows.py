"""Build the official Track 02 windows for every public PROTEUS session with NeuralBench 0.4.0 itself.

Runs the exact `eeg/_motor_imagery_stream` task config (notch 50/60, band-pass 0.1-75 Hz, resample 120 Hz, V->uV,
window 1-5 s after cue, one-hot code mi/sub/word -> 0/1/2) through `neuralbench.data.Data`, the same entry point the
competition adapter (`benchmark_utils/nb_task.py`) uses, and writes one NPZ per participant x session under
`data/windows/official_v1/`. The NeuralBench subject split (train/val/test) is recorded to confirm the warm-up split.

Nothing here is a model input beyond the signal: participant/session/run identities travel in metadata only.
"""
from __future__ import annotations
import argparse, json, os, platform, time
from pathlib import Path
import numpy as np
from .contracts import ROOT, sha256
from .atomic import atomic_json

DATA_DIR = ROOT / "data/neuralbench"
RAW = ROOT / "data/raw/proteus_nm000290"
OUT = ROOT / "data/windows/official_v1"
TASK = ("eeg", "_motor_imagery_stream")
INTERFACES = {"AcquisitionBH": "BrainHero", "OnlineRawBH": "BrainHero", "AcquisitionGraz": "Graz", "OnlineRawGraz": "Graz"}


def link_raw(data_dir: Path = DATA_DIR):
    """Expose the local BIDS copy where neuralfetch expects it: <data_dir>/Dreyer2026Proteus/download/nm000290."""
    study = data_dir / "Dreyer2026Proteus" / "download"
    study.mkdir(parents=True, exist_ok=True)
    link = study / "nm000290"
    if not link.exists():
        link.symlink_to(os.path.relpath(RAW, study))
    if not (link / "participants.tsv").exists():
        raise FileNotFoundError(f"{link} does not point at the PROTEUS BIDS root")
    return link


def task_config(data_dir: Path = DATA_DIR, cpus: int = 4, start: float | None = None):
    from neuralbench.experiment_config import merge_task_config
    cfg = merge_task_config(*TASK, None)["data"]
    if start is not None:
        cfg["start"] = float(start)   # R7 cropped training: same pipeline, window starting `start` s after the cue (official = 1.0)
    cfg.update({
        "study.source.path": str(data_dir),
        "study.source.infra.folder": str(data_dir / "cache"),
        "neuro.infra.cluster": None, "neuro.infra.folder": str(data_dir / "cache"), "neuro.infra.permissions": None,
        "neuro.infra.cpus_per_task": cpus,
        "batch_size": 64, "num_workers": 0, "pin_memory": False, "persistent_workers": False,
    })
    return cfg


def build(out: Path = OUT, cpus: int = 4, start: float | None = None, version: str = "official_v1"):
    import neuralbench, neuralset, neuralfetch, torch
    link_raw()
    from neuralbench.data import Data
    cfg = task_config(cpus=cpus, start=start)
    t0 = time.time()
    loaders = Data(**cfg).prepare()
    print(f"prepared loaders in {time.time() - t0:.0f}s: " + ", ".join(f"{k}={len(v.dataset)}" for k, v in loaders.items()), flush=True)
    sessions = {}
    channel_names = None
    split_of = {}
    first_trigger_keys = None
    for split, loader in loaders.items():
        ds = loader.dataset
        chans = getattr(ds.extractors["neuro"], "_channels", None)
        names = [n for n, _ in sorted(chans.items(), key=lambda kv: kv[1])] if chans else None
        if channel_names is None:
            channel_names = names
        elif names != channel_names:
            raise ValueError("channel order differs between splits")
        for i, seg in enumerate(ds.segments):
            trig = seg.trigger.to_dict()
            if first_trigger_keys is None:
                first_trigger_keys = sorted(map(str, trig))
                print("trigger fields:", first_trigger_keys, flush=True)
            data = ds[i].data
            X = np.asarray(data["neuro"], dtype=np.float32)
            X = X.reshape(X.shape[-2], X.shape[-1])
            target = np.asarray(data["target"]).reshape(-1)
            y = int(np.argmax(target))
            if int(trig["code"]) != y:
                raise ValueError(f"target one-hot {target} disagrees with trigger code {trig['code']}")
            key = (str(trig["subject"]).split("/")[-1], str(trig["session"]).split("/")[-1])  # fields are study-prefixed
            split_of.setdefault(key[0], split)
            if split_of[key[0]] != split:
                raise ValueError("a subject appears in two splits")
            s = sessions.setdefault(key, dict(X=[], y=[], onset=[], run=[], task=[], window_start=[]))
            s["X"].append(X); s["y"].append(y); s["onset"].append(float(trig["start"])); s["run"].append(int(trig["run"]))
            s["task"].append(str(trig["task"])); s["window_start"].append(float(seg.start))
            if (i + 1) % 200 == 0:
                print(f"  {split}: {i + 1}/{len(ds.segments)} windows", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for (participant, session), s in sorted(sessions.items()):
        order = np.lexsort((np.asarray(s["window_start"]), np.asarray(s["run"])))
        X = np.stack(s["X"])[order]
        payload = dict(X=X, y=np.asarray(s["y"], dtype=np.int64)[order], onset=np.asarray(s["onset"])[order],
                       window_start=np.asarray(s["window_start"])[order], run=np.asarray(s["run"], dtype=np.int64)[order],
                       task=np.asarray(s["task"])[order], interface=np.asarray([INTERFACES[t] for t in s["task"]])[order],
                       participant=participant, session=session, channel_names=np.asarray(channel_names), sfreq=120.0)
        path = out / f"sub-{participant}_ses-{session}.npz"
        np.savez_compressed(path, **payload)
        files.append(dict(file=path.name, participant=participant, session=session, n_windows=int(len(X)), shape=list(X.shape),
                          runs=sorted(set(map(int, s["run"]))), n_per_class=[int((payload["y"] == k).sum()) for k in range(3)],
                          nb_split=split_of[participant], sha256=sha256(path)))
        print("wrote", path.name, X.shape, flush=True)
    summary = {k: str(cfg.get(k)) for k in ("neuro.frequency", "neuro.filter", "neuro.notch_filter", "neuro.scale_factor", "neuro.scaler", "neuro.clamp", "start", "duration", "stream_by", "test_batch_size")}
    manifest = dict(
        version=version, built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), task="/".join(TASK),
        neuralbench=neuralbench.__version__ if hasattr(neuralbench, "__version__") else "0.4.0",
        versions={m.__name__: getattr(m, "__version__", "n/a") for m in (neuralbench, neuralset, neuralfetch, torch)},
        python=platform.python_version(), config=summary, channel_names=channel_names, n_channels=len(channel_names or []),
        nb_subject_split={k: v for k, v in sorted(split_of.items())}, trigger_fields=first_trigger_keys, files=files,
        raw_root=str(RAW.relative_to(ROOT)), total_windows=int(sum(f["n_windows"] for f in files)),
    )
    atomic_json(out / "manifest.json", manifest)
    print("MANIFEST", json.dumps({k: manifest[k] for k in ("total_windows", "nb_subject_split", "n_channels", "config")}), flush=True)
    return manifest


def load_session(participant: str, session: str, out: Path = OUT) -> dict:
    with np.load(out / f"sub-{participant}_ses-{session}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_manifest(out: Path = OUT) -> dict:
    return json.loads((out / "manifest.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    ap.add_argument("--start", type=float, default=None, help="window start after the cue in s (official 1.0); writes data/windows/official_s<start>_v1")
    a = ap.parse_args()
    if a.build and a.start is not None:
        tag = f"official_s{a.start:g}_v1".replace(".", "p")
        build(out=ROOT / "data/windows" / tag, cpus=a.cpus, start=a.start, version=tag)
    elif a.build:
        build(cpus=a.cpus)
    else:
        print(json.dumps({k: v for k, v in load_manifest().items() if k != "files"}, indent=1))
