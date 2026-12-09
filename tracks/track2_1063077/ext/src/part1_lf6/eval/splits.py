"""Frozen participant/session splits for local evaluation (no signal data needed).

Protocols
* U  — leave-one-participant-out over the 10 public participants. Fit on 9 participants (all their sessions);
       evaluate every session of the held-out participant as an independent stream (reset per session).
       This is the model-selection protocol.
* S  — multi-session (P04, P10): fit on all other participants plus the target's ses-1; evaluate ses-2 and ses-3 as
       streams. N=2 → descriptive only.
* WARMUP_SUBMISSION — fit on everything except the warm-up test participants (derived {P04, P09}); the ZIP uploaded
       during warm-up is trained on this.
* WARMUP_SPLIT — NeuralBench SklearnSplit simulation (DERIVED until confirmed with neuralbench 0.4.0).

Splits are materialised to ``eval/splits/*.json`` with a content hash by ``python -m eval.splits --build``.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIDS_ROOT = ROOT / "data/raw/proteus_nm000290"
SPLIT_DIR = Path(__file__).resolve().parent / "splits"
INTERFACES = {"AcquisitionBH": "BrainHero", "OnlineRawBH": "BrainHero", "AcquisitionGraz": "Graz", "OnlineRawGraz": "Graz"}
MODES = {"AcquisitionBH": "acquisition", "AcquisitionGraz": "acquisition", "OnlineRawBH": "online", "OnlineRawGraz": "online"}
CUES = ("mi", "sub", "word")


def proteus_inventory(bids_root: Path = BIDS_ROOT) -> list[dict]:
    """One row per cued run: participant, session, task, run, interface, mode, cue counts (from events.tsv)."""
    rows = []
    for edf in sorted(bids_root.glob("sub-*/ses-*/eeg/*_eeg.edf")):
        name = edf.name
        ent = dict(kv.split("-", 1) for kv in name.replace("_eeg.edf", "").split("_"))
        task = ent["task"]
        if task not in INTERFACES:
            continue
        events = edf.with_name(name.replace("_eeg.edf", "_events.tsv"))
        counts = {c: 0 for c in CUES}
        with events.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["trial_type"] in counts:
                    counts[r["trial_type"]] += 1
        rows.append(dict(participant=ent["sub"], session=ent["ses"], task=task, run=int(ent["run"]), interface=INTERFACES[task],
                         mode=MODES[task], n_mi=counts["mi"], n_sub=counts["sub"], n_word=counts["word"], edf=str(edf.relative_to(ROOT))))
    rows.sort(key=lambda r: (r["participant"], r["session"], r["run"]))
    return rows


def participants_sessions(inv):
    out = {}
    for r in inv:
        out.setdefault(r["participant"], set()).add(r["session"])
    return {p: sorted(s) for p, s in sorted(out.items())}


def warmup_split(participants):
    """Simulate neuralset SklearnSplit(split_by=subject, 0.2/0.2, random_state 33) on sorted participant order."""
    from sklearn.model_selection import train_test_split
    idx = list(range(len(participants)))
    train_val, test = train_test_split(idx, test_size=0.2, random_state=33, shuffle=True)
    train, val = train_test_split(train_val, test_size=0.2 / (1 - 0.2), random_state=33, shuffle=True)
    P = list(participants)
    return dict(status="DERIVED_SIMULATED_SKLEARNSPLIT", train=sorted(P[i] for i in train), val=sorted(P[i] for i in val),
                test=sorted(P[i] for i in test), basis="neuralset 0.4.0 SklearnSplit over subjects sorted by neuralfetch iter_timelines")


def build_splits(inv):
    ps = participants_sessions(inv)
    participants = list(ps)
    streams = lambda plist: [dict(participant=p, session=s) for p in plist for s in ps[p]]
    U = [dict(fold=f"U_{p}", protocol="U", fit=streams([q for q in participants if q != p]), eval=streams([p])) for p in participants]
    S = [dict(fold=f"S_{p}", protocol="S", fit=streams([q for q in participants if q != p]) + [dict(participant=p, session=ps[p][0])],
              eval=[dict(participant=p, session=s) for s in ps[p][1:]]) for p in participants if len(ps[p]) > 1]
    wu = warmup_split(participants)
    W = dict(fold="WARMUP_SUBMISSION", protocol="WARMUP_SUBMISSION", fit=streams([p for p in participants if p not in wu["test"]]),
             eval=streams(wu["test"]), note="eval streams = public warm-up test participants; scores indicative only, never for selection")
    return dict(U=U, S=S, WARMUP_SUBMISSION=W, WARMUP_SPLIT=wu, participants=ps,
                inventory=[{k: v for k, v in r.items()} for r in inv])


def check_disjoint(fold):
    fit = {(r["participant"], r["session"]) for r in fold["fit"]}
    ev = {(r["participant"], r["session"]) for r in fold["eval"]}
    if fit & ev:
        raise ValueError(f"{fold['fold']}: fit/eval share sessions {sorted(fit & ev)}")
    if fold["protocol"] == "U":
        if {p for p, _ in fit} & {p for p, _ in ev}:
            raise ValueError(f"{fold['fold']}: participant leakage in U fold")
    if fold["protocol"] == "S":
        target = {p for p, _ in ev}
        for p, s in fit:
            if p in target and any(s >= es for q, es in ev if q == p):
                raise ValueError(f"{fold['fold']}: fit session {s} is not earlier than an eval session")
    return True


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_splits(out_dir: Path = SPLIT_DIR):
    inv = proteus_inventory()
    splits = build_splits(inv)
    for fold in splits["U"] + splits["S"] + [splits["WARMUP_SUBMISSION"]]:
        check_disjoint(fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(protocol_version="2026-10-14.1", source="data/raw/proteus_nm000290 (NEMAR nm000290 v1.0.0)", **splits)
    payload["sha256"] = digest({k: v for k, v in payload.items()})
    (out_dir / "proteus_splits.json").write_text(json.dumps(payload, indent=1))
    return payload


def load_splits(path: Path = SPLIT_DIR / "proteus_splits.json"):
    payload = json.loads(path.read_text())
    expected = payload.pop("sha256")
    if digest(payload) != expected:
        raise ValueError("eval/splits/proteus_splits.json content hash mismatch — protocol file was modified")
    payload["sha256"] = expected
    return payload


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        p = write_splits()
        print("wrote", SPLIT_DIR / "proteus_splits.json", p["sha256"])
    p = load_splits()
    print("participants:", p["participants"])
    print("U folds:", len(p["U"]), "S folds:", [f["fold"] for f in p["S"]])
    print("warm-up split:", p["WARMUP_SPLIT"])
    print("sha256:", p["sha256"])
