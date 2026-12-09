"""lcm relabel gate on the FULL member table (shipped as `lcm_gate.py` by scripts/build_gate_packages.py; user item 3a, 11/19).

jm's relabel gate (lcm_lf.py `use_relabel_gate`, F2n / P2) is installed inside lcm_lf.wrap, BEFORE the path-signature members (lcm_sg.wrap) and the
RawHead v2 member (lcm_rh2.wrap) are added; both of those wraps need a plain tta_core.Adapter under lcm_lf._LFFront, so the gate could not be combined with
them. This loader installs the SAME gate (lcm_lf._GateAdapter, same rule, same relabel pipeline settings) AFTER lcm_rh2.wrap, on the finished member
table, so both pipelines see every member (jm's, LF6, G, the head's posterior):
  base pipeline  = the decision adapter as built by lcm_rh2.wrap WITHOUT the head operator (jm's pipeline: T3A, CProto, PHead[R], Ens, SoftPrior, ExpertMix);
  relabel pipeline = jm's relabel pipeline of use_relabel_gate (CProto lam = relabel.cproto_lam; PHead -> PHead2 / PHead2G with relabel beta / rounds; PHeadR
                   -> the same p1a PHead settings) WITH the head operator right after PHead2 — the head learns from the relabel pipeline's consensus, as in the
                   scored replay (scripts/s2_run.py replay_unrouted_rlg: the head inserted after PHead2 on never-identified sessions);
  gate (lcm_lf._GateAdapter, mode "unrouted"): both pipelines see every window until jm's identity routing first fires (window >= T0, posterior >= hi);
                   output = base before T0, relabel pipeline from T0 on; from the first routed window on only the base pipeline (the head is then latched).
The head's posterior for a window is still formed by lcm_rh2's front step (before the adapter step); the front's head operator is the one in the relabel
pipeline. Config lcm_gate_config.json {enabled, relabel_gate: "unrouted", relabel: {beta, rounds, cproto_lam}, relabel_gpu, relabel_every (optional: cheap relabel,
PHead2 refit every N windows)}; enabled false -> unchanged model.
WinPrior2 (lcm_lf.apply_winprior2) must be applied AFTER this loader (it wraps the gate, as in the Y packages)."""
import json, sys
from pathlib import Path


def apply(m, d, meta):
    cfg = json.loads((Path(d) / "lcm_gate_config.json").read_text())
    if not cfg.get("enabled", False): return m
    import lcm_lf, tta_core as T, xt3_ops  # noqa: F401  (xt3_ops: jm's file, registers PHead2)
    assert isinstance(m, lcm_lf.LFVote), type(m)
    fs = m.fs; front = fs.adapter
    while not isinstance(front, lcm_lf._LFFront): front = front.ad
    ad = front.ad; assert isinstance(ad, T.Adapter), type(ad)
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]; names = [n for n, _ in spec]
    assert [n for n in names if n != "LcmRH2"] in (["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], ["T3A", "CProto", "PHeadR", "Ens", "SoftPrior", "ExpertMix"]), names
    has_head = "LcmRH2" in names
    base_spec = [(n, kw) for n, kw in spec if n != "LcmRH2"]
    rl = [(n, dict(kw)) for n, kw in spec]; ic = names.index("CProto"); ip = [i for i, n in enumerate(names) if n in ("PHead", "PHeadR")][0]
    rl[ic][1]["lam"] = float(cfg["relabel"]["cproto_lam"])
    ph = {a: b for a, b in rl[ip][1].items() if a not in ("T0", "hi", "c_seed", "every_seed", "vote", "stagger")}   # PHeadR -> the p1a PHead settings (as use_relabel_gate)
    rounds = int(cfg["relabel"].get("rounds", 3)); gpu = bool(cfg.get("relabel_gpu", True))
    if cfg.get("relabel_every"): ph["every"] = int(cfg["relabel_every"])        # cheap relabel: PHead2 refit every N windows (absent = the personal head's own interval)
    if gpu:
        import lcm_rlg_gpu as G
        gpu = G.enable(getattr(fs, "dev", "cpu"))
    rl[ip] = ("PHead2G", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds), "gdev": str(fs.dev)}) if gpu else \
             ("PHead2", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds)})
    em = [kw for n, kw in spec if n == "ExpertMix"][0]; info = ad.ops[0].info
    base = T.Adapter(info, base_spec); rlad = T.Adapter(info, rl)
    gate = lcm_lf._GateAdapter(base, rlad, em["T0"], em["hi"], cfg.get("relabel_gate", "unrouted"))
    front.ad = gate
    if has_head:
        rh = [o for o in rlad.ops if type(o).__name__ == "LcmRH2"]; assert len(rh) == 1; front.rh = rh[0]
    print("[lcm] relabel gate on the full member table: %s (operator %s, beta %s, rounds %d, CProto lam %s; T0 %s, hi %s; head in the relabel pipeline: %s)"
          % (cfg.get("relabel_gate", "unrouted"), rl[ip][0], cfg["relabel"]["beta"], rounds, cfg["relabel"]["cproto_lam"], em["T0"], em["hi"], has_head), file=sys.stderr, flush=True)
    m.reset_state(); return m
