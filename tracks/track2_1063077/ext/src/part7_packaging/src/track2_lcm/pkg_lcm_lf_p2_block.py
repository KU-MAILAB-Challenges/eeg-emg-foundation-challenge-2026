


# ------------------------------------------------------------------------------------------------ P2 package additions (scripts/build_f2n_p2_package.py)
# (1) the relabel pipeline's personal-head operator is lcm_rlg_gpu.PHead2G (GPU form of xt3_ops.PHead2, same arithmetic, CPU fallback) when the
#     load-time self-test passes on the stream's CUDA device and config key relabel_gpu is true; otherwise jm's PHead2 exactly as in the F2n package;
# (2) config relabel_rounds (default 3 = F2n);  (3) config bundle_vote_factor (default 1.0 = F2n): multiplies the vote of the member groups E1, SP,
#     A1, C1 (member indices in config bundle_idx, checked against final_members.pt names at build time);  (4) config seed (default false). seed true
#     needs a seed-built member / route file and jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py steps 1-3) — TODO, not built here;
#     the gate below already accepts jm's seeded personal head PHeadR (its routing keywords are dropped for the relabel pipeline, as P-G1a).
_P2_KEYS = ("relabel_gpu", "relabel_rounds", "bundle_vote_factor", "bundle_idx", "seed")


def use_relabel_gate(model, cfg):
    import tta_core as T, xt3_ops  # noqa: F401  (xt3_ops: jm's file, registers PHead2)
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr = fs, "adapter"; ad = fs.adapter
    while not isinstance(ad, T.Adapter): holder, attr, ad = ad, "ad", ad.ad
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]
    assert [n for n, _ in spec] in (["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], ["T3A", "CProto", "PHeadR", "Ens", "SoftPrior", "ExpertMix"]), spec
    if bool(cfg.get("seed", False)) != (spec[2][0] == "PHeadR"):
        raise ValueError("lcm_lf_config seed = %s but the member pipeline has %s: a seed package needs the seed-built final_members.pt / final_route.pt and "
                         "jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py)" % (cfg.get("seed", False), spec[2][0]))
    rl = [(n, dict(kw)) for n, kw in spec]; rl[1][1]["lam"] = float(cfg["relabel"]["cproto_lam"])
    ph = {a: b for a, b in rl[2][1].items() if a not in ("T0", "hi", "c_seed", "every_seed", "vote", "stagger")}   # PHeadR -> the p1a PHead settings
    rounds = int(cfg.get("relabel_rounds", cfg["relabel"].get("rounds", 3)))
    gpu = bool(cfg.get("relabel_gpu", True))
    if gpu:
        import lcm_rlg_gpu as G
        gpu = G.enable(getattr(fs, "dev", "cpu"))
    rl[2] = ("PHead2G", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds), "gdev": str(fs.dev)}) if gpu else \
            ("PHead2", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds)})
    em = dict(spec[5][1]); info = ad.ops[0].info
    setattr(holder, attr, _GateAdapter(ad, T.Adapter(info, rl), em["T0"], em["hi"], cfg["relabel_gate"]))
    print("[lcm] relabel gate: %s (operator %s, beta %s, rounds %d, CProto lam %s; T0 %s, hi %s)" % (cfg["relabel_gate"], rl[2][0], cfg["relabel"]["beta"], rounds,
          cfg["relabel"]["cproto_lam"], em["T0"], em["hi"]), file=sys.stderr, flush=True)
    fs.reset_state(); return model


def _bundle_votes(m, cfg):
    """multiply the vote of the member groups in cfg["bundle_idx"] (E1, SP, A1, C1) by cfg["bundle_vote_factor"], in place in the weight vector that every
    adapter operator reads (info["w"] of the LF-extended stream; jm's main and relabel pipelines share it); factor 1.0 = no change."""
    f = float(cfg.get("bundle_vote_factor", 1.0))
    if f == 1.0: return m
    fs = m.fs if isinstance(m, LFVote) else m; w = fs.info["w"]; idx = sorted({int(i) for v in cfg["bundle_idx"].values() for i in v})
    w[idx] *= f; m.reset_state()
    print("[lcm] bundle vote factor %s on %d members (%s)" % (f, len(idx), ", ".join(sorted(cfg["bundle_idx"]))), file=sys.stderr, flush=True)
    return m


_wrap_rlg = wrap


def wrap(fs, d, meta):
    m = _wrap_rlg(fs, d, meta); cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    return _bundle_votes(m, cfg)
