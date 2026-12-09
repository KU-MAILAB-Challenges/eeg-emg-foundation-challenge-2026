

# ------------------------------------------------------------------------------------------------ package loader (appended to the shipped lcm_rh2.py by
# scripts/build_d1_packages.py; source src/track2_lcm/pkg_lcm_rh2_wrap.py)
import json as _json, types as _types
from pathlib import Path as _Path

_RH_LOG = None                                                                # check harness only: set to [] to record (p, q, L, active) per window
_RH_ERR = [0]                                                                 # number of windows on which the head failed (uniform output instead)


def _safe(cls):
    """the head operator with (1) a history cap: before a window is added, the oldest window is dropped once the head holds `cap` windows (kw cap,
    lcm_rh2_config.json; 240 = above every public session length, so it changes nothing there and only bounds the refit cost of long sessions);
    (2) a guarded step(): an exception inside it drops this window from the head's history and keeps the previous model (the window's ensemble step
    continues); never raises. Installed once per class by wrap()."""
    if getattr(cls, "_lcm_safe", False): return cls
    st0 = cls.step

    def step(self, S):
        try:
            cap = int(self.kw.get("cap", 0) or 0)
            if cap and not self.latched and self.cur is not None and len(self.L) >= cap:
                del self.C[0], self.F[0], self.L[0]
            st0(self, S)
        except Exception:                                                     # noqa: BLE001
            _RH_ERR[0] += 1; self.cur = None
    cls.step = step; cls._lcm_safe = True; return cls


def _front_step(self, P, Z):
    """lcm_lf._LFFront.step + the head: P of jm's members -> + LF6 / path-signature members (self.s._lf()) -> + the head's posterior for this window
    (formed before the adapter step, from windows < t) -> jm's adapter (with the head operator after the personal head)."""
    m = self.s; x = m._x; Pb = np.concatenate([np.asarray(P, dtype=np.float64), m._lf()], 0); rh = self.rh; routed = False
    try:
        xn = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        if "ident" in Z:
            q = np.asarray(Z["ident"], np.float64); routed = bool(q[:self.n_subj].max() >= rh.hi)   # tta_ops_ra.route; the window index (>= T0) is checked in pre()
        p = np.asarray(rh.pre(xn, Pb[rh.ids], routed), np.float64); assert p.shape == (3,) and np.isfinite(p).all()
    except Exception:                                                         # noqa: BLE001  (never break the submission: uniform for this window)
        _RH_ERR[0] += 1; rh.active = False; rh.cur = None; rh.q = None; rh.p = np.full(3, 1 / 3); p = rh.p
    E = self.ad.step(np.concatenate([Pb, p[None]], 0), Z)
    if _RH_LOG is not None:
        _RH_LOG.append(dict(p=p.copy(), q=None if rh.q is None else rh.q.copy(), L=rh.lastL.copy() if rh.active else None, active=bool(rh.active), routed=routed,
                            ms=1000 * rh.tt[-1] if rh.active and rh.tt else 0.0, nfit=rh.nfit, Pxc=np.asarray(Pb[rh.ids], np.float64).copy()))
    return E


def wrap(m, d, meta):
    """m = lcm_sg.wrap(lcm_lf.wrap(...)) (LFVote with LF6 + path-signature members). Appends the head as ONE vote-only member (kind "lf", vote from
    lcm_rh2_config.json) and rebuilds jm's adapter from its own operator list with the head operator right after the personal-head operator.
    vote 0 -> weight 0 (the head still runs; its posterior has no influence)."""
    import lcm_lf, tta_core as T
    cfg = _json.loads((_Path(d) / "lcm_rh2_config.json").read_text())
    if not cfg.get("enabled", True): return m
    assert isinstance(m, lcm_lf.LFVote), type(m)
    _safe(register(T)); fs = m.fs; info = dict(fs.info)
    info["w"] = np.concatenate([np.asarray(info["w"], dtype=np.float64), [float(cfg["vote"])]])
    info["mask"] = np.concatenate([np.asarray(info["mask"], dtype=bool), np.zeros(1, bool)])
    info["kinds"] = np.concatenate([np.asarray(info["kinds"]).astype(str), np.array(["lf"])])
    front = fs.adapter
    while not isinstance(front, lcm_lf._LFFront): front = front.ad
    ad = front.ad; assert isinstance(ad, T.Adapter) and all(T.OPS[type(o).__name__] is type(o) for o in ad.ops), type(ad)
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]; em = [kw for n, kw in spec if n == "ExpertMix"]
    T0 = int(em[0].get("T0", 10)) if em else int(cfg.get("T0", 10)); hi = float(em[0].get("hi", 0.5)) if em else float(cfg.get("hi", 0.5))
    kw = dict(maps=str(_Path(d) / cfg["maps"]), slot=len(info["w"]) - 1, every=int(cfg["every"]), warm=int(cfg["warm"]), d=int(cfg["d"]), T0=T0, hi=hi, cap=int(cfg.get("cap", 0) or 0))
    try:                                                                      # everything that can fail is built BEFORE the model is changed
        new_ad = T.Adapter(info, insert_after_phead(spec, kw)); rh = [o for o in new_ad.ops if isinstance(o, RH2Mixin)][0]
        n_subj = len(info.get("ident_subj") or []) or len(getattr(getattr(fs, "st", None), "subjects", []))
    except Exception as err:                                                  # noqa: BLE001  (never break the submission: the model without the head)
        import warnings; warnings.warn(f"lcm_rh2: head not installed ({err!r})"); return m
    front.ad = new_ad; fs.info = info; front.rh = rh; front.n_subj = n_subj
    front.step = _types.MethodType(_front_step, front); m.rh2_vote = float(cfg["vote"])
    m.reset_state(); return m
