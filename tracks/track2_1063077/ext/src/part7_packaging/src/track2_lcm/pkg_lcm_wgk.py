"""lcm 원기옥 1 additions (shipped as `lcm_wgk.py` by scripts/build_wgk_package.py; user plan 11/19 ~19:30, main decisions 19:4x). Every piece has its own
switch in lcm_wgk_config.json; with every switch off the model is exactly the source package (Ya + rh2).
  sgw43      one extra vote-only member (kind "lf") = the posterior of the path-signature member "sg-w-x-4-3-t.ea.lr" of lcm_sg (no extra compute: the
             member is already computed for the G group), total vote `vote` (0.125); appended right after the G members, before the RawHead v2 member.
             Call add_sgw43(m, d, meta) between lcm_sg.wrap and lcm_rh2.wrap.
  pmo        jm's personal bundle-M classifiers (pm_mix.py and final_pm.pt, jm's files, shipped UNCHANGED): on every window the identity routes
             (position >= T0, identification posterior >= hi) the final posterior (after WinPrior2) becomes (1 - w) E + w * mean of the routed
             participant's 8 personal classifiers; w from the config (final_pm.pt carries 0.2). Call apply_pmo(m, d, meta) LAST.
  d3         routed-PHead warm 40 (C3 D3 ii): NOT included — undefined with the seeded personal head PHeadR (main 11/19 19:4x); the switch must stay off.
LF6 vote and the RawHead v2 refit interval are the existing configs (lcm_lf_config.json w_lf, lcm_rh2_config.json every)."""
import json, types
from pathlib import Path
import numpy as np

SGW43 = "sg-w-x-4-3-t.ea.lr"
_PM = {}                                                                       # check harness: the shared PMo state of the loaded model (n_mix, stale, w)


def _cfg(d): return json.loads((Path(d) / "lcm_wgk_config.json").read_text())


def _lf_wgk(self):
    """lcm_sg._lf_sg (LF6 + G posteriors of the window) + the sgw43 member (= the G member SGW43 of the same window)."""
    import lcm_sg
    P = lcm_sg._lf_sg(self); i = self.wgk_sg_row; return np.concatenate([P, P[i:i + 1]], 0)


def add_sgw43(m, d, meta):
    c = _cfg(d).get("sgw43", {})
    assert not _cfg(d).get("d3", {}).get("enabled", False), "D3 (routed PHead warm 40) is undefined with the seeded personal head and is not included"
    if not c.get("enabled", False): return m
    import lcm_lf, lcm_sg, tta_core as T
    assert isinstance(m, lcm_lf.LFVote) and hasattr(m, "sg"), "add_sgw43 needs lcm_sg.wrap first"
    names = [e["name"] for e in m.sg.cfg["members"]]; j = names.index(SGW43); n_lf = len(m.members0)
    fs = m.fs; info = dict(fs.info)
    info["w"] = np.concatenate([np.asarray(info["w"], dtype=np.float64), [float(c["vote"])]])
    info["mask"] = np.concatenate([np.asarray(info["mask"], dtype=bool), np.zeros(1, bool)])
    info["kinds"] = np.concatenate([np.asarray(info["kinds"]).astype(str), np.array(["lf"])])
    front = fs.adapter
    while not isinstance(front, lcm_lf._LFFront): front = front.ad
    ad = front.ad; assert isinstance(ad, T.Adapter) and all(T.OPS[type(o).__name__] is type(o) for o in ad.ops), type(ad)
    front.ad = T.Adapter(info, [(type(o).__name__, dict(o.kw)) for o in ad.ops]); fs.info = info
    m.wgk_sg_row = n_lf + j; m._lf = types.MethodType(_lf_wgk, m); m.reset_state(); return m


def apply_pmo(m, d, meta):
    c = _cfg(d).get("pmo", {})
    if not c.get("enabled", False): return m
    import pm_mix                                                              # jm's file, unchanged
    m = pm_mix.install(m, d); st = getattr(m, "fs", m).st; st.pm["w"] = float(c.get("w", st.pm["w"])); _PM["state"] = st.pm
    if hasattr(m, "reset_state"): m.reset_state()
    return m
