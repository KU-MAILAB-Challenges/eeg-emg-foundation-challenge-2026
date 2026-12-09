"""Personal bundle-M classifiers ("PMo") for known participants — added to the F2n package (backbone/xg4_pack.py, 2026-11-18).
For every public participant, each of the 8 bundle-M members (time-delay-covariance features -> logistic regression, m_feats.py / final_lib.TdcNP)
has a second logistic regression trained on that participant's own public windows only (same features, same standardisation; final_pm.pt holds
only these coefficient matrices). On a window where the participant identification routes the session to a participant (exactly the windows on
which the expert posteriors are mixed in: position >= T0 and identification posterior >= hi), the final posterior becomes
    E <- (1 - w) E + w * mean over the 8 members of softmax(z_m @ coef_m[a].T + intercept_m[a]),     w = 0.2
where z_m is the member's own standardised, clipped feature vector of the current window (already computed for the general classifier) and a
is the routed participant. Sessions that are never routed are untouched. With w = 0 the package returns the base decisions exactly.
"""
import os
import numpy as np, torch
import final_lib as FL

_z0 = FL._StdNP._z
_route0 = FL.FinalStream5._route


def _z_keep(self, f):
    z = _z0(self, f); self._zraw = z; return z


def _pm_nets(self):
    v = self.__dict__.get("_pm_cache")
    if v is None or v[0] is not self.nets:
        by = {n.m["name"]: n for n in self.nets if isinstance(n, FL.TdcNP)}; v = (self.nets, [by.get(q) for q in self.st.pm["names"]]); self.__dict__["_pm_cache"] = v
    return v[1]


def _route_pm(self, Z):
    _route0(self, Z); pm = getattr(self.st, "pm", None)
    if pm is None or "expert" not in Z: return
    a = int(np.asarray(Z["ident"])[:len(self.st.subjects)].argmax()); acc = np.zeros(3)
    for q, n in zip(pm["names"], _pm_nets(self)):
        if n is None or getattr(n, "_zraw", None) is None or n.n != self.rt: pm["stale"] += 1; return        # feature of the current window not available: no mix
        z = np.clip(n._zraw, -n.m["clip"], n.m["clip"]); s = z @ pm["coef"][q][a].T + pm["intercept"][q][a]; s = s - s.max(); p = np.exp(s); acc += p / p.sum()
    Z["pm"] = acc / len(pm["names"])


def _step_pm(self, P, Z):
    Z = dict(Z); self.s._route(Z); E = self.ad.step(P, Z)
    if "pm" in Z:
        pm = self.s.st.pm; pm["n_mix"] += 1; E = (1.0 - pm["w"]) * np.asarray(E, np.float64) + pm["w"] * Z["pm"]
    return E


def install(model, d):
    pm = torch.load(os.path.join(str(d), "final_pm.pt"), map_location="cpu", weights_only=False); fs = getattr(model, "fs", model); st = fs.st
    assert [str(s) for s in pm["subjects"]] == list(st.subjects), "personal classifiers / routing tables: participants differ"
    have = {n.m["name"]: n for n in fs.nets if isinstance(n, FL.TdcNP)}; assert all(q in have and pm["coef"][q].shape[2] == have[q].m["coef"].shape[1] for q in pm["names"]), "bundle-M members missing"
    st.pm = dict(w=float(pm["w"]), names=[str(q) for q in pm["names"]], coef={q: np.asarray(v, np.float64) for q, v in pm["coef"].items()},
                 intercept={q: np.asarray(v, np.float64) for q, v in pm["intercept"].items()}, n_mix=0, stale=0)
    FL._StdNP._z = _z_keep; FL.FinalStream5._route = _route_pm; FL._RouteAdapter.step = _step_pm
    return model
