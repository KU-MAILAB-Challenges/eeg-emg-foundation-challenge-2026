"""lcm_rlg_gpu: GPU form of jm's relabel operator xt3_ops.PHead2 (P2, decision-identical; src/track2_lcm/xt3_gpu.py route v2, results/tables/rlg_gpu_identity.md).

PHead2G = xt3_ops.PHead2 with ONE change: the kernel-ridge fits of all personal heads of one fit call (same n, same targets Y and weights c; only the
kernel K differs per head) are done as one batched float64 torch.linalg call on the stream's GPU. Everything else is PHead2's own code unchanged
(step, relabel rounds, targets, weights, predict / add of the heads in numpy). Per head (as xt3_ops.KRidge2.fit): p = c / sum c, m = K p, mm = p.m,
Kc = K - m 1' - 1 m' + mm, ybar = p'Y; s = sqrt(c); G = Kc * s s' + lam mean(diag Kc) I; B = G^-1 (s (Y - ybar)); alpha = s B; leave-one-out rows
(s > 1e-9): Y - (B / diag(G^-1)) / s, other rows ybar + Kc alpha. One host-to-device copy per fit (new kernel rows + the per-fit vectors), inv_ex /
solve_ex, one device-to-host copy.
Safety: (1) load-time self-test (selftest) on a small synthetic system against KRidge2.fit (numpy); the GPU path is used only if it succeeds with
max |difference| <= 1e-9, otherwise the stock CPU operator PHead2 is used; (2) per-call fallback: any exception in a GPU fit (CUDA / cuSOLVER / OOM)
-> that fit is computed by KRidge2.fit on the CPU for every head (logged once); after 3 failures the GPU path is switched off for the process."""
import sys, time
import numpy as np
import torch
import xt3_ops as X3                                                 # jm's file (registers PHead2)
import tta_core as T

STATE = dict(gpu=True, fails=0, logged=False, fits=0, cpu_fits=0, selftest=None)


def _log(msg):
    print("[lcm] " + msg, file=sys.stderr, flush=True)


class _Batch:
    """shared fit state of the heads of one PHead2G instance (heads in the order of op.ids)."""

    def __init__(self, heads, device):
        self.heads, self.dev = heads, torch.device(device); self.H = len(heads); self.Kg = None; self.kn = 0; self.token = None; self.left = 0

    def reset(self, heads):
        self.heads = heads; self.kn = 0; self.token = None; self.left = 0

    def fit(self, head, Y, c, loo):
        if self.left:                                                   # a non-first head of the current batched call: already written
            assert head is self.heads[self.H - self.left] and self.token == (id(Y), id(c), bool(loo)), "PHead2G: heads fitted out of order"
            self.left -= 1; return
        assert head is self.heads[0], "PHead2G: the first fit call of a batch must be on the first head"
        self.token = (id(Y), id(c), bool(loo)); self.left = self.H - 1
        if STATE["gpu"]:
            try:
                self._fit_gpu(Y, c, loo); STATE["fits"] += 1; return
            except Exception as err:                                    # noqa: BLE001  (never break the submission)
                STATE["fails"] += 1; self.kn = 0                         # kernel mirror re-sent in full at the next GPU fit
                if not STATE["logged"]: _log(f"GPU relabel fit failed ({err!r}); this fit on the CPU (numpy KRidge2.fit)"); STATE["logged"] = True
                if STATE["fails"] >= 3: STATE["gpu"] = False; _log("GPU relabel switched off after 3 failures; CPU operator from now on")
        for h in self.heads: X3.KRidge2.fit(h, Y, c, loo)                # the stock CPU arithmetic
        STATE["cpu_fits"] += 1

    def _fit_gpu(self, Y, c, loo):
        hs = self.heads; n = hs[0].n; c = np.asarray(c, np.float64)[:n]; cs = c.sum()
        for h in hs: h.loo = None
        if n == 0 or cs <= 0:
            for h in hs: h.alpha = None
            return
        dev = self.dev; H = self.H; center = hs[0].center; Yn = np.asarray(Y, np.float64)[:n]; k = Yn.shape[1]
        if self.Kg is None: self.Kg = torch.zeros((H, hs[0].Nmax, hs[0].Nmax), dtype=torch.float64, device=dev); self.kn = 0
        if center: p = c / cs; ybar = p @ Yn
        else: p = np.zeros(n); ybar = np.zeros(k)
        s = np.sqrt(c); rhs = s[:, None] * (Yn - ybar); kn = self.kn
        rows = np.stack([h.K[kn:n, :n] for h in hs]).ravel() if n > kn else np.empty(0)
        g = torch.from_numpy(np.concatenate([rows, p, s, (s > 1e-9).astype(np.float64), rhs.ravel(), Yn.ravel(), ybar])).to(dev); o = rows.size
        if n > kn:
            r = g[:o].view(H, n - kn, n); self.Kg[:, kn:n, :n] = r; self.Kg[:, :n, kn:n] = r.transpose(1, 2)
        pt = g[o:o + n]; st = g[o + n:o + 2 * n]; post = g[o + 2 * n:o + 3 * n] > 0.5; o += 3 * n
        rt = g[o:o + n * k].view(n, k); Yt = g[o + n * k:o + 2 * n * k].view(n, k); yb = g[o + 2 * n * k:]
        K = self.Kg[:, :n, :n]
        if center: m = K @ pt; mm = m @ pt; Kc = K - m[:, :, None] - m[:, None, :] + mm[:, None, None]
        else: Kc = K; m = mm = None
        G = Kc * st[None, :, None] * st[None, None, :]
        lam = hs[0].lam * torch.clamp(Kc.diagonal(dim1=1, dim2=2).mean(1), min=1e-12)
        G = G + torch.diag_embed(lam[:, None].expand(H, n)); rhs_t = rt.expand(H, n, k)
        if not loo:
            B = torch.linalg.solve_ex(G, rhs_t)[0]; alpha = st[None, :, None] * B; parts = [alpha]
        else:
            Gi = torch.linalg.inv_ex(G)[0]; B = Gi @ rhs_t; alpha = st[None, :, None] * B
            F = yb + Kc @ alpha; d = torch.clamp(Gi.diagonal(dim1=1, dim2=2), min=1e-12)
            L = torch.where(post[None, :, None], Yt[None] - (B / d[:, :, None]) / st[None, :, None], F); parts = [alpha, L]
        if center: parts += [m[:, :, None], mm[:, None, None].expand(H, n, 1)]
        out = torch.cat(parts, 2).cpu().numpy()                         # the only device -> host copy (synchronises)
        if not np.isfinite(out).all(): raise FloatingPointError("non-finite GPU fit")
        self.kn = n
        for a, h in enumerate(hs):
            h.alpha = out[a, :, :k].copy(); h.ybar = ybar; h.nfit = n; q = k
            if loo: h.loo = out[a, :, q:q + k].copy(); q += k
            if center: h.p, h.m, h.mm = p, out[a, :, q].copy(), float(out[a, 0, q + 1])


class KRidgeG(X3.KRidge2):
    batch = None

    def fit(self, Y, c, loo=False):
        self.batch.fit(self, Y, c, loo)


class PHead2G(X3.PHead2):
    def reset(self):
        super().reset()
        self.kr = {i: KRidgeG([self.info["W0"][i].shape[1]], self.lam, self.center, self.Nmax) for i in self.ids}
        heads = [self.kr[i] for i in self.ids]; b = getattr(self, "_gb", None)
        if b is not None and b.H == len(heads): b.reset(heads)
        else: b = self._gb = _Batch(heads, self.kw.get("gdev", "cuda"))
        for h in heads: h.batch = b


T.OPS["PHead2G"] = PHead2G


def selftest(device, n=60, H=3, seed=0):
    """batched GPU fit vs KRidge2.fit (numpy) on a random system, loo on and off. Returns the largest absolute difference (alpha, loo, m, mm, predict);
    raises on any error."""
    rng = np.random.default_rng(seed); dims = [17, 33, 64]; ref = []; new = []
    for h in range(H):
        a = X3.KRidge2([dims[h]], 0.1, True, 400); b = KRidgeG([dims[h]], 0.1, True, 400)
        for _ in range(n):
            z = T.normalize(rng.normal(size=dims[h])); a.add([z]); b.add([z])
        ref.append(a); new.append(b)
    bt = _Batch(new, device)
    for b in new: b.batch = bt
    worst = 0.0; g0 = STATE["gpu"]; STATE["gpu"] = True
    try:
        for loo in (True, False):
            Y = np.eye(3)[rng.integers(0, 3, n)]; c = rng.random(n); c[rng.random(n) < 0.2] = 0.0
            for a in ref: a.fit(Y, c, loo=loo)
            bt._fit_gpu(Y, c, loo)
            for a, b in zip(ref, new):
                for f in ("alpha", "m") + (("loo",) if loo else ()): worst = max(worst, float(np.abs(getattr(a, f) - getattr(b, f)).max()))
                worst = max(worst, abs(a.mm - b.mm)); z = T.normalize(rng.normal(size=a.dims[0])); worst = max(worst, float(np.abs(a.predict([z]) - b.predict([z])).max()))
    finally: STATE["gpu"] = g0
    return worst


def enable(device):
    """True if the GPU relabel can be used on `device` (CUDA, self-test difference <= 1e-9); records the outcome in STATE and logs it."""
    t0 = time.time()
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        STATE.update(gpu=False, selftest="no CUDA device"); _log("GPU relabel: off (no CUDA device), CPU operator PHead2"); return False
    try:
        d = selftest(device); ok = d <= 1e-9; STATE.update(gpu=ok, selftest=d)
        _log(f"GPU relabel: {'on' if ok else 'OFF'} (self-test max |difference| {d:.1e} vs numpy, {time.time() - t0:.1f} s)" + ("" if ok else "; CPU operator PHead2"))
        return ok
    except Exception as err:                                            # noqa: BLE001
        STATE.update(gpu=False, selftest=repr(err)); _log(f"GPU relabel: off (self-test error {err!r}); CPU operator PHead2"); return False
