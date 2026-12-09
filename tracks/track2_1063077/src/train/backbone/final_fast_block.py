# ------------------------------------------------------------------------------------------------ S0 fast inference (final_fast.py)
# Appended to a package's final_lib.py by backbone/final_fast.py (2026-11-14). Nothing above this line is changed. The block only
# replaces HOW the same quantities are computed; final_lib.fast(model, meta) switches a loaded model to these paths and every path
# is switched on only after a self-test at load time (otherwise the original code keeps running).
import math as _math
import warnings as _warnings

_FAST_TOL = 1e-4                                                    # self-test: max |softmax difference| / relative head-feature difference


def _plain_fwd(n, xb):
    try: return n(xb)[-1]
    except ValueError:
        set_adabn(n, False); o = n(xb)[-1]; set_adabn(n, True); return o


# ---- JMNet members with the same architecture and the same input: one grouped network ---------------------------------------------
class _JMGroup:
    """K JMNet members (zoo.JMNet, plain or inside SegNet / ViewNet) as ONE network. Per window a JMNet runs ~245 small GPU
    operations and its time is the launch overhead of those operations, not their arithmetic; the group runs the same arithmetic
    with a fraction of the launches:
      * the Morlet kernels (a constant of the trained network that CWConv.forward rebuilt on every call) are built once per session,
      * the filter banks of all members and bands are ONE conv1d; its output is kept for the last `chunk` windows, so only the
        newest window is filtered (a buffered window never changes after it was aligned),
      * the first and second convolution of all members x bands are grouped convolutions, BatchNorm (batch statistics, AdaBN) runs
        over the concatenated channels, activations / pooling run on the concatenated tensor,
      * the squeeze-excitation MLPs, the global-branch convolution and the heads are still called per member (the member's own
        modules, so the head hooks see the features as before), because their batched forms round differently.
    Every operation is the one the separate networks perform, on the same numbers, at the same batch size."""

    def __init__(self, nets, chunk, gconv=True):
        self.gconv = bool(gconv)                                        # grouped convolutions once the buffer is full
        with torch.no_grad(): self._build(nets, chunk)

    def _build(self, nets, chunk):
        self.nets = list(nets); self.chunk = int(chunk); self.K = K = len(nets); n0 = nets[0]; name = type(n0).__name__
        self.kind = "view" if name == "ViewNet" else "seg" if name == "SegNet" else "plain"
        self.js = js = [getattr(n, "net", n) for n in nets]; j = js[0]; self.nb = nb = len(j.cwconv_list); self.nk = j.n_kernels; self.G = K * nb
        self.seg = (n0.a, n0.b) if self.kind == "seg" else None; self.W = tuple(n0.W) if self.kind == "view" else None
        cws = [cw for q in js for cw in q.cwconv_list]; c0 = cws[0]; ks = []
        assert all(type(q).__name__ == "JMNet" and len(q.cwconv_list) == nb and q.n_kernels == self.nk and isinstance(q.linear, nn.Linear) for q in js)
        assert all((not cw.analytic) and (cw.kernel_size, cw.omega, cw.rate) == (c0.kernel_size, c0.omega, c0.rate) for cw in cws)
        assert all(((n.a, n.b) if self.kind == "seg" else None) == self.seg for n in nets)
        for cw in cws:                                                  # the kernel exactly as CWConv.forward builds it
            M = cw.kernel_size; t = torch.arange(M, device=cw.a_.device, dtype=torch.float32) - (M - 1.0) / 2
            s = (cw.rate * cw.omega) / (torch.clamp(cw.a_, min=1e-7) * 2 * _math.pi); t = t / s
            env = torch.exp(-0.5 * t ** 2) * _math.pi ** (-0.25) * torch.sqrt(1 / s)
            ks.append((torch.cos(cw.omega * t) * env).view(-1, 1, M))
        self.wcw = torch.cat(ks); self.pad = (c0.kernel_size - 1) // 2
        self.blks = blks = [b for q in js for b in q.sstfb_list]; cat = torch.cat
        assert all(type(b).__name__ == "ConvBlock" for b in blks)

        def stage(seqs):                                                # (conv weight, bias, stride), (bn weight, bias, eps), slope, pool
            cv, bn, act, pool = [q[0] for q in seqs], [q[1] for q in seqs], seqs[0][2], seqs[0][3]
            assert all(isinstance(c, nn.Conv2d) and c.padding == (0, 0) and c.dilation == (1, 1) and c.groups == 1 and c.stride == cv[0].stride for c in cv)
            assert all(isinstance(b, nn.BatchNorm2d) and b.eps == bn[0].eps and b.training for b in bn)
            assert isinstance(act, nn.LeakyReLU) and isinstance(pool, nn.MaxPool2d) and pool.padding == 0 and pool.stride == pool.kernel_size
            return (cat([c.weight for c in cv]), cat([c.bias for c in cv]), cv[0].stride), (cat([b.weight for b in bn]), cat([b.bias for b in bn]), bn[0].eps), act.negative_slope, pool.kernel_size
        self.s0 = stage([b.Conv_0 for b in blks]); self.s1 = stage([b.Conv_1 for b in blks]); self.sg = stage([q.global_branch for q in js])
        ses = [q.global_se for q in js] + [b.chan_atten1 for b in blks] + [b.chan_atten2 for b in blks]
        assert all(len(m.mlp) == 3 and isinstance(m.mlp[1], nn.ReLU) for m in ses)
        self.se1 = [(b.chan_atten1.mlp[0], b.chan_atten1.mlp[2]) for b in blks]; self.se2 = [(b.chan_atten2.mlp[0], b.chan_atten2.mlp[2]) for b in blks]
        self.seg_ = [(q.global_se.mlp[0], q.global_se.mlp[2]) for q in js]
        self.ring = []; self.key = None; self.out = None; self.dead = False

    @staticmethod
    def _se(x, lins):
        """SEBlock.forward of every group: relu(m * x + x), m = sigmoid(mlp(mean over time))."""
        B = x.shape[0]; c = x.shape[1] // len(lins); m = x.mean((2, 3))
        h = torch.relu(torch.stack([l1(m[:, g * c:(g + 1) * c]) for g, (l1, l2) in enumerate(lins)], 1))
        m = torch.sigmoid(torch.stack([l2(h[:, g]) for g, (l1, l2) in enumerate(lins)], 1)).view(B, -1, 1, 1)
        return torch.relu(m * x + x)

    @staticmethod
    def _bnpool(x, st):
        return F.max_pool2d(F.leaky_relu(F.batch_norm(x, None, None, st[1][0], st[1][1], True, 0.0, st[1][2]), st[2]), st[3])

    def front(self, x):
        """x (B, C, T) aligned windows -> the filter-bank output of every member and band, (B, G * C, n_kernels, T')."""
        B, C, T = x.shape; y = F.conv1d(x.reshape(B * C, 1, T), self.wcw, padding=self.pad)
        return y.view(B, C, self.G, self.nk, -1).permute(0, 2, 1, 3, 4).reshape(B, self.G * C, self.nk, -1)

    def tail(self, y, grouped):
        """filter-bank outputs of the buffered windows (L, G * C, n_kernels, T') -> logits (K, L, 3); the head hooks see the features.
        grouped=False (buffer still filling): the two convolutions are called per member x band with the member's own modules,
        because the convolution library picks its algorithm (and with it the rounding) from the batch size; with the full buffer the
        grouped convolution returns the same bits as the separate ones (checked by the self-test at load)."""
        K, G, js = self.K, self.G, self.js; s0, s1, sg = self.s0, self.s1, self.sg; grouped = grouped and self.gconv
        if grouped: x = F.conv2d(y, s0[0][0], s0[0][1], stride=s0[0][2], groups=G)
        else: c = y.shape[1] // G; x = torch.cat([b.Conv_0[0](y[:, g * c:(g + 1) * c]) for g, b in enumerate(self.blks)], 1)
        low = self._se(self._bnpool(x, s0), self.se1)
        if grouped: x = F.conv2d(low, s1[0][0], s1[0][1], stride=s1[0][2], groups=G)
        else: c = low.shape[1] // G; x = torch.cat([b.Conv_1[0](low[:, g * c:(g + 1) * c]) for g, b in enumerate(self.blks)], 1)
        high = self._se(self._bnpool(x, s1), self.se2); c = low.shape[1] // K
        g = torch.cat([q.global_branch[0](low[:, k * c:(k + 1) * c]) for k, q in enumerate(js)], 1)
        g = self._se(self._bnpool(g, sg), self.seg_); ch = high.shape[1] // K; cg = g.shape[1] // K
        return torch.stack([q.linear(torch.cat([high[:, k * ch:(k + 1) * ch], g[:, k * cg:(k + 1) * cg]], 1).flatten(1)) for k, q in enumerate(js)])

    def _prep(self, x): return x if self.seg is None else x[..., self.seg[0]:self.seg[1]]

    def run(self, xb, memo):
        """outputs of the K members for the buffer xb, as FinalStream._fwd returns them for each: self.out (K, 3)."""
        last = self.key; L = xb.shape[0]; cont = False
        if last is not None and L > 1 and L == min(last.shape[0] + 1, self.chunk) and last.shape[1:] == xb.shape[1:]:
            mk = (id(xb), id(last)); hit = memo.get(mk)                 # is xb the previous buffer shifted by one window?
            if hit is None:
                if len(memo) > 8: memo.clear()
                hit = memo[mk] = (bool(torch.equal(xb[:-1], last[-(L - 1):])), xb, last)
            cont = hit[0]
        if not cont: self.ring = [] if L == 1 else list(self.front(self._prep(xb[:-1])).split(1))
        new = self._prep(xb[-1:])
        if self.kind == "view":                                         # ViewNet.forward (eval branch): [A-only, B-only, buffer]
            a = new.clone(); a[..., 240:] = 0; b = new.clone(); b[..., :240] = 0; y = self.front(torch.cat([a, b, new])); self.ring.append(y[2:])
            del self.ring[:-self.chunk]; out = self.tail(torch.cat([y[:2]] + self.ring), len(self.ring) == self.chunk)
            p = sum(w * o.softmax(-1) for w, o in zip(self.W, (out[:, -1], out[:, 0], out[:, 1]))) / sum(self.W); self.out = p.clamp_min(1e-8).log()
        else:
            self.ring.append(self.front(new)); del self.ring[:-self.chunk]; self.out = self.tail(torch.cat(self.ring), len(self.ring) == self.chunk)[:, -1]
        self.key = xb


def _jm_sig(n):
    j = getattr(n, "net", n); w = type(n).__name__
    if type(j).__name__ != "JMNet" or w not in ("JMNet", "SegNet", "ViewNet"): return None
    return (w, (n.a, n.b) if w == "SegNet" else None, tuple((k, tuple(v.shape)) for k, v in j.state_dict().items()), tuple(cw.kernel_size for cw in j.cwconv_list))


def _jm_groups(nets0, tags, n_chans, n_times, device, chunk, tol=_FAST_TOL):
    """groups of JMNet members (same wrapper, segment, architecture, tag = input alignment) whose grouped forward reproduces the
    separate forwards on random buffers (filling up to the real buffer length, then sliding) -> list of (member indices, max difference,
    grouped convolutions allowed). Bit-identical output is preferred: if the grouped convolutions change any bit, the group is tested again
    with per-member convolutions."""
    sig = {}
    for i, n in enumerate(nets0):
        s = _jm_sig(n)
        if s is not None: sig.setdefault((s, tags[i]), []).append(i)
    out = []; nwin = chunk + 2; X = torch.randn(nwin, n_chans, n_times, generator=torch.Generator().manual_seed(1234)).to(device)

    def trial(idx, gconv):
        sets = [[set_adabn(copy.deepcopy(nets0[i]), True) for i in idx] for _ in range(2)]; box = [[{} for _ in idx] for _ in range(2)]
        for ns, bs in zip(sets, box):
            for n, bx in zip(ns, bs): head_of(n).register_forward_hook(lambda m, i, o, bx=bx: bx.__setitem__("f", i[0][-1].detach()))
        g = _JMGroup(sets[1], chunk, gconv); memo = {}; buf = []; d = 0.0
        for t in range(nwin):
            buf = (buf + [X[t]])[-chunk:]; xb = torch.stack(buf)
            a = torch.stack([_plain_fwd(n, xb) for n in sets[0]]).softmax(-1); g.run(xb, memo); d = max(d, float((a - g.out.softmax(-1)).abs().max()))
            for b0, b1 in zip(*box): d = max(d, float((b0["f"] - b1["f"]).abs().max() / (b0["f"].abs().max() + 1e-12)))
        return d

    with torch.no_grad():
        for idx in sig.values():
            try:
                d = trial(idx, True); gconv = True
                if d != 0.0:                                            # grouped convolutions round differently here: per-member convolutions
                    d2 = trial(idx, False)
                    if d2 < d: d, gconv = d2, False
                if d <= tol: out.append((idx, d, gconv))
                else: _warnings.warn(f"fast inference: JMNet group {idx} differs by {d:.1e}; these members keep the original forward")
            except Exception as err:                                   # noqa: BLE001  (any failure = keep the original forward)
                _warnings.warn(f"fast inference: JMNet group {idx} keeps the original forward ({err!r})")
    return out


# ---- parameter-free front ends that several members apply to the same input: computed once ----------------------------------------
class _SharedCall:
    """fn(x) for a function without trainable state (FBCNet's FIR filter bank, the STFT / wavelet image): members of one class
    (identical filters and bit-identical outputs, checked at load) that get the same input tensor share one evaluation."""
    def __init__(self, fn, cache, tag): self.fn, self.cache, self.tag = fn, cache, tag

    def __call__(self, x):
        b = x._base if x._base is not None else x; key = (self.tag, id(b), tuple(x.shape), x.storage_offset(), x.stride())
        hit = self.cache.get(key)
        if hit is not None and hit[0] is b: return hit[1]
        v = self.fn(x)
        if len(self.cache) > 16: self.cache.clear()
        self.cache[key] = (b, v); return v


def _front_of(n):
    """(kind, owner module, attribute, tensors that define the function) of a member's shareable front end, or None."""
    j = getattr(n, "net", n); name = type(j).__name__
    if name == "FBCNet" and hasattr(j, "spectral_filtering"):
        sf = j.spectral_filtering; ps = [p for _, p in sorted(sf.named_parameters())] + [b for _, b in sorted(sf.named_buffers())]
        return None if any(p.requires_grad for p in ps) else ("fb", sf, "forward", ps)
    if name in ("Spec2D", "CWT2D"): return (name, j, "image", [b for k, b in sorted(j.named_buffers()) if k in ("win", "k")])
    return None


def _front_classes(nets0, n_chans, n_times, device):
    """per member: class id of its front end (None = not shared). Two members are in one class if the defining tensors are equal
    AND the two front ends return bit-identical outputs on a random buffer."""
    reps = []; out = []; X = torch.randn(3, n_chans, n_times, generator=torch.Generator().manual_seed(4321)).to(device)
    with torch.no_grad():
        for n in nets0:
            c = None
            try:
                f = _front_of(n)
                if f is not None:
                    x = X[..., n.a:n.b] if type(n).__name__ == "SegNet" else X; y = getattr(f[1], f[2])(x)
                    for ci, (kind, ps, xs, ys) in enumerate(reps):
                        same = kind == f[0] and len(ps) == len(f[3]) and all(p.shape == q.shape and torch.equal(p, q) for p, q in zip(ps, f[3]))
                        if same and (xs != tuple(x.shape) or torch.equal(ys, y)): c = ci; break
                    if c is None: reps.append((f[0], f[3], tuple(x.shape), y)); c = len(reps) - 1
            except Exception: c = None                                  # noqa: BLE001
            out.append(c)
    return out


def _cheb_cached(n):
    """DGCNN.cheb with the Chebyshev polynomials of the (fixed) learned adjacency built once per session, not twice per window."""
    with torch.no_grad():
        A = F.relu(n.A); A = (A + A.T) / 2; d = A.sum(1).clamp_min(1e-6).rsqrt(); L = d[:, None] * A * d[None, :]
        Ts = [torch.eye(n.nc, device=n.A.device), L]
        while len(Ts) < n.K: Ts.append(2 * L @ Ts[-1] - Ts[-2])
    return lambda h, th: sum(torch.einsum("ij,bjf,fg->big", Ts[k], h, th[k]) for k in range(n.K))


def _install(self, nets, groups, fronts, ident):
    """per-session set-up on the fresh member copies `nets`: grouped JMNets, shared front ends, cached constants."""
    self._jg = {}; self._fmemo = {}; self._fcache = {}; self._fident = ident
    for idx, _, gconv in groups or []:
        try:
            g = _JMGroup([nets[i] for i in idx], self.chunk, gconv)
            for k, i in enumerate(idx): self._jg[id(nets[i])] = (g, k)
        except Exception as err: _warnings.warn(f"fast inference: group {idx} not built ({err!r})")   # noqa: BLE001
    for n, c in zip(nets, fronts or []):
        j = getattr(n, "net", n)
        if c is not None: f = _front_of(n); setattr(f[1], f[2], _SharedCall(getattr(f[1], f[2]), self._fcache, c))
        if type(j).__name__ == "DGCNN" and hasattr(j, "cheb"): j.cheb = _cheb_cached(j)


def _group_fwd(self, n, xb, fwd0):
    e = getattr(self, "_jg", {}).get(id(n))
    if e is None or e[0].dead: return fwd0(self, n, xb)
    g, k = e
    if not (xb is g.key or (not self._fident and g.key is not None and g.key.shape == xb.shape and torch.equal(g.key, xb))):
        try: g.run(xb, self._fmemo)
        except Exception as err:                                       # noqa: BLE001  (original path from here on)
            g.dead = True; _warnings.warn(f"fast inference: a JMNet group fell back to the original forward ({err!r})"); return fwd0(self, n, xb)
    return g.out[k]


# ---- FinalStream ------------------------------------------------------------------------------------------------------------------
_FS_reset0, _FS_fwd0 = FinalStream.reset_state, FinalStream._fwd


def _FS_reset(self):
    _FS_reset0(self); fs = getattr(self, "_fast", None); self._jg = {}
    if fs:
        with torch.no_grad(): _install(self, self.nets, fs["groups"], fs["fronts"], True)
        self.feat = _FeatBoxes(self.feat)


def _FS_fwd(self, n, xb): return _group_fwd(self, n, xb, _FS_fwd0)


def _FS_deepcopy(self, memo):
    """the harness copies the loaded model for every session and then calls reset_state(), which rebuilds the per-session member
    copies from nets0. With the fast paths on, the copy therefore skips the per-session members (rebuilt anyway) and shares nets0
    (never modified after load); everything else is copied as before."""
    new = self.__class__.__new__(self.__class__); memo[id(self)] = new; lean = bool(getattr(self, "_fast", None))
    for k, v in self.__dict__.items():
        if lean and k in ("nets", "feat"): new.__dict__[k] = []
        elif lean and k in ("_jg", "_fmemo", "_fcache"): new.__dict__[k] = {}
        elif lean and k in ("nets0", "_fast"): new.__dict__[k] = v
        else: new.__dict__[k] = copy.deepcopy(v, memo)
    return new


# ---- experts (fx.EnsStream / RecStream of the routing package): the same grouping -------------------------------------------------
_FAST_X = {}                                                        # id(first expert network of a participant) -> dict(groups, fronts)
if "EnsStream" in globals():
    _ES_reset0, _ES_fwd0 = EnsStream.reset_state, EnsStream._fwd

    def _ES_reset(self):
        _ES_reset0(self); fs = _FAST_X.get(id(self.nets0[0])) if self.nets0 else None; self._jg = {}
        if fs and len(fs["fronts"]) == len(self.nets):
            with torch.no_grad(): _install(self, self.nets, fs["groups"], fs["fronts"], False)

    def _ES_fwd(self, n, xb): return _group_fwd(self, n, xb, _ES_fwd0)

    EnsStream.reset_state = _ES_reset; EnsStream._fwd = _ES_fwd


# ---- head features: one GPU -> CPU transfer per window ------------------------------------------------------------------------------
class _LazyFeat:
    """stands in for a head-input feature tensor in `feat[i]["f"].flatten().double().cpu().numpy()`: the features of ALL members are
    moved to the CPU in one transfer the first time one of them is read (same values: float32 -> float64 is exact on either side).
    Any other use falls through to the real tensor."""
    __slots__ = ("o", "i")
    def __init__(self, o, i): self.o, self.i = o, i
    def flatten(self): return self
    def double(self): return self
    def cpu(self): return self
    def detach(self): return self
    def numpy(self): return self.o.fetch(self.i)
    def __getattr__(self, k): return getattr(self.o.src[self.i]["f"], k)


class _Box:
    """read-only view of one head-hook box; ["f"] gives the lazy feature."""
    __slots__ = ("o", "i")
    def __init__(self, o, i): self.o, self.i = o, i
    def __getitem__(self, k): return _LazyFeat(self.o, self.i) if k == "f" else self.o.src[self.i][k]
    def __contains__(self, k): return k in self.o.src[self.i]
    def get(self, k, d=None): return self[k] if k in self else d


class _FeatBoxes(list):
    """the list `feat` of per-member boxes that the head hooks write to (box["f"] = feature tensor), read in one transfer per window."""
    def __init__(self, boxes):
        super().__init__(_Box(self, i) for i in range(len(boxes))); self.src = list(boxes); self.seen = {}; self.cache = {}

    def fetch(self, i):
        if self.seen.get(i) is not self.src[i]["f"]:                    # a new window: the hooks have stored new tensors
            ids = [j for j, b in enumerate(self.src) if "f" in b]; fl = [self.src[j]["f"].flatten() for j in ids]
            big = torch.cat(fl).double().cpu().numpy(); self.cache = {}; self.seen = {}; p = 0
            for j, f in zip(ids, fl): q = p + f.numel(); self.cache[j] = big[p:q]; self.seen[j] = self.src[j]["f"]; p = q
        return self.cache[i]


# ---- classical members (CPU) -------------------------------------------------------------------------------------------------------
_feat_classical0, _np_analytic0 = feat_classical, np_analytic
_AN_MASK, _AN_LAST = {}, []


def _np_analytic_fast(X):
    """np_analytic with the band masks built once (they depend on the window length only) and the result shared by the classical
    members that get the same window (same input values -> the same analytic signal; the cached array is only read)."""
    for Xc, Z in _AN_LAST:
        if Xc.shape == X.shape and np.array_equal(Xc, X): return Z
    m = _AN_MASK.get(X.shape[-1])
    if m is None: m = _AN_MASK[X.shape[-1]] = band_masks(X.shape[-1]).numpy()
    Z = np.fft.ifft(np.fft.fft(X, axis=-1)[:, None] * m[None, :, None, :], axis=-1)
    _AN_LAST.append((np.array(X, copy=True), Z)); del _AN_LAST[:-2]
    return Z


def _ts_feats(Xa):
    """fx_tslr.feats with the band covariance as a BLAS product (was np.einsum("nct,ndt->ncd")): same quantity, ~1e-16 relative."""
    import fx_tslr as _ft
    from scipy.signal import sosfiltfilt
    out = []
    for sos in _ft.SOS:
        Xf = np.ascontiguousarray(sosfiltfilt(sos, Xa, axis=-1)); Cv = Xf @ Xf.transpose(0, 2, 1) / Xf.shape[-1]
        n = Cv.shape[-1]; tr = np.trace(Cv, axis1=1, axis2=2)[:, None, None]
        Cv = 0.9 * Cv + 0.1 * tr / n * np.eye(n)
        w, V = np.linalg.eigh(Cv); L = (V * np.log(w)[:, None, :]) @ V.transpose(0, 2, 1)
        _ft.IU = _ft.IU or np.triu_indices(n); coef = np.where(_ft.IU[0] == _ft.IU[1], 1.0, np.sqrt(2))
        out.append(L[:, _ft.IU[0], _ft.IU[1]] * coef)
    return np.concatenate(out, 1)


def _feat_classical_fast(name, Xa, ctx):
    if name == "ts": return _ts_feats(Xa)
    if name == "fbcsp":                                                # was np.einsum("fc,nct->nft") per band
        Z = np.ascontiguousarray(np_analytic(Xa).real); out = []
        for b in range(len(BANDS)):
            Y = np.ascontiguousarray(ctx["csp"][b]) @ Z[:, b]; out.append(np.log(Y.var(-1) + 1e-6))
        return np.concatenate(out, 1)
    return _feat_classical0(name, Xa, ctx)


# ---- adapter operators (CPU): the same arithmetic without re-building the session history every window -----------------------------
class _Hist:
    """the last N rows of a session history as ONE contiguous array (replaces a python list that was np.stack-ed every window)."""
    __slots__ = ("N", "buf", "a", "n")
    def __init__(self, N, d): self.N = int(N); self.buf = np.empty((2 * self.N, d)); self.a = 0; self.n = 0

    def append(self, v):
        if self.a + self.n == len(self.buf): self.buf[:self.n] = self.buf[self.a:self.a + self.n]; self.a = 0
        self.buf[self.a + self.n] = v; self.n += 1
        if self.n > self.N: self.a += 1; self.n -= 1

    def view(self): return self.buf[self.a:self.a + self.n]


def _patch_ops():
    import tta_ops as _TO
    CP = _TO.CProto; cp_reset0, cp_step0 = CP.reset, CP.step

    def cp_reset(self):
        cp_reset0(self); self._zb = {}; self._lb = {}

    def cp_step(self, S):
        """tta_ops.CProto.step for label="own" (the only mode of v2a / p1a); other modes run the original code."""
        if self.label != "own": return cp_step0(self, S)
        m = self._mix(S)
        for i in self.ids:
            z = S.Z[i]; r = S.R[i]; zb = self._zb.get(i)
            if zb is None: zb = self._zb[i] = _Hist(self.N, len(z)); self._lb[i] = _Hist(self.N, 3)
            lb = self._lb[i]; zb.append(z); lb.append(r)
            if lb.n < self.warm: continue
            Lm = lb.view(); A = _TO.sinkhorn(np.maximum(Lm, 1e-6)) * _TO.conf_weight(Lm, self.wconf)[:, None]
            mu = _TO.normalize(A.T @ zb.view() + self.lam * self.info["W0"][i])
            S.R[i] = m * r + (1 - m) * self._proto_post(i, r, mu @ z)

    CP.reset, CP.step = cp_reset, cp_step
    try: import tta_ops3 as _T3
    except ImportError: return
    KR = _T3.KRidge; kr_reset0 = KR.reset

    def kr_reset(self): kr_reset0(self); self._kq = None

    def kr_predict(self, zs):
        """KRidge.predict; the raw kernel row is kept for add() of the same window (it was computed twice)."""
        if self.alpha is None: return None
        n = self.nfit; k = np.zeros(n)
        for b, z in enumerate(zs): k += self.Z[b][:n] @ z
        k /= self.nb; self._kq = (zs[0], n, k) if self.nb == 1 else None
        kc = k - self.m - float(self.p @ k) + self.mm if self.center else k
        return self.ybar + kc @ self.alpha

    def kr_add(self, zs):
        n = self.n
        if n >= self.Nmax: return
        q = self._kq; self._kq = None
        if q is not None and q[1] == n and len(zs) == 1 and q[0] is zs[0]:
            z = zs[0]; k = q[2]; self.Z[0][n] = z; kk = 0.0 + float(z @ z)
        else:
            k = np.zeros(n); kk = 0.0
            for b, z in enumerate(zs):
                if n: k += self.Z[b][:n] @ z
                self.Z[b][n] = z; kk += float(z @ z)
            k = k / self.nb
        self.K[n, :n] = k; self.K[:n, n] = k; self.K[n, n] = kk / self.nb; self.n = n + 1

    KR.reset, KR.predict, KR.add = kr_reset, kr_predict, kr_add


_FAST_THREADS = 0                                                   # > 0: cap the CPU thread pools at this number (see _limit_threads)
_FAST_TPL = []


def _limit_threads(k):
    """The CPU side of the stream is thousands of small BLAS / torch calls per window; thread pools larger than a few threads only add
    wake-up overhead to them (results/xform/s0/profile.md, thread scan). Lowers (never raises) the torch intra-op pool and, if
    threadpoolctl is installed, the BLAS / OpenMP pools to k threads. Returns what was changed."""
    done = []
    try:
        if torch.get_num_threads() > k: torch.set_num_threads(k); done.append("torch")
    except Exception: pass                                              # noqa: BLE001
    try:
        import threadpoolctl
        lim = {p["prefix"]: k for p in threadpoolctl.threadpool_info() if p.get("num_threads", 1) > k and p.get("prefix")}
        if lim: _FAST_TPL.append(threadpoolctl.threadpool_limits(limits=lim)); done += sorted(lim)
    except Exception: pass                                              # noqa: BLE001
    return done


def fast(model, meta=None, verbose=False):
    """switch a loaded stream model (final_lib.load* -> FinalStream*) to the fast paths. Returns the same object. Any failure
    leaves the original paths in place."""
    try:
        if not isinstance(model, FinalStream): return model
        thr = _limit_threads(_FAST_THREADS) if _FAST_THREADS > 0 else []
        T_ = int((meta or {}).get("n_times") or 480); C_ = int(model.R0.shape[0]); dev = model.dev
        al = list(getattr(model, "aligns", ["ea"] * len(model.nets0)))
        model._fast = dict(groups=_jm_groups(model.nets0, al, C_, T_, dev, model.chunk), fronts=_front_classes(model.nets0, C_, T_, dev))
        ex = getattr(getattr(model, "st", None), "experts", None); nx = 0
        if ex and "EnsStream" in globals():
            for a, nets in ex.items():
                gs = _jm_groups(nets, ["x"] * len(nets), C_, T_, dev, model.chunk); _FAST_X[id(nets[0])] = dict(groups=gs, fronts=_front_classes(nets, C_, T_, dev)); nx += sum(len(g[0]) for g in gs)
        if verbose:
            gs = model._fast["groups"]; fr = model._fast["fronts"]
            print(f"[fast] JMNet groups {[g[0] for g in gs]} (max self-test difference {max([g[1] for g in gs] or [0.0]):.1e}, grouped convolutions {[g[2] for g in gs]}); shared front ends: "
                  f"{sum(c is not None for c in fr)} members in {len(set(c for c in fr if c is not None))} classes; grouped expert networks: {nx}; thread pools capped: {thr}", flush=True)
        model.reset_state()
    except Exception as err:                                           # noqa: BLE001  (never break the submission)
        _warnings.warn(f"fast inference disabled: {err!r}"); model.__dict__.pop("_fast", None); model.reset_state()
    return model


FinalStream.reset_state = _FS_reset; FinalStream._fwd = _FS_fwd; FinalStream.__deepcopy__ = _FS_deepcopy
feat_classical = _feat_classical_fast; np_analytic = _np_analytic_fast; _patch_ops()
