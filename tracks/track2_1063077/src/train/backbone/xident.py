"""Label-free, causal participant identification of a streaming test session (PROTEUS, Track 2).

Question: while a test session streams in one 4 s window at a time, estimate p_t(participant = s | windows 1..t)
for every training participant s plus p_t(unseen), without labels and without any other session, to decide whether
the session can be routed to a participant-specific decoder.

Features (backbone/xident_feats.py) are computed from RAW windows (no Euclidean alignment).  Primary family
`acorr` = upper triangle of logm(correlation matrix) of the 7-13 Hz band-passed window (861-d): the spatial
structure of the alpha rhythm.  It is gain-invariant (per-channel impedance changes cancel) and avoids the
broadband EMG / noise level that changes between recording days.

Method HG (hierarchical Gaussian session posterior; the recommended method).  Per round, on training windows only:
  1. standardise every feature (training mean / sd); PCA to d dims (deterministic SVD on training windows);
  2. whiten by the pooled within-participant covariance Sigma_w + ridge * trace(Sigma_w)/d * I  (ridge = inf means
     no whitening = plain PCA-Euclidean metric; ridge = 0.1 is shrunk within-class whitening);  class means mu_s,
     population mean mu_0 = mean of class means;
  3. label-free calibration from the training set by leave-one-training-participant-out (LOPO) refits:
        nu    = median over held-out participants h of  ||zbar_h - nearest class mean of the refit||^2 / d
                (how close a NEW person typically comes to the nearest known one),
        s_u^2 = median over h of  ||zbar_h - mu_0^{(-h)}||^2 / d   (how far a new person is from the centre),
        c     = within-session autocorrelation factor: ||zbar_first half - zbar_second half||^2/d / (1/n_a + 1/n_b)
                of every training session (stream order), averaged over sessions: the running mean of t windows
                has variance c/t rather than 1/t because consecutive windows are not independent;
  4. generative model of a test session with running mean zbar_t of the whitened features:
        seen s         : zbar_t ~ N(mu_s, (alpha + c/t) I),  alpha = a * nu  (DAY shift of a known person)
        unseen 'near'  : zbar_t ~ (1/K) sum_s N(mu_s, (nu + c/t) I)     (a new person near SOME known one)
        unseen 'centre': zbar_t ~ N(mu_0, (s_u^2 + c/t) I)              (a new person near the population centre)
     p_t = softmax over {s_1..s_K, unseen} of log prior + log density; prior pi_u = 0.5 for unseen, (1-pi_u)/K
     for each seen participant.  Causal (windows <= t of the same session), reset per session, no labels.
  Hyper-parameters: d, ridge, unseen model, a.  a (the day-shift / new-person distance ratio) is a between-day
  quantity that one session per participant cannot give (within-session run-to-run drift is ~100x smaller than
  the day shift); it is chosen by cross-validation between the two multi-session participants (tune on P04's later
  sessions -> test on P10's, and vice versa).  A within-session proxy (early runs -> late runs of the training
  sessions, LOPO late runs as the unseen simulation) is evaluated as the alternative, label-free selection route.

Baseline LDAPROD: shrinkage LDA (sklearn lsqr / auto) on the standardised features, per-window posteriors,
accumulated as a tempered product log p_t(s) = beta * sum_{i<=t} log p_i(s); p_t(unseen) = 1 - max_s p_t(s)
(maximum-softmax-probability heuristic).  Output vector = [p_t(s) * m, 1 - m] with m = max_s p_t(s).

Evaluation (sim/common.round_sets, 9 rounds of results/sim/splits.json): seen test sessions = later sessions of
P04 / P10 when they are not in U (24 session instances, 4 distinct sessions); unseen = every session of the U
participants (42 instances).  Metrics at t = 5, 10, 20, 50, 100 and over all windows: top-1 accuracy over the
training participants on seen sessions, posterior mass on the true participant, AUROC of p_t(unseen) (unseen vs
seen), mean p_t(unseen), and routing accuracy = argmax over [participants + unseen] correct.

Usage (CPU):  python backbone/xident.py sweep [dataset]  -> results/xform/ident/sweep_{real,proxy}.csv (per-window tables)
              python backbone/xident.py select  -> results/xform/ident/selection.md (tuned / held-out / proxy tables)
              python backbone/xident.py final '{"tag": {"method": "hg", "feature": "acorr", "cfg": {...}}}'
                                              -> results/xform/ident/<tag>_<round>.npz   (optional last arg: dataset)
              python backbone/xident.py eval <tag> [dataset]  -> metrics of delivered npz files
Deterministic.
"""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backbone"))
import xident_feats as XF  # noqa: E402

OUT = ROOT / "results" / "xform" / "ident"
TS = [5, 10, 20, 50, 100]
MULTI = ("P04", "P10")                         # the only participants with later sessions


# ------------------------------------------------------------------------------------------------- data
DATA_DIR = {"proteus": "analysis"}          # results/<dir>/windows_{X.npy,meta.csv}


def load(dataset="proteus"):
    """Windows meta, per-window features (cached per dataset) and the dataset's rounds. Default = PROTEUS."""
    d = ROOT / "results" / DATA_DIR[dataset]
    X = np.load(d / "windows_X.npy")
    M = pd.read_csv(d / "windows_meta.csv")
    M["sess"] = M.subject + "_s" + M.session.astype(str)
    F = XF.load_or_compute(X, OUT / "cache" / ("feats.npz" if dataset == "proteus" else f"feats_{dataset}.npz"))
    rounds = json.loads((ROOT / "results" / "sim" / "splits.json").read_text())[dataset]
    return M, F, rounds


def round_sets(M, rnd):
    """Same split as sim/common.round_sets: train = first session of non-U participants; test = the rest."""
    U = set(rnd["U"]); first = M.groupby("subject").session.transform("min")
    train = np.flatnonzero(~M.subject.isin(U) & (M.session == first))
    test = np.flatnonzero(M.subject.isin(U) | (M.session != first))
    return train, test


def stream_order(M, idx):
    """Official order: session, run, onset."""
    T = M.iloc[idx].assign(row=idx).sort_values(["sess", "run", "start"], kind="mergesort")
    return T.row.values, T.sess.values, T.subject.values


# ------------------------------------------------------------------------------------------------- HG model
def _fit_space(Ztr, subj_tr, d, ridge):
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    Zs = (Ztr - mu) / sd; pm = Zs.mean(0); Zc = Zs - pm
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Vt[:d].T; P = P * np.sign(P[np.abs(P).argmax(0), np.arange(d)])[None]      # deterministic sign
    Zp = Zc @ P; subs = sorted(set(subj_tr)); K = len(subs)
    means = np.stack([Zp[subj_tr == s].mean(0) for s in subs])
    R = np.concatenate([Zp[subj_tr == s] - means[i] for i, s in enumerate(subs)])
    Sw = R.T @ R / (len(R) - K)
    if np.isinf(ridge): W = np.eye(d) / np.sqrt(np.trace(Sw) / d)                  # plain PCA metric (global scale only)
    else:
        Sw += ridge * np.trace(Sw) / d * np.eye(d); w, V = np.linalg.eigh(Sw); W = V @ np.diag(w ** -0.5) @ V.T
    mw = means @ W
    return dict(mu=mu, sd=sd, pca_mean=pm, P=P, W=W, means=mw, m0=mw.mean(0), subs=subs, d=d)


def hg_transform(model, Z):
    return (((Z - model["mu"]) / model["sd"] - model["pca_mean"]) @ model["P"]) @ model["W"]


def stream_pos(M, idx):
    """Position of every row of idx inside its session's stream (0 = first window), in the order of idx."""
    T = M.iloc[idx].assign(row=idx).sort_values(["sess", "run", "start"], kind="mergesort")
    pos = T.groupby("sess").cumcount().values; out = np.empty(len(idx), int)
    out[np.searchsorted(idx, T.row.values)] = pos
    return out


def fit_hg(Ztr, subj_tr, d, ridge, pos_tr=None):
    """Space + class means + LOPO estimates nu (nearest-class distance of a new person) and s_u^2 (centre distance),
    + within-session autocorrelation factor c (needs pos_tr: stream position of every training window inside its
    session; the first and second half of each training session are compared)."""
    model = _fit_space(Ztr, subj_tr, d, ridge); near, cen = [], []
    for h in model["subs"]:
        keep = subj_tr != h; mh = _fit_space(Ztr[keep], subj_tr[keep], d, ridge)
        zb = hg_transform(mh, Ztr[~keep]).mean(0)
        near.append(((zb - mh["means"]) ** 2).sum(1).min() / d); cen.append(((zb - mh["m0"]) ** 2).sum() / d)
    model["nu"] = float(np.median(near)); model["su2"] = float(np.median(cen)); model["nu_all"] = near; model["su2_all"] = cen
    c = []
    if pos_tr is not None:
        Y = hg_transform(model, Ztr)
        for s_ in model["subs"]:
            m = subj_tr == s_; half = np.median(pos_tr[m]); a = m & (pos_tr < half); b = m & (pos_tr >= half)
            c.append(((Y[a].mean(0) - Y[b].mean(0)) ** 2).sum() / d / (1.0 / a.sum() + 1.0 / b.sum()))
    model["c"] = float(np.mean(c)) if c else 1.0
    return model


def hg_stream(model, Zsess, a, unseen="near", pi_u=0.5):
    """Causal posteriors for the windows of ONE session given in stream order. Returns (t, K+1)."""
    Y = hg_transform(model, Zsess); n, d = Y.shape; K = len(model["subs"])
    t = np.arange(1, n + 1)[:, None]; zbar = np.cumsum(Y, 0) / t; noise = model["c"] / t
    alpha = a * model["nu"]; v_s = alpha + noise
    d2_s = ((zbar[:, None, :] - model["means"][None]) ** 2).sum(-1)     # (n, K)
    ll_s = -0.5 * d2_s / v_s - 0.5 * d * np.log(v_s) + np.log((1 - pi_u) / K)
    if unseen == "near":
        v_u = model["nu"] + noise
        ll_u = np.logaddexp.reduce(-0.5 * d2_s / v_u - 0.5 * d * np.log(v_u), axis=1, keepdims=True) - np.log(K) + np.log(pi_u)
    else:
        v_u = model["su2"] + noise; d2_u = ((zbar - model["m0"]) ** 2).sum(-1, keepdims=True)
        ll_u = -0.5 * d2_u / v_u - 0.5 * d * np.log(v_u) + np.log(pi_u)
    ll = np.concatenate([ll_s, ll_u], 1); ll -= ll.max(1, keepdims=True)
    p = np.exp(ll); return p / p.sum(1, keepdims=True)


# ------------------------------------------------------------------------------------------------- LDA baseline
def fit_lda(Ztr, subj_tr):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    lda = LDA(solver="lsqr", shrinkage="auto").fit((Ztr - mu) / sd, subj_tr)
    return dict(mu=mu, sd=sd, lda=lda, subs=list(lda.classes_))


def lda_stream(model, Zsess, beta):
    lp = model["lda"].predict_log_proba((Zsess - model["mu"]) / model["sd"])
    acc = beta * np.cumsum(lp, 0); acc -= acc.max(1, keepdims=True); p = np.exp(acc); p /= p.sum(1, keepdims=True)
    m = p.max(1, keepdims=True)
    return np.concatenate([p * m, 1 - m], 1)


# ------------------------------------------------------------------------------------------------- configs
HG_SPACES = [dict(d=d, ridge=r) for d in (10, 20, 40) for r in (0.1, np.inf)]
HG_UNSEEN = ("near", "centre")
HG_A = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5)
HG_A_NEAR = (0.1, 0.2, 0.35, 0.5, 0.7)        # 'near' needs alpha < nu (a >= 1 makes seen and unseen hypotheses coincide)
LDA_BETAS = (0.1, 0.3, 1.0)
FEATURES = {"hg": ["acorr", "acov", "cov"], "ldaprod": ["acorr", "cov"]}
PI_U = 0.5


def cfg_name(method, feature, cfg):
    return method + "_" + feature + "_" + "_".join(f"{k}{v}" for k, v in cfg.items())


def parse_cfg(name):
    """Inverse of cfg_name: 'hg_acorr_d20_ridge0.1_unseennear_a0.5' -> (method, feature, cfg)."""
    parts = name.split("_"); method, feature = parts[0], parts[1]; cfg = {}
    for p in parts[2:]:
        for k in ("ridge", "unseen", "beta", "d", "a"):
            if p.startswith(k):
                v = p[len(k):]; cfg[k] = v if k == "unseen" else (float(v) if k != "d" else int(v)); break
    return method, feature, cfg


# ------------------------------------------------------------------------------------------------- streams
def stream_all(M, F, feature, tr, te, method, cfgs, rnd_name, extra=None):
    """Fit on rows tr, stream the sessions of rows te for every cfg; returns per-window tables."""
    Z = F[feature]; rows, sess, subj = stream_order(M, te); tabs = []
    if method == "hg":
        spaces = {}
        for cfg in cfgs:
            key = (cfg["d"], cfg["ridge"])
            if key not in spaces: spaces[key] = fit_hg(Z[tr], M.subject.values[tr], cfg["d"], cfg["ridge"], stream_pos(M, tr))
    for cfg in cfgs:
        if method == "hg":
            model = spaces[(cfg["d"], cfg["ridge"])]; stream = lambda Zs: hg_stream(model, Zs, cfg["a"], cfg["unseen"], PI_U)
        else:
            model = fit_lda(Z[tr], M.subject.values[tr]); stream = lambda Zs: lda_stream(model, Zs, cfg["beta"])
        probs = np.zeros((len(rows), len(model["subs"]) + 1), np.float32)
        for s in np.unique(sess):
            ii = np.flatnonzero(sess == s); probs[ii] = stream(Z[rows[ii]])
        subs = list(model["subs"]); true = np.array([subs.index(x) if x in subs else len(subs) for x in subj])
        T = session_table(dict(rows=rows, subjects=np.array(subs), probs=probs, sess=sess, true=true, subj=subj), rnd_name)
        T["config"] = cfg_name(method, feature, cfg); T["method"] = method; T["feature"] = feature
        if method == "hg": T["nu"] = model["nu"]; T["su2"] = model["su2"]; T["c"] = model["c"]
        if extra: [T.__setitem__(k, v) for k, v in extra.items()]
        tabs.append(T)
    return pd.concat(tabs, ignore_index=True)


def run_round(M, F, rnd, method, cfg, feature):
    """Posteriors of one round's test stream for one config: dict(rows, subjects, probs, sess, true, subj)."""
    tr, te = round_sets(M, rnd); Z = F[feature]
    if method == "hg":
        model = fit_hg(Z[tr], M.subject.values[tr], cfg["d"], cfg["ridge"], stream_pos(M, tr)); stream = lambda Zs: hg_stream(model, Zs, cfg["a"], cfg["unseen"], PI_U)
    else:
        model = fit_lda(Z[tr], M.subject.values[tr]); stream = lambda Zs: lda_stream(model, Zs, cfg["beta"])
    rows, sess, subj = stream_order(M, te); probs = np.zeros((len(rows), len(model["subs"]) + 1), np.float32)
    for s in np.unique(sess):
        ii = np.flatnonzero(sess == s); probs[ii] = stream(Z[rows[ii]])
    subs = list(model["subs"]); true = np.array([subs.index(x) if x in subs else len(subs) for x in subj])
    return dict(rows=rows, subjects=np.array(subs), probs=probs, sess=sess, true=true, subj=subj, model=model)


# ------------------------------------------------------------------------------------------------- metrics
def session_table(res, rnd):
    """One row per test window: round, sess, subject, seen, t, top1, p_true, p_unseen, route."""
    K = len(res["subjects"]); p = res["probs"]; rows = []
    for s in np.unique(res["sess"]):
        ii = np.flatnonzero(res["sess"] == s); true = res["true"][ii[0]]; seen = true < K
        rows.append(pd.DataFrame(dict(round=rnd, sess=s, subject=res["subj"][ii[0]], seen=seen, t=np.arange(1, len(ii) + 1),
                                      top1=p[ii, :K].argmax(1) == true, p_true=p[ii, true] if seen else np.nan,
                                      p_unseen=p[ii, K], route=(p[ii, :K].max(1) > p[ii, K]) if seen else (p[ii, K] >= p[ii, :K].max(1)))))
    # route (seen): the true participant is the argmax AND beats 'unseen'; (unseen): 'unseen' >= every participant
    out = pd.concat(rows, ignore_index=True); out.loc[out.seen, "route"] &= out.loc[out.seen, "top1"]
    return out


def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def metrics(T):
    """Metrics over a window table (possibly restricted to a subset of sessions)."""
    T = T.copy(); T.loc[T.seen, "route"] = T.loc[T.seen, "top1"] & (T.loc[T.seen, "p_true"] > T.loc[T.seen, "p_unseen"])
    T.loc[~T.seen, "route"] = T.loc[~T.seen, "route"] | (T.loc[~T.seen, "p_unseen"] >= 0.5 - 1e-6)
    S, Un = T[T.seen], T[~T.seen]; m = {}
    for t in TS + ["all"]:
        s = S if t == "all" else S[S.t == t]; u = Un if t == "all" else Un[Un.t == t]
        m[f"top1@{t}"] = s.top1.mean(); m[f"ptrue@{t}"] = s.p_true.mean()
        m[f"auroc@{t}"] = auroc(u.p_unseen.values, s.p_unseen.values)
        m[f"pu_unseen@{t}"] = u.p_unseen.mean(); m[f"pu_seen@{t}"] = s.p_unseen.mean()
        m[f"route_seen@{t}"] = s.route.mean(); m[f"route_unseen@{t}"] = u.route.mean()
        m[f"route@{t}"] = pd.concat([s, u]).route.mean(); m[f"route_bal@{t}"] = 0.5 * (s.route.mean() + u.route.mean())
    m["n_seen_sess"] = S.groupby(["round", "sess"]).ngroups; m["n_unseen_sess"] = Un.groupby(["round", "sess"]).ngroups
    return m


# ------------------------------------------------------------------------------------------------- sweep
def _cfgs(method):
    if method == "hg": return [dict(**s, unseen=u, a=a) for s in HG_SPACES for u in HG_UNSEEN for a in (HG_A_NEAR if u == "near" else HG_A)]
    return [dict(beta=b) for b in LDA_BETAS]


def _sweep_round(args):
    M, F, rnd = args; tr, te = round_sets(M, rnd); real, proxy = [], []
    for method, feats in FEATURES.items():
        for feature in feats:
            cfgs = _cfgs(method)
            real.append(stream_all(M, F, feature, tr, te, method, cfgs, rnd["round"]))
            # within-session proxy: runs 1-3 -> runs 4-6 (same day) as 'seen'; LOPO late runs as 'unseen'
            early = tr[M.run.values[tr] <= 3]; late = tr[M.run.values[tr] >= 4]; subs = sorted(set(M.subject.values[tr]))
            proxy.append(stream_all(M, F, feature, early, late, method, cfgs, rnd["round"], dict(held="")))
            for h in subs:
                e = early[M.subject.values[early] != h]; l = late[M.subject.values[late] == h]
                proxy.append(stream_all(M, F, feature, e, l, method, cfgs, rnd["round"], dict(held=h)))
    print(rnd["round"], "done", flush=True)
    return pd.concat(real, ignore_index=True), pd.concat(proxy, ignore_index=True)


def sweep(M, F, rounds, workers=9):
    with Pool(workers) as pool: res = pool.map(_sweep_round, [(M, F, r) for r in rounds])
    real = pd.concat([r[0] for r in res], ignore_index=True); proxy = pd.concat([r[1] for r in res], ignore_index=True)
    real.to_csv(OUT / "sweep_real.csv", index=False); proxy.to_csv(OUT / "sweep_proxy.csv", index=False)
    return real, proxy


def in_grid(name):
    method, feature, cfg = parse_cfg(name)
    return method != "hg" or cfg["unseen"] != "near" or cfg["a"] in HG_A_NEAR


def load_sweep():
    real, proxy = pd.read_csv(OUT / "sweep_real.csv"), pd.read_csv(OUT / "sweep_proxy.csv")
    keep = {c for c in real.config.unique() if in_grid(c)}
    return real[real.config.isin(keep)], proxy[proxy.config.isin(keep)]


# ------------------------------------------------------------------------------------------------- selection
def subset(T, seen_subject=None, exclude_subject=None):
    """Seen sessions of one participant + unseen sessions (optionally excluding another participant's sessions)."""
    keep = np.ones(len(T), bool)
    if seen_subject is not None: keep &= ~T.seen | (T.subject == seen_subject)
    if exclude_subject is not None: keep &= ~(~T.seen & (T.subject == exclude_subject))
    return T[keep]


OBJ = "route_bal@all"


def select(Tm, Pm):
    """Tm / Pm: real / proxy tables of ONE method-feature.  Returns the config chosen on all data, on P04 only
    (P10's sessions excluded), on P10 only, and by the within-session proxy (no later sessions used at all)."""
    out = {}
    for name, sub in [("all", Tm), ("P04", subset(Tm, "P04", "P10")), ("P10", subset(Tm, "P10", "P04"))]:
        sc = {c: metrics(g)[OBJ] for c, g in sub.groupby("config")}
        out[name] = max(sc, key=lambda c: (sc[c], c)); out[name + "_score"] = sc[out[name]]
    sc = {c: metrics(g)[OBJ] for c, g in Pm.groupby("config")}
    out["proxy"] = max(sc, key=lambda c: (sc[c], c)); out["proxy_score"] = sc[out["proxy"]]
    return out


def heldout(Tm, sel):
    """Config tuned on P04 -> P10's seen sessions + unseen sessions (P04's excluded); and vice versa; and their mean."""
    folds = [metrics(subset(Tm[Tm.config == sel[a]], b, a)) for a, b in [("P04", "P10"), ("P10", "P04")]]
    return pd.DataFrame(folds).mean(numeric_only=True).to_dict(), folds


KEYS = [f"top1@{t}" for t in TS + ["all"]] + ["ptrue@all"] + [f"auroc@{t}" for t in TS + ["all"]] + \
       ["pu_unseen@all", "pu_seen@all", "route_seen@all", "route_unseen@all", "route@all", "route_bal@all"]


def fmt(m, keys=KEYS):
    return " | ".join("-" if (isinstance(m[k], float) and np.isnan(m[k])) else (f"{m[k]:.3f}" if isinstance(m[k], (float, np.floating)) else str(m[k])) for k in keys)


def selection_report(real, proxy):
    lines = ["# Selection tables (generated by `python backbone/xident.py select`)", "",
             f"Objective for every selection: `{OBJ}` = mean of routing accuracy on seen windows and on unseen windows.",
             "held-out = config tuned on P04 evaluated on P10's later sessions + unseen sessions other than P04's, and vice versa (mean of the two folds).", ""]
    summary = []
    for method, feats in FEATURES.items():
        for feature in feats:
            Tm = real[(real.method == method) & (real.feature == feature)]; Pm = proxy[(proxy.method == method) & (proxy.feature == feature)]
            sel = select(Tm, Pm); ho, folds = heldout(Tm, sel)
            lines += [f"## {method} / {feature}", "",
                      f"- tuned on all: `{sel['all']}` ({OBJ} = {sel['all_score']:.3f})",
                      f"- tuned on P04: `{sel['P04']}` ({sel['P04_score']:.3f}); tuned on P10: `{sel['P10']}` ({sel['P10_score']:.3f})",
                      f"- within-session proxy choice: `{sel['proxy']}` (proxy {OBJ} = {sel['proxy_score']:.3f})", "",
                      "| setting | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 1),
                      "| tuned-all | " + fmt(metrics(Tm[Tm.config == sel['all']])) + " |",
                      "| held-out mean | " + fmt(ho) + " |",
                      "| fold P04->P10 | " + fmt(folds[0]) + " |",
                      "| fold P10->P04 | " + fmt(folds[1]) + " |",
                      "| proxy-tuned | " + fmt(metrics(Tm[Tm.config == sel['proxy']])) + " |", ""]
            summary.append(dict(method=method, feature=feature, sel=sel, tuned=metrics(Tm[Tm.config == sel['all']]), heldout=ho, folds=folds,
                                proxy=metrics(Tm[Tm.config == sel['proxy']])))
    return "\n".join(lines), summary


# ------------------------------------------------------------------------------------------------- final files
def write_final(M, F, rounds, method, feature, cfg, tag):
    for rnd in rounds:
        res = run_round(M, F, rnd, method, cfg, feature)
        assert np.allclose(res["probs"].sum(1), 1, atol=1e-4)
        np.savez_compressed(OUT / f"{tag}_{rnd['round']}.npz", rows=res["rows"].astype(np.int64), subjects=res["subjects"].astype(str),
                            probs=res["probs"].astype(np.float32), config=json.dumps(dict(method=method, feature=feature, **cfg)))


def evaluate_final(M, rounds, tag):
    """Score delivered npz files (rows / subjects / probs) of one tag over the given rounds; returns the window table."""
    tabs = []
    for rnd in rounds:
        z = np.load(OUT / f"{tag}_{rnd['round']}.npz"); rows, subs, P = z["rows"], list(z["subjects"]), z["probs"]
        _, te = round_sets(M, rnd); r2, sess, subj = stream_order(M, te); assert np.array_equal(rows, r2)
        true = np.array([subs.index(x) if x in subs else len(subs) for x in subj])
        tabs.append(session_table(dict(rows=rows, subjects=np.array(subs), probs=P, sess=sess, true=true, subj=subj), rnd["round"]))
    return pd.concat(tabs, ignore_index=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    dataset = sys.argv[-1] if sys.argv[-1] in DATA_DIR and len(sys.argv) > 2 else "proteus"   # optional last argument
    M, F, rounds = load(dataset); OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "sweep":
        sweep(M, F, rounds)
    elif cmd == "select":
        real, proxy = load_sweep(); text, _ = selection_report(real, proxy); (OUT / "selection.md").write_text(text); print(text)
    elif cmd == "final":
        spec = json.loads(sys.argv[2])                                     # ridge may be given as "inf"
        for tag, s in spec.items():
            if "ridge" in s["cfg"]: s["cfg"]["ridge"] = float(s["cfg"]["ridge"])
            write_final(M, F, rounds, s["method"], s["feature"], s["cfg"], tag); print("wrote", tag, dataset)
    elif cmd == "eval":                                                    # python xident.py eval <tag> [dataset]
        tag = sys.argv[2]; T = evaluate_final(M, rounds, tag); m = metrics(T)
        print(json.dumps({k: (None if (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in m.items()}, indent=1))
