"""signed slow-potential features (functions verbatim from backbone/xp_slow.py)."""
import numpy as np
PAIRS = [('F6', 'F5'), ('FC6', 'FC5'), ('C6', 'C5'), ('TP8', 'TP7'), ('F4', 'F3'), ('FC4', 'FC3'), ('C4', 'C3'), ('CP4', 'CP3'), ('P6', 'P5')]
FRONT, BACK = ['AF3', 'AF4'], ['P1', 'P2', 'Pz']; FRONT2, BACK2 = ['F1', 'F2', 'Fz'], ['CP1', 'CP2', 'CPz']
CH = [None]


def bins(X, nb): n, c, t = X.shape; return X.reshape(n, c, nb, t // nb).mean(-1)


def deriv(X):
    ch = CH[0]; ix = lambda n: ch.index(n); m = lambda L: X[:, [ix(n) for n in L]].mean(1)
    return np.stack([X[:, ix(a)] - X[:, ix(b)] for a, b in PAIRS] + [m(FRONT) - m(BACK), m(FRONT2) - m(BACK2), m(FRONT) - m(FRONT2)], 1)


def features(spec, X):
    """spec = dict(kind sl | slg, nb, mode '' | d | m | dm, seg (a, b) | None)."""
    X = X if spec.get("seg") is None else X[..., spec["seg"][0]:spec["seg"][1]]
    Z = bins(deriv(X) if spec["kind"] == "slg" else X, spec["nb"]); mode = spec.get("mode", ""); mu = Z.mean(-1, keepdims=True)
    if mode == "d": Z = Z - mu
    elif mode == "m": Z = mu
    elif mode == "dm": Z = np.concatenate([Z - mu, mu], -1)
    return Z.reshape(len(Z), -1)
