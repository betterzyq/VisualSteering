"""Image-component diagnostics with one calibration operating point per detector."""
import numpy as np

from stage5_gate import score_cutoff

SETS = {
    "confidence": [0, 1], "text": [2, 3], "affine": [4], "ridge": [5], "blur": [6],
    "full": [0, 1, 6, 7], "mismatch": [0, 1, 8, 9], "repeat": [0, 1, 10, 11],
}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def matrix(rows, name, model=None):
    raw = np.array([r["x"] for r in rows])[:, SETS[name]]
    if model is None:
        model = {"mean": raw.mean(axis=0).tolist(), "std": np.maximum(raw.std(axis=0), 1e-8).tolist()}
    x = (raw - model["mean"]) / model["std"]
    return np.column_stack([np.ones(len(rows)), x]), model


def estimate(rows, name, strength):
    x, model = matrix(rows, name)
    y = np.array([r["bad"] for r in rows], float)
    if len(np.unique(y)) < 2:
        raise ValueError("Both classes required for detector fitting")
    beta = np.zeros(x.shape[1])
    penalty = strength * np.eye(len(beta))
    penalty[0, 0] = 0
    for iteration in range(60):
        p = sigmoid(x @ beta)
        g = x.T @ (p-y) + penalty @ beta
        h = x.T @ ((p*(1-p))[:, None] * x) + penalty
        delta = np.linalg.solve(h, g)
        beta -= delta
        if np.max(np.abs(delta)) < 1e-8:
            break
    else:
        raise ValueError("Detector failed to converge")
    # Historical risk must retain its signed ordering even for an inverted fit.
    if name in ("affine", "ridge") and beta[1] <= 0:
        beta[1] = 1e-6
        beta[0] = np.log(y.mean()/(1-y.mean()))
    return {**model, "coef": beta.tolist()}


def predict(rows, name, model):
    x, _ = matrix(rows, name, model)
    return sigmoid(x @ np.array(model["coef"]))


def lock(fit, cal, cfg):
    result = {}
    for name in SETS:
        model = estimate(fit, name, cfg["l2"])
        p = predict(cal, name, model)
        y = np.array([r["bad"] for r in cal], bool)
        threshold = score_cutoff(p[~y], cfg["max_fpr"])
        result[name] = {**model, "cutoff": threshold, "calibration": metrics(y, p, threshold, cfg["bins"])}
    return result


def metrics(y, p, threshold, bins):
    y, p = np.asarray(y, bool), np.asarray(p)
    # Group tied scores before evaluating average precision or pairwise concordance.
    _, idx = np.unique(-p, return_inverse=True)
    tp = np.bincount(idx, weights=y)
    fp = np.bincount(idx, weights=~y)
    positives, negatives = int(y.sum()), int((~y).sum())
    auc = ((tp * (negatives - fp.cumsum() + fp/2)).sum() / (positives * negatives)
           if positives and negatives else None)
    ap = (tp * tp.cumsum() / (tp+fp).cumsum()).sum() / positives if positives else None
    ece = np.abs(np.bincount(np.minimum((p*bins).astype(int), bins-1), weights=p-y)).sum()/len(p)
    flags = p > threshold
    return dict(n=len(p), bad=positives, prevalence=float(y.mean()), auroc=auc, auprc=ap, ece=ece,
                threshold=threshold, false_positive=int(flags[~y].sum()), detected=int(flags[y].sum()),
                fpr=float(flags[~y].mean()) if negatives else None,
                tpr=float(flags[y].mean()) if positives else None)


def evaluate(rows, models, cfg):
    if not rows:
        return {}
    y = np.array([r["bad"] for r in rows], bool)
    return {name: metrics(y, predict(rows, name, model), model["cutoff"], cfg["bins"])
            for name, model in models.items()}


def intervals(rows, models, cfg):
    # Paired differences in sensitivity at locked thresholds. Resample both
    # members of each connected component together, including zero-hit clusters.
    bad = np.array([r["bad"] for r in rows], bool)
    ids, ix = np.unique([r["component"] for r in rows], return_inverse=True)
    hits = {name: np.bincount(ix, weights=bad & (predict(rows, name, model) > model["cutoff"]))
            for name, model in models.items()}
    denom = np.bincount(ix, weights=bad)
    rng = np.random.default_rng(cfg["seed"])
    draw = rng.integers(len(ids), size=(cfg["bootstrap"], len(ids)))
    totals = denom[draw].sum(axis=1)
    result = {}
    for ref in ("confidence", "mismatch"):
        delta = hits["full"] - hits[ref]
        values = delta[draw].sum(axis=1)
        valid = totals > 0
        dist = values[valid]/totals[valid]
        result[ref] = dict(clusters=len(ids), valid=len(dist), delta=float(delta.sum()/denom.sum()),
                           ci95=np.quantile(dist, [.025, .975]).tolist())
    return result


def matched(rows, models, cfg):
    pairs = {}
    for i, row in enumerate(rows):
        group = pairs.setdefault((row["component"], row["token"]), {})
        if row["bad"] in group:
            raise ValueError("Duplicate matched side")
        group[row["bad"]] = i
    if not pairs:
        return {}
    if any(len(sides) != 2 for sides in pairs.values()):
        raise ValueError("Incomplete matched-word comparison")
    ids, ix = np.unique([key[0] for key in pairs], return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    draw = rng.integers(len(ids), size=(cfg["bootstrap"], len(ids)))
    total = np.bincount(ix)[draw].sum(axis=1)
    result = {}
    for name, model in models.items():
        p = predict(rows, name, model)
        d = np.array([p[s[True]] - p[s[False]] for s in pairs.values()])
        good = (d > 0).astype(float) + .5 * (d == 0)
        dist = np.bincount(ix, weights=good)[draw].sum(axis=1)/total
        result[name] = dict(pairs=len(d), clusters=len(ids), concordance=float(good.mean()),
                            ci95=np.quantile(dist, [.025, .975]).tolist())
    return result
