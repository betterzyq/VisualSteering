"""Fit-only bounds and image-weighted stopping rules for fixed greedy prefixes."""
from fractions import Fraction
import numpy as np


def sums(points):
    return {k: sum(p[k] for p in points) for k in ("H", "N", "T", "D")}


def strict(row):
    b = row["base"]
    return min([b]+[p for p in row["ends"] if p["T"] == b["T"]],
               key=lambda p: (p["H"], -p["N"], p is not b))


def knapsack(groups, budget, a, b):
    """Minimize b*H - a*N, separately keeping all-zero mention paths."""
    dp = {(0, False): (0, 0, 0)}
    for group in groups:
        nxt = {}
        for loss, h, n in group:
            v = b*h-a*n
            for (used, positive), (cost, neg_n, total_h) in dp.items():
                if used+loss <= budget:
                    key = used+loss, positive or n > 0
                    candidate = cost+v, neg_n-n, total_h+h
                    if key not in nxt or candidate < nxt[key]:
                        nxt[key] = candidate
        dp = nxt
    return min((cost, used, h, -neg_n) for (used, positive), (cost, neg_n, h)
               in dp.items() if positive)


def bounds(rows, cfg):
    base = sums([r["base"] for r in rows])
    budget = base["D"]//cfg["budget_denominator"]
    groups = [set((r["base"]["T"]-p["T"], p["H"], p["N"])
                  for p in r["ends"]+[r["base"]]) for r in rows]
    # Distinct fractions with denominators <= max_n differ by at least 1/max_n^2.
    max_n = sum(max(p[2] for p in group) for group in groups)
    grid = max_n*max_n+1
    lo, hi = -1, grid
    while lo+1 < hi:
        mid = (lo+hi)//2
        if knapsack(groups, budget, mid, grid)[0] <= 0:
            hi = mid
        else:
            lo = mid
    _, _, h, n = knapsack(groups, budget, hi, grid)
    cost, loss, h, n = knapsack(groups, budget, h, n)
    if cost != 0:
        raise ValueError("Fractional knapsack certificate failed")
    return {"original": base, "strict": sums(list(map(strict, rows))),
            "global": dict(H=h, N=n, T=base["T"]-loss, D=base["D"])}


def training(rows, rate, width):
    x, y, weights = [], [], []
    for row in rows:
        b = row["base"]
        for p in row["ends"]:
            x.append(p["x"][:width])
            y.append([b["T"]-p["T"], b["H"]-p["H"]-rate*(b["N"]-p["N"])])
            weights.append(1/len(row["ends"]))
    return np.asarray(x), np.asarray(y), np.asarray(weights)


def fit(rows, rate, width, penalty):
    x, y, w = training(rows, rate, width)
    mean = np.average(x, axis=0, weights=w)
    std = np.maximum(np.average((x-mean)**2, axis=0, weights=w)**.5, 1e-10)
    z = (x-mean)/std
    bias = np.average(y, axis=0, weights=w)
    coef = np.linalg.solve((z.T*w) @ z + penalty*np.eye(width), (z.T*w) @ (y-bias))
    return {k: v.tolist() for k, v in dict(mean=mean, std=std, bias=bias, coef=coef).items()}


def predict(x, model):
    z = (np.array(x[:len(model["mean"])])-model["mean"])/model["std"]
    loss, gain = z @ model["coef"] + model["bias"]
    return max(0., loss), gain


def stop(x, name, value, models):
    if value is None:
        return False
    if name in ("sentences", "words"):
        return x[int(name == "sentences")] >= value
    loss, gain = predict(x, models[name])
    return gain > 0 and gain > value*loss


def choose(row, name, value, models):
    for p in row["ends"]:
        if stop(p["x"], name, value, models):
            return p
    return row["base"]


def apply(rows, name, value, models):
    return [choose(r, name, value, models) for r in rows]


def key(v):
    return (Fraction(v["H"], v["N"]) if v["N"] else Fraction(2), -v["T"],
            -(v["N"]-v["H"]), -v["tokens"])


def calibrate(rows, models, cfg):
    base = summary(rows, [r["base"] for r in rows])
    candidates, chosen, selected = [], {}, {}
    for name, grid in cfg["grids"].items():
        best, param = base, None
        for value in grid:
            m = summary(rows, apply(rows, name, value, models))
            eligible = m["lost"]*cfg["budget_denominator"] <= m["D"] and m["N"] > 0
            candidates.append(dict(method=name, parameter=value, eligible=eligible, **m))
            if eligible and key(m)[0] < key(base)[0] and key(m) < key(best):
                best, param = m, value
        chosen[name], selected[name] = param, best
    return chosen, min(("sentences", "words"), key=lambda k: key(selected[k])), candidates


COLUMNS = ["images", "H", "N", "T", "D", "lost", "hallucinated", "words", "empty",
           "zero", "shortened", "tokens", "saved", "new_hallucinated"]


def matrix(rows, points):
    def record(b, p):
        return [1, p["H"], p["N"], p["T"], p["D"], b["T"]-p["T"], p["H"] > 0, p["words"],
                p["empty"], p["N"] == 0, p["t"] < b["t"], p["t"], b["t"]-p["t"],
                b["H"] == 0 and p["H"] > 0]
    return np.array([record(r["base"], p) for r, p in zip(rows, points, strict=True)], dtype=np.int64)


def measures(totals):
    out = dict(zip(COLUMNS, totals.T))
    size = out["images"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out.update(CHAIRi=out["H"]/out["N"], CHAIRs=out["hallucinated"]/size,
                   recall=out["T"]/out["D"], mean_words=out["words"]/size,
                   empty_rate=out["empty"]/size, zero_rate=out["zero"]/size,
                   early_rate=out["shortened"]/size, saved_mean=out["saved"]/size)
    return out


def summary(rows, points):
    return {k: v.item() for k, v in measures(matrix(rows, points).sum(axis=0)).items()}


def bootstrap(rows, policies, simple, cfg):
    groups, ix = np.unique([r["component"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(len(groups), size=(cfg["bootstrap"], len(groups)))
    weights = np.array([np.bincount(d, minlength=len(groups)) for d in draws])
    boot, actual, results = {}, {}, []
    for name, points in policies.items():
        mat = matrix(rows, points)
        subtotal = np.zeros((len(groups), len(COLUMNS)), dtype=np.int64)
        np.add.at(subtotal, ix, mat)
        boot[name] = measures(weights @ subtotal)
        actual[name] = summary(rows, points)
    for ref in ("original", simple, "A"):
        for field in ("CHAIRi", "CHAIRs", "recall", "mean_words", "lost", "early_rate",
                      "saved", "empty_rate", "zero_rate", "new_hallucinated"):
            delta = boot["B"][field]-boot[ref][field]
            valid = delta[np.isfinite(delta)]
            lo, hi = np.quantile(valid, [.025, .975])
            results.append(dict(reference=ref, metric=field, clusters=len(groups), valid=len(valid),
                                difference=actual["B"][field]-actual[ref][field], low=lo, high=hi))
    return actual, results
