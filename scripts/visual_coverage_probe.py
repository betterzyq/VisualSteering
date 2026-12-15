"""CPU-only nested cross-fitting and paired evaluation of fourth-sentence coverage."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from recall_policy import matrix, measures, summary, key
from visual_coverage_data import (check, sha, read, save, git, CFG, CONFIG_FILE, feature,
                                  load_rows, authorize)

ARMS = ("text", "image", "mismatch")


def folds(component):
    groups = np.unique(component)
    np.random.default_rng(CFG["seed"]).shuffle(groups)
    lookup = {g:i % CFG["folds"] for i,g in enumerate(groups)}
    return np.array([lookup[g] for g in component])


def shuffled(f):
    out = np.empty(len(f), int)
    for j in np.unique(f):
        idx = np.flatnonzero(f == j)
        check(len(idx) > 1, "singleton")
        seq = np.random.default_rng(CFG["seed"]+1+int(j)).permutation(idx)
        out[seq] = np.roll(seq, 1)
    return out


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True), 1e-12)


def ridge(x, y):
    x = unit(x)
    center = x.mean(0)
    z = x-center
    beta = z.T @ np.linalg.solve(z @ z.T + CFG["ridge"]*np.eye(len(y)), y-y.mean(0))
    bias = y.mean(0)-center @ beta
    rare = y.sum(0) < CFG["min_positives"]
    beta[:, rare] = 0
    bias[rare] = (y[:,rare].sum(0)+1)/(len(y)+2)
    return beta, bias


def linear(model, x):
    return (unit(x) @ model[0]+model[1]).clip(0,1)


def remaining(score, mentioned):
    r = score*(1-mentioned)
    return np.stack([r.sum(-1), r.max(-1)], axis=-1)


def nested(x, y, f):
    held = np.empty(y.shape, float)
    for k in np.unique(f):
        test = f == k
        held[test] = linear(ridge(x[~test],y[~test]), x[test])
    return held


def logistic(x, y, n_labels):
    mu, sd = x.mean(0), x.std(0)
    mu[7:7+n_labels] = 0
    sd[7:7+n_labels] = 1
    sd[sd < 1e-9] = 1
    z = np.column_stack([np.ones(len(y)),(x-mu)/sd])
    reg = CFG["logistic_l2"]*np.eye(z.shape[1])
    reg[0,0] = 0
    b = np.zeros(z.shape[1])
    check(0 < y.sum() < len(y), "coverage has one class")
    for _ in range(60):
        p = 1/(1+np.exp(-np.clip(z @ b, -40,40)))
        step = np.linalg.solve((z.T*(p*(1-p))) @ z + reg, z.T @ (p-y)+reg @ b)
        b -= step
        if abs(step).max() < 1e-9:
            return b[1:]/sd, b[0]-mu @ (b[1:]/sd)
    raise ValueError("Logistic fit failed")


def train(x, y, f, text, mentioned, mask, target):
    held = nested(x, y, f)
    z = np.column_stack([text, mentioned])
    own = np.column_stack([z, remaining(held, mentioned)])
    return ridge(x,y), logistic(z[mask],target[mask], y.shape[1]), logistic(own[mask],target[mask], y.shape[1])


def prob(model, z):
    return 1/(1+np.exp(-(z @ model[0]+model[1]).clip(-40,40)))


def infer(models, x, text, mentioned, mask, perm):
    tower, language, joint = models
    out = {k:np.full(len(x), -1.) for k in ARMS}
    ms = {k:np.zeros(len(x)) for k in ARMS}
    for i in np.flatnonzero(mask):
        for name in ARMS:
            start = perf_counter()
            z = np.concatenate([text[i], mentioned[i]])
            if name == "text":
                out[name][i] = prob(language,z)
            else:
                scores = linear(tower, x[i if name=="image" else perm[i]])
                out[name][i] = prob(joint,np.concatenate([z,remaining(scores,mentioned[i])]))
            ms[name][i] = 1000*(perf_counter()-start)
    return out, ms


def predict_fold(x, y, f, text, mentioned, mask, target, k):
    test = f == k
    models = train(x[~test],y[~test],f[~test],text[~test],mentioned[~test],mask[~test],target[~test])
    return infer(models,x[test],text[test],mentioned[test],mask[test],shuffled(f[test]))


def arrays(root, split):
    rows = load_rows(root,split)
    receipt = read(root/split/"extraction.json")
    check(receipt["n"] == len(rows) and receipt["rows"] == sha(root/split/"rows.json"), split)
    vec, timings = zip(*(feature(root, r) for r in rows))
    def column(k):
        return np.asarray([r[k] for r in rows])
    target = np.array([r["four"]["T"] == r["four"]["D"] for r in rows], float)
    return rows, (np.asarray(vec,float),column("y"),folds(column("component")),column("text"),
                  column("mentioned"),column("has4"),target), timings


def decide(rows, pred, cut):
    return [r["four"] if r["has4"] and cut is not None and s >= cut else r["five"]
            for r, s in zip(rows, pred, strict=True)]


def calibrate(rows, pred):
    options = []
    for v in CFG["calibration_grid"]:
        m = summary(rows,decide(rows,pred,v))
        if m["lost"]*100 <= m["D"]:
            options.append((key(m), -(v if v is not None else 2), v))
    return (min(options)[2], True) if options else (None, False)


def policies(rows, pred, thresholds):
    points = {"original":[r["base"] for r in rows],"fixed5":[r["five"] for r in rows]}
    for k in ARMS:
        points[k] = decide(rows, pred[k], thresholds[k])
    points["oracle"] = [r["four"] if r["has4"] and r["four"]["T"] == r["four"]["D"]
                        else r["five"] for r in rows]
    return points


def screen(metrics):
    b = metrics["image"]
    gates = {"less_than_fixed5": b["CHAIRi"] < metrics["fixed5"]["CHAIRi"]}
    for ref in ("fixed5","text","mismatch"):
        m = metrics[ref]
        gates[ref] = b["recall"]-b["CHAIRi"] > m["recall"]-m["CHAIRi"]
    return dict(gates=gates,advance=all(gates.values()))


def resampling(rows,reps):
    groups, ix = np.unique([r["component"] for r in rows], return_inverse=True)
    check((np.bincount(ix)==2).all(), "bad group")
    draws = np.random.default_rng(CFG["seed"]).integers(len(groups),size=(reps,len(groups)))
    w = np.array([np.bincount(a,minlength=len(groups)) for a in draws],float)
    return ix,w


def aggregate(totals):
    m = measures(totals[:,:14])
    for j,k in enumerate(("short_vs5","extra_loss_vs5","supported_loss","supported_loss_vs5","avoided_H_vs5")):
        m[k] = totals[:,14+j]
    m["utility"] = m["recall"]-m["CHAIRi"]
    return m


def summaries(rows, methods, reps):
    ix,w = resampling(rows,reps)
    actual, boot = {}, {}
    for name, points in methods.items():
        extra = []
        for r,p in zip(rows,points,strict=True):
            b, v = r["base"],r["five"]
            extra.append([p["t"]<v["t"],v["T"]-p["T"],b["N"]-b["H"]-p["N"]+p["H"],
                          v["N"]-v["H"]-p["N"]+p["H"],v["H"]-p["H"]])
        mat = np.column_stack([matrix(rows,points),extra])
        subtotal = np.zeros((w.shape[1],mat.shape[1]))
        np.add.at(subtotal,ix,mat)
        actual[name] = {k:v[0].item() for k,v in aggregate(mat.sum(0,keepdims=True)).items()}
        boot[name] = aggregate(w @ subtotal)
    intervals = []
    for name,m in actual.items():
        for ref in (["", "original","fixed5","text","mismatch"] if name == "image" else [""]):
            if ref and ref not in actual:
                continue
            for metric in ("CHAIRi","CHAIRs","recall","utility","shortened","short_vs5","lost",
                           "extra_loss_vs5","supported_loss","supported_loss_vs5","avoided_H_vs5","mean_words"):
                samples = boot[name][metric]-(boot[ref][metric] if ref else 0)
                lo,hi = np.quantile(samples,[.025,.975])
                intervals.append(dict(method=name, reference=ref, metric=metric,
                                      estimate=m[metric]-(actual[ref][metric] if ref else 0),low=lo,high=hi))
    return actual,intervals


def table(path, rows):
    with path.open("x",newline="") as file:
        out = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def diagnostics(rows, data, pred, ms, timings, thresholds, folder):
    mask, y = data[-2:]
    reports = []
    for name in ARMS:
        p = pred[name][mask]
        truth = y[mask].astype(bool)
        diff = p[truth,None]-p[~truth]
        reports.append(dict(method=name, opportunities=len(p), covered=int(truth.sum()),
                            auroc=float(np.mean((np.sign(diff)+1)/2)),
                            brier=float(np.mean((truth-p)**2)),threshold=thresholds[name],
                            stop=int((p>=thresholds[name]).sum()) if thresholds[name] is not None else 0))
    table(folder/"coverage.csv", reports)
    ix,w = resampling(rows,CFG["bootstrap"])
    times = {k:np.array([m[k] for m in timings]) for k in ("prep_ms","tower_ms")}
    times.update({k+"_cpu_ms":v for k,v in ms.items()})
    times["vision_total_ms"] = times["prep_ms"]+times["tower_ms"]
    out = []
    for k,v in times.items():
        include = mask if k.endswith("_cpu_ms") else np.ones(len(mask),bool)
        boot = (w @ np.bincount(ix,weights=v))/(w @ np.bincount(ix,weights=include))
        lo,hi = np.quantile(boot,[.025,.975])
        out.append(dict(stage=k,n=int(include.sum()),mean_ms=v[include].mean(),low=lo,high=hi,
                        p50=np.median(v[include]),p95=np.quantile(v[include],.95)))
    table(folder/"latency.csv",out)


def run(root, mode):
    split = "fit" if mode=="oof" else mode
    authorize(root, split)
    fitrows, fitdata, ft = arrays(root,"fit")
    receipt = dict(commit=git("rev-parse","HEAD"),config=sha(CONFIG_FILE),fit=sha(root/"fit/rows.json"),
                   extraction=sha(root/"fit/extraction.json"))
    folder = root/mode
    check(not (folder/"predictions.json").exists(), "Already evaluated")
    folder.mkdir(exist_ok=True)
    start = perf_counter()
    if mode=="oof":
        rows, data, timings = fitrows, fitdata, ft
        f = data[2]
        pred, ms = [{k:np.empty(len(rows)) for k in ARMS} for _ in range(2)]
        for k in range(CFG["folds"]):
            p,t = predict_fold(*data,k)
            for name in ARMS:
                pred[name][f==k], ms[name][f==k] = p[name],t[name]
        thresholds = {k:CFG["screen_cut"] for k in ARMS}
    else:
        check(read(root/"oof/decision.json")["commit"]==receipt["commit"],"OOF code changed")
        rows, data, timings = arrays(root,split)
        check(not {r["image_id"] for r in rows}&{r["image_id"] for r in fitrows}, "overlap")
        if mode == "validation":
            lock = read(root/"calibration/lock.json")
            check(lock["commit"] == receipt["commit"] and lock["config"] == receipt["config"]
                  and lock["fit"] == receipt["fit"] and lock["extraction"]==receipt["extraction"],"lock")
            receipt["lock"] = sha(root/"calibration/lock.json")
            thresholds = lock["thresholds"]
        models = train(*fitdata)
        pred,ms = infer(models,data[0],data[3],data[4],data[5],shuffled(np.zeros(len(rows),int)))
        if mode=="calibration":
            thresholds = {k:calibrate(rows,pred[k])[0] for k in ("text","image")}
            thresholds["mismatch"] = thresholds["image"]
            receipt["feasible"] = all(calibrate(rows,pred[k])[1] for k in ("text","image"))
    receipt.update(cpu_probe_s=perf_counter()-start,thresholds=thresholds,rows=sha(root/split/"rows.json"))
    points = policies(rows,pred,thresholds)
    scores,intervals = summaries(rows,points,CFG["bootstrap"])
    if mode=="oof":
        check([(scores[k]["H"],scores[k]["N"],scores[k]["T"],scores[k]["D"])
               for k in ("original","fixed5","oracle")] ==
              [(1060,6984,2257,2815),(984,6764,2217,2815),(830,6292,2217,2815)],"Step 1 mismatch")
        receipt.update(screen(scores))
    diagnostics(rows,data,pred,ms,timings,thresholds,folder)
    table(folder/"metrics.csv",[dict(method=k,**m) for k,m in scores.items()])
    table(folder/"intervals.csv",intervals)
    save(folder/"predictions.json",{k:p.tolist() for k,p in pred.items()})
    receipt["files"] = {k:sha(folder/k) for k in
                        ("predictions.json","coverage.csv","latency.csv","metrics.csv","intervals.csv")}
    save(folder/("lock.json" if mode=="calibration" else "decision.json"),receipt)
    print(receipt)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["oof","calibration","validation"])
    parser.add_argument("--root",type=Path,default=Path("/root/autodl-tmp/outputs/visual-coverage-stop"))
    args = parser.parse_args()
    check(not git("status","--porcelain"),"Clean checkout required")
    git("merge-base","--is-ancestor",CFG["base"],"HEAD")
    run(args.root,args.mode)
