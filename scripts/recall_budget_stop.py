"""Run fit bounds, calibration lock, single validation and separate historical check."""
import os
# Limit CPU resources before importing numeric packages.
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from recall_policy import apply, bounds, bootstrap, calibrate, fit, summary
from recall_prefix import (CONFIG, PINS, SUMS, ROOT, cache_row, check, count, inputs,
                           lines, read, sha, verify, load_lexicon)


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def table(path, data):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def ratio(m):
    return Fraction(m["H"], m["N"])


def cache(part, loaded, cfg, folder):
    traces, vocab, tok, chair = loaded
    rows = [cache_row(m, cap, label, tok, chair, vocab, cfg)
            for m, cap, label in traces if m["split"] == part]
    save(folder/(part+".json"), rows)
    print(part, "images", len(rows), "opportunities", sum(len(r["ends"]) for r in rows),
          "no opportunity", sum(not r["ends"] for r in rows), flush=True)
    return rows


def prepare(d, folder, receipt, cfg):
    check(not folder.exists(), "Use a fresh output directory")
    loaded = inputs(d)
    folder.mkdir(parents=True)
    save(folder/"protocol.json", receipt)
    rows = cache("fit", loaded, cfg, folder)
    oracle = bounds(rows, cfg)
    rate = ratio(oracle["original"])
    table(folder/"oracle.csv", [dict(method=k, **m, CHAIRi=float(ratio(m)), recall=m["T"]/m["D"],
                                    improvement=float(rate-ratio(m))) for k, m in oracle.items()])
    print("Fit only", oracle, flush=True)
    if rate-ratio(oracle["global"]) < Fraction(1, 200):
        save(folder/"stop.json", {"reason": "insufficient fit-only headroom"})
        return
    models = {k: fit(rows, float(rate), width, cfg["ridge"]) for k, width in (("A", 7), ("B", 11))}
    cal = cache("calibration", loaded, cfg, folder)
    chosen, simple, grid = calibrate(cal, models, cfg)
    table(folder/"calibration.csv", grid)
    lock = dict(protocol=receipt, rate=float(rate), models=models, chosen=chosen, simple=simple,
                hashes={k: sha(folder/k) for k in ("fit.json", "calibration.json", "oracle.csv", "calibration.csv")})
    save(folder/"lock.json", lock)
    (folder/"lock.sha256").write_text(sha(folder/"lock.json")+"  lock.json\n")
    print("Locked", chosen, simple, sha(folder/"lock.json"))


def validate(d, folder, lock, cfg):
    check(not (folder/"validation.started").exists(), "Single validation already started")
    loaded = inputs(d)
    (folder/"validation.started").touch(exist_ok=False)
    rows = cache("validation", loaded, cfg, folder)
    base = [r["base"] for r in rows]
    check(sum(p["N"] for p in base) == 1818, "Check CHAIR alignment")
    policies = {"original": base}
    for name, v in lock["chosen"].items():
        policies[name] = apply(rows, name, v, lock["models"])
    scores, deltas = bootstrap(rows, policies, lock["simple"], cfg)
    table(folder/"validation.csv", [dict(method=k, **m) for k, m in scores.items()])
    table(folder/"paired.csv", deltas)
    a, b, s = (scores[k] for k in ("original", "B", lock["simple"]))
    gates = dict(one_point=ratio(a)-ratio(b) >= Fraction(1, 100),
                 recall=b["lost"]*100 <= b["D"],
                 half_point=ratio(s)-ratio(b) >= Fraction(1, 200), no_worse=b["T"] >= s["T"])
    verdict = dict(personal=ratio(b) < ratio(a), gates=gates, recommend_compute=all(gates.values()),
                   selected_simple=lock["simple"], lock=sha(folder/"lock.json"),
                   validation=sha(folder/"validation.json"))
    save(folder/"decision.json", verdict)
    print(verdict)


def history(d, folder, lock, cfg):
    """Only replay A and fixed rules. Check historical constants against the pinned curve."""
    import numpy as np
    v = d/"outputs/visualsteering-v2"
    root = v/"stage9"
    verify(d, PINS)
    verify(v/"stage10", SUMS)
    tok, chair = load_lexicon(d, read(v/"stage10/pool.json")["scorer"])
    ann = root/"score/annotations"
    directory = root/"run/caption/baseline"
    path = directory/"results.jsonl"
    expected = read(root/"score/summary.json")["meta"]["inputs"]["caption/baseline"]
    check(read(directory/"coverage.json") == {"rows": 100, "sha256": expected} and sha(path) == expected, path)
    raw = lines(path)
    manifest = [m for m in lines(root/"manifest.jsonl") if m["split"] == "caption"]
    ids = {m["image_id"] for m in manifest}
    check(len(ids) == len(raw) == len(manifest) == 100, "stage9 size")
    truth = {i: set() for i in ids}
    train = read(ann/"instances_train2014.json")
    names = {c["id"]: chair.inverse_synonym_dict[c["name"]] for c in train["categories"]}
    for obj in train["annotations"]:
        if obj["image_id"] in ids:
            truth[obj["image_id"]].add(names[obj["category_id"]])
    del train
    union = {i: v.copy() for i, v in truth.items()}
    for c in read(ann/"captions_train2014.json")["annotations"]:
        if c["image_id"] in ids:
            union[c["image_id"]].update(chair.caption_to_words(c["caption"])[1])
    rows = []
    eos = {x: [] for x in cfg["stage9_bias"]}
    for m, r in zip(manifest, raw):
        i = m["image_id"]
        check(all(r[k] == v for k, v in m.items()) and r["status"] == "ok", i)
        tokens = r["generated_token_ids"]
        check(tokens == [s["chosen"] for s in r["steps"]] == [s["clean"]["best"] for s in r["steps"]], i)
        label = dict(instances=truth[i], union=union[i])
        cap = dict(ids=tokens, answer=r["answer"], topk=None)
        rows.append(cache_row(dict(m, component=i), cap, label, tok, chair, set(), cfg))
        for bias, points in eos.items():
            prefix = []
            for step in r["steps"]:
                z = step["clean"]
                score = np.float32(z["eos"])+np.float32(bias)
                other, word = z["non_eos_logits"][0], z["non_eos"][0]
                if score > other or (score == other and 2 < word):
                    break
                prefix.append(word)
            check(tokens[:len(prefix)] == prefix, i)
            text = tok.decode(prefix).strip()
            points.append(count(text, chair.caption_to_words(text)[1], label, len(prefix)))
    with (root/"score/curve.csv").open() as stream:
        curve = {float(v["bias"]): v for v in csv.DictReader(stream)}
    out = []
    for value, points in [(0., [r["base"] for r in rows]), *eos.items()]:
        m = summary(rows, points)
        ref = curve[value]
        check(m["N"] == int(ref["mentions"]) and m["D"] == 282 and
              all(abs(m[a]-float(ref[b])) < 1e-10 for a, b in
                  [("recall", "recall"), ("CHAIRi", "CHAIRi"), ("mean_words", "words")]), value)
        out.append(dict(method=f"bias_{value}", **m))
    for name in ("sentences", "words", "A"):
        out.append(dict(method=name, **summary(rows, apply(rows, name, lock["chosen"][name], lock["models"]))))
    table(folder/"stage9.csv", out)
    print("Stage 9 matched 100 original sequences and historical EOS points. B not comparable.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "validate", "history"])
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    d, folder = args.root.resolve(), args.output.resolve()
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    cfg = read(CONFIG)
    check(not git("status", "--porcelain"), "Use a clean checkout")
    git("merge-base", "--is-ancestor", cfg["base"], "HEAD")
    check(sha(SUMS) == "c492a5337e0d4635ee9fdd4a4018b2becd4897e43511b46a0d120a8406d573b3", SUMS)
    receipt = dict(commit=git("rev-parse", "HEAD"), config=sha(CONFIG), sums=sha(SUMS), pins=sha(PINS))
    if args.mode == "prepare":
        return prepare(d, folder, receipt, cfg)
    verify(folder, folder/"lock.sha256")
    lock = read(folder/"lock.json")
    check(lock["protocol"] == receipt and all(sha(folder/k) == v for k, v in lock["hashes"].items()),
          "Changed sources or calibration")
    if args.mode == "validate":
        validate(d, folder, lock, cfg)
    else:
        check((folder/"decision.json").exists(), "Validate first")
        history(d, folder, lock, cfg)


if __name__ == "__main__":
    main()
