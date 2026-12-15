"""Count natural errors first. Fit and lock on isolated images before validation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from check_stage0 import sha256, git
from stage1_data import load_json, save_json, read_jsonl
from stage5_data import retain
from stage6_score import chair_evaluator, PROTOCOL
from stage8_audit import table
from stage10_pool import verify_pool, CFG
from stage10_stats import evaluate, intervals, lock, matched


def collect(root, number, cfg):
    info = verify_pool(root)
    vocab = {int(k): v for k, v in load_json(root / "vocabulary.json").items()}
    truth = load_json(root / "labels.json")
    hashes = set(load_json(root / "excluded.json"))
    seen = set()
    files, groups, captions = {}, defaultdict(list), []
    for block in range(1, number+1):
        directory = root / str(block)
        file = directory / "results.jsonl"
        meta = load_json(directory / "run.json")
        files[block] = sha256(file)
        if (files[block] != load_json(directory/"coverage.json")["sha256"]
                or sha256(directory/"manifest.jsonl") != meta["data"]["manifest_sha256"]
                or sha256(root/"pool.json") != meta["data"]["pool_sha256"]
                or (not info["smoke"] and meta["dirty"])):
            raise ValueError("Modified block")
        rows = read_jsonl(file)
        frozen = read_jsonl(directory/"manifest.jsonl")
        if len(rows) != len(frozen):
            raise ValueError("Incomplete block")
        for row, expected in zip(rows, frozen):
            if (any(row[k] != v for k, v in expected.items()) or row["status"] != "ok"
                    or row["image_sha256"] in hashes or row["image_id"] in seen):
                raise ValueError(row["id"])
            hashes.add(row["image_sha256"])
            seen.add(row["image_id"])
            label = truth[str(row["image_id"])]
            other = truth[str(row["partner"])]
            base = {k: row[k] for k in ("image_id", "component", "split")}
            natural = []
            for event in row["caption"]["events"]:
                if event["token"] != row["caption"]["ids"][event["position"]]:
                    continue
                obj = vocab[event["token"]]["label"]
                natural.append({**base, **event, "label": obj, "bad": obj not in label["union"]})
            groups["caption"].extend(natural)
            captions.append({**base, **row["caption"], "natural": natural})
            for event in row["word"]["events"]:
                obj = vocab[event["token"]]["label"]
                term = {"airplane": "plane", "dining table": "table", "tv": "television",
                        "cell phone": "phone"}.get(obj, obj)
                if vocab[event["token"]]["word"] != term:
                    continue
                if ((obj in label["instances"] and obj not in other["union"])
                        or (obj in other["instances"] and obj not in label["union"])):
                    groups["word"].append({**base, **event, "label": obj, "bad": obj not in label["union"]})
            for event in row["qa"]["events"]:
                guess = row["qa"]["prediction"]
                groups["qa"].append({**base, **event, "label": label["target"],
                                     "prediction": guess, "bad": guess != label["answer"]})
    return files, groups, captions


def slices(rows, cfg):
    held = cfg["held_out"]
    return {part: [r for r in rows if r["split"] == part and r["label"] not in held]
            for part in ("fit", "calibration", "validation")} | {
        "held": [r for r in rows if r["split"] == "validation" and r["label"] in held]}


def coverage(captions, root, source, revis):
    evaluator, _, _ = chair_evaluator(revis, Path(load_json(source/"inputs.json")["annotations"]),
                                     root / "annotations", [], load_json(PROTOCOL)["chair"])
    vocab = {int(k): v for k, v in load_json(root/"vocabulary.json").items()}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(load_json(source/"inputs.json")["model_dir"], local_files_only=True)
    truth = load_json(root/"labels.json")
    counts = Counter()
    for row in captions:
        if row["split"] != "validation":
            continue
        words, labels = evaluator.caption_to_words(row["answer"])
        allowed = Counter(r["label"] for r in row["natural"])
        for word, label in zip(words, labels):
            counts["chair_mentions"] += 1
            if allowed[label]:
                counts["eligible_mentions"] += 1
                allowed[label] -= 1
            elif " " in word:
                counts["multiword"] += 1
            elif len(tok.encode(word, add_special_tokens=False)) > 1:
                counts["subword"] += 1
            else:
                counts["lexicon_or_boundary"] += 1
        counts["unmatched_detector"] += sum(allowed.values())
        counts.update(images=1, replay_changes=row.get("replay_changes", 0), steps=len(row["ids"]))
        for token, options in zip(row["ids"], row["topk"]):
            if token == tok.eos_token_id:
                continue
            counts["continuations"] += 1
            counts["eligible_in_topk"] += any(t in vocab for t in options)
        for event in row["natural"]:
            top = row["topk"][event["position"]]
            counts["natural"] += 1
            counts["emitted_in_topk"] += event["token"] in top
            if event["bad"]:
                counts["unsupported"] += 1
                counts["supported_alternative_topk"] += any(
                    t in vocab and vocab[t]["label"] in truth[str(row["image_id"])]["union"] for t in top)
    return dict(counts)


def score(root, groups, cfg, models, folder):
    cap, word, qa = [slices(groups[k], cfg) for k in ("caption", "word", "qa")]
    outputs = {}
    for key, rows, task in (("natural", cap["validation"], "caption"), ("held", cap["held"], "caption"),
                            ("neutral", word["validation"], "caption"), ("neutral_held", word["held"], "caption"),
                            ("yes", [r for r in qa["validation"] if r["prediction"] == "yes"], "qa"),
                            ("no", [r for r in qa["validation"] if r["prediction"] == "no"], "qa")):
        outputs[key] = evaluate(rows, models[task], cfg)
    table(folder / "metrics.csv", [dict(task=k, score=name, **s) for k, metrics in outputs.items()
                                  for name, s in metrics.items()])
    pair = matched(word["validation"], models["caption"], cfg)
    held = matched(word["held"], models["caption"], cfg)
    table(folder / "matched.csv", [dict(subset=k, score=name, **r) for k, entries in
          (("primary", pair), ("held", held)) for name, r in entries.items()])
    freq = Counter(r["token"] for r in cap["fit"])
    subgroups = []
    for group, rows in (("natural", cap["validation"]), ("matched", word["validation"])):
        for label in sorted({r["label"] for r in rows}):
            subset = [r for r in rows if r["label"] == label]
            subgroups.append(dict(group=group, kind="category", level=label,
                                  **evaluate(subset, models["caption"], cfg)["full"]))
        for bin_name, lo, hi in (("rare", 0, 10), ("medium", 10, 50), ("frequent", 50, float("inf"))):
            subset = [r for r in rows if lo <= freq[r["token"]] < hi]
            if subset:
                subgroups.append(dict(group=group, kind="fit_frequency", level=bin_name,
                                      **evaluate(subset, models["caption"], cfg)["full"]))
    table(folder / "strata.csv", subgroups)
    contrasts = intervals(cap["validation"], models["caption"], cfg)
    primary = outputs["natural"]["full"]
    gates = dict(enough_errors=primary["bad"] >= cfg["target_unsupported"],
                 supported_fpr=primary["fpr"] <= cfg["max_fpr"], detected=primary["tpr"] >= cfg["min_recall"],
                 better_than_confidence=contrasts["confidence"]["ci95"][0] > 0,
                 better_than_mismatch=contrasts["mismatch"]["ci95"][0] > 0,
                 same_word=bool(pair and pair["full"]["ci95"][0] > .5))
    return dict(metrics=outputs, matched=pair, matched_held=held, sensitivity_deltas=contrasts, gates=gates,
                decision="continue" if all(gates.values()) else "stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--block", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=("count", "lock", "evaluate"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--revis", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = load_json(CFG)
    files, groups, captions = collect(root, args.block, cfg)
    folder = root / "evaluation"
    primary = slices(groups["caption"], cfg)
    count = sum(r["bad"] for r in primary["validation"])
    if args.mode == "count":
        print(count)
        return
    if count < cfg["target_unsupported"] and args.block < cfg["blocks"]:
        raise ValueError("Continue prespecified event accrual first")
    if args.mode == "lock":
        models = {}
        for task in ("caption", "qa"):
            data = slices(groups[task], cfg)
            models[task] = lock(data["fit"], data["calibration"], cfg)
        retain(folder/"lock.json", json.dumps(dict(models=models, files=files, config=cfg, commit=git("rev-parse","HEAD")),
                                              sort_keys=True, indent=2)+"\n")
        print("Operating points locked")
        return
    locked = load_json(folder/"lock.json")
    if {int(k): v for k, v in locked["files"].items()} != files or cfg != locked["config"]:
        raise ValueError("Changed inputs after calibration")
    results = score(root, groups, cfg, locked["models"], folder)
    results.update(commit=git("rev-parse","HEAD"), locked_sha256=sha256(folder/"lock.json"),
                   blocks=args.block, coverage=coverage(captions, root, args.source, args.revis),
                   samples={key:{k: {"n":len(rows), "bad":sum(r["bad"] for r in rows)} for k,rows in
                                  slices(data,cfg).items()} for key,data in groups.items()})
    save_json(folder/"summary.json", results)
    print(results["gates"], results["decision"])


if __name__ == "__main__":
    main()
