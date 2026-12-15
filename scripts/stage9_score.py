"""Evaluate train2014 trajectories and calibrate constant EOS controls on development data."""
import argparse
from collections import Counter
from pathlib import Path
import json
from statistics import mean

import numpy as np
from transformers import AutoTokenizer

from check_stage0 import git, sha256
from stage1_data import load_json, read_jsonl, save_json
from stage6_score import PROTOCOL, caption_result, chair_evaluator
from stage6_metrics import paired_intervals, pair_result, parsed
from stage8_audit import table
from stage9_data import CONFIG


def ground_truth(source, revis, folder, ids):
    data = load_json(source / "inputs.json")
    archive = Path(data["annotations"])
    if sha256(archive) != data["config"]["sources"]["coco_annotations_sha256"]:
        raise ValueError("Annotations differ")
    evaluator, _, info = chair_evaluator(revis, archive, folder / "annotations", ids, load_json(PROTOCOL)["chair"])
    # Stage 6 constructed denominators on val2014. Rebuild them on train2014.
    with (folder / "annotations/instances_train2014.json").open() as stream:
        train = json.load(stream)
    categories = {c["id"]: evaluator.inverse_synonym_dict[c["name"]] for c in train["categories"]}
    truth = {i: set() for i in ids}
    for item in train["annotations"]:
        if item["image_id"] in truth:
            truth[item["image_id"]].add(categories[item["category_id"]])
    if not all(truth.values()):
        raise ValueError("Missing training instance labels")
    return evaluator, truth, info


def read_method(directory, manifest):
    path = directory / "results.jsonl"
    check = load_json(directory / "coverage.json")
    if check["sha256"] != sha256(path) or check["rows"] != len(manifest):
        raise ValueError(path)
    rows = read_jsonl(path)
    if len(rows) != len(manifest):
        raise ValueError("Coverage")
    for row, expected in zip(rows, manifest):
        if (row["status"] != "ok" or any(row[k] != v for k, v in expected.items())
                or row["generated_token_ids"] != [s["chosen"] for s in row["steps"]]):
            raise ValueError(row["id"])
    return rows


def stop_ids(row, bias, eos):
    ids = []
    for t in row["steps"]:
        z = t["clean"]
        value = np.float32(z["eos"]) + np.float32(bias)
        other = z["non_eos_logits"][0]
        if value > other or (value == other and eos < z["non_eos"][0]):
            return ids + [eos]
        ids.append(z["non_eos"][0])
    return ids


def first_difference(a, b, eos):
    for x, y in zip(a, b):
        if x != y:
            return "eos" if eos in (x, y) else "content"
    if len(a) != len(b):
        raise ValueError("Unexplained prefix termination")
    return "identical"


def grid(base, author, cfg, tokenizer, evaluator, truth):
    limit = cfg["bias_grid"]
    entries = []
    for bias in np.arange(limit["start"], limit["end"] + .5 * limit["step"], limit["step"]):
        rows = []
        for row in base:
            ids = stop_ids(row, bias, tokenizer.eos_token_id)
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            rows.append({**row, "answer": text, "generated_token_ids": ids})
        values = measures(rows, evaluator, truth)
        entries.append({"bias": float(bias), **values})
    target = measures(author, evaluator, truth)
    biases = {"bias-" + key: min(entries, key=lambda x: (abs(x[key] - target[key]), x["bias"]))["bias"]
              for key in ("recall", "words")}
    return {"biases": biases, "target": target, "curve": entries, "development_only": True}


def measures(rows, evaluator, truth):
    from stage6_score import WORD
    mentions = invalid = n = d = words = 0
    for row in rows:
        i = row["image_id"]
        objects = evaluator.caption_to_words(row["answer"])[1]
        mentions += len(objects)
        invalid += sum(obj not in evaluator.imid_to_objects[i] for obj in objects)
        n += len(set(objects) & truth[i])
        d += len(truth[i])
        words += len(WORD.findall(row["answer"].casefold()))
    return dict(recall=n/d, words=words/len(rows), CHAIRi=invalid/mentions if mentions else None, mentions=mentions)


def trajectory_counts(rows, base, eos):
    divergence = Counter(first_difference(x["generated_token_ids"], y["generated_token_ids"], eos)
                         for x, y in zip(base, rows))
    return dict(first_eos=divergence["eos"], first_content=divergence["content"],
                identical=divergence["identical"], ended=sum(r["generated_token_ids"][-1] == eos for r in rows))


def compare_fixed(baseline, candidate, side, eos):
    counts = Counter()
    changes = []
    for a, b in zip(baseline, candidate):
        if a["generated_token_ids"] != b["generated_token_ids"] or a["pixels_sha256"] != b["pixels_sha256"]:
            raise ValueError("Teacher-forced prefixes differ")
        for x, y in zip(a["steps"], b["steps"]):
            z, w = x["clean"], y[side]
            hook = y["hook"]
            changes.append(w["eos_gap"] - z["eos_gap"])
            counts.update(positions=1, selected=hook["selected"], gate=hook["last_gate"],
                          newly_stopped=z["best"] != eos and w["best"] == eos,
                          continued=z["best"] == eos and w["best"] != eos,
                          non_eos_changed=z["non_eos"][0] != w["non_eos"][0],
                          content_changed=z["best"] != eos and w["best"] != eos and z["best"] != w["best"])
    return {**counts, "mean_gap_change": mean(changes)}

def curve(path, grid, data):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, ax = plt.subplots(figsize=(8.3, 5.2), constrained_layout=True)
    rows = [r for r in grid["curve"] if r["CHAIRi"] is not None]
    ax.plot([r["recall"] for r in rows], [r["CHAIRi"] for r in rows],
            color="#607a99", label="EOS bias sweep", linewidth=1.8)
    for name, marker, color in zip(("baseline", "repo", "stop", "content", "formula", "bias-recall", "bias-words"),
                                   ("o", "s", "x", "+", "1", "v", "^"),
                                   ("#161a26", "#d8760d", "#034b71", "#c52b5a", "#0f9877", "#844ba4", "#ddaa01")):
        row = data[name]
        ax.scatter(row["object_recall"], row["CHAIRi"], marker=marker, label=name, s=75, color=color)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.set(xlabel="Instance category recall", ylabel="CHAIRi", title="COCO train2014  |  100 development images")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.17)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "source", "revis", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    root, folder = args.data.resolve(), args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cfg = load_json(CONFIG)
    original = load_json(root / "run/protocol.json")
    if (original["config"] != cfg or sha256(root / "manifest.jsonl") != original["data"]["manifest_sha256"]
            or original["dirty"] or original["smoke"]):
        raise ValueError("Data or configuration mismatch")
    manifest = read_jsonl(root / "manifest.jsonl")
    captions = [r for r in manifest if r["task"] == "caption"]
    questions = [r for r in manifest if r["task"] == "qa"]
    tokenizer = AutoTokenizer.from_pretrained(load_json(args.source / "inputs.json")["model_dir"], local_files_only=True)
    eos = tokenizer.eos_token_id
    hashes = {}

    def fetch(arm, split="caption"):
        d = root / ("bias" if arm.startswith("bias-") else "run") / split / arm
        rows = read_method(d, captions if split == "caption" else questions)
        hashes[split + "/" + arm] = sha256(d / "results.jsonl")
        return rows

    base, repo = fetch("baseline"), fetch("repo")
    evaluator, truth, source_info = ground_truth(args.source, args.revis, folder, [r["image_id"] for r in base])
    meta = dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                inputs=hashes, protocol=original, scorer=source_info)
    if args.calibrate:
        bias = grid(base, repo, cfg, tokenizer, evaluator, truth)
        table(folder / "curve.csv", bias["curve"])
        save_json(folder / "bias.json", {**bias, "meta": meta})
        print("Selected EOS constants", bias["biases"], "target", bias["target"])
        return
    bias = load_json(folder / "bias.json")
    if bias["meta"]["inputs"] != hashes:
        raise ValueError("Calibration inputs changed")
    results, stats, contributions = {}, {}, {}
    ref = {r["id"]: r for r in base}
    for name in cfg["caption_arms"] + list(bias["biases"]):
        rows = fetch(name)
        for b, r in zip(base, rows):
            if b["prompt_sha256"] != r["prompt_sha256"] or b["pixels_sha256"] != r["pixels_sha256"]:
                raise ValueError("Prompt or image mismatch")
            if name in bias["biases"] and r["generated_token_ids"] != stop_ids(b, bias["biases"][name], eos):
                raise ValueError("Online EOS control differs from bias sweep")
            if name == "off" and b["generated_token_ids"] != r["generated_token_ids"]:
                raise ValueError("Disabled hook diverged")
        m, ids, contributions[name] = caption_result(rows, ref, evaluator, truth)
        results[name] = {"arm": name, **m, **trajectory_counts(rows, base, eos),
                         "mean_distinct": mean(len(set(evaluator.caption_to_words(r["answer"])[1])) for r in rows)}
    for name, terms in contributions.items():
        for other in ("baseline", "repo"):
            if name != other:
                stats[name + " - " + other] = paired_intervals(ids, terms, contributions[other], **cfg["bootstrap"])
    fixed = [{"arm": "repo", **compare_fixed(base, base, "edited", eos)}]
    masks = None
    for arm in ("last", "relative", "recomputed", "random", "formula"):
        rows = fetch("fixed-" + arm)
        mask = [t["hook"]["last_gate"] for r in rows for t in r["steps"]]
        if arm != "formula":
            if masks is not None and mask != masks:
                raise ValueError("Unmatched author gate")
            masks = mask
        fixed.append({"arm": arm, **compare_fixed(base, rows, "edited", eos)})
    qa = []
    for arm in cfg["pair_arms"]:
        rows = [parsed(r) for r in fetch(arm, "pairs")]
        for r in rows:
            step = r["steps"][0]
            score = step["clean"] if arm in ("baseline", "stop") else step["edited"]
            r["yes_no_logit_margin"] = score["yes"] - score["no"]
        if arm == "baseline":
            originals = {r["id"]: r for r in rows}
        metrics, clusters, terms = pair_result(rows, originals)
        if arm == "baseline":
            control = terms
        else:
            stats["qa/" + arm] = paired_intervals(clusters, terms, control, **cfg["bootstrap"])
        qa.append(dict(arm=arm, **metrics, **trajectory_counts(rows, list(originals.values()), eos)))
    table(folder / "captions.csv", list(results.values()))
    table(folder / "pairs.csv", qa)
    table(folder / "fixed.csv", fixed)
    curve(folder / "curve.png", bias, results)
    save_json(folder / "summary.json", {"meta": meta, "paired": stats, "captions": results, "pairs": qa, "fixed": fixed})
    print("Complete", len(results), "caption groups,", len(qa), "paired QA groups")


if __name__ == "__main__":
    main()
