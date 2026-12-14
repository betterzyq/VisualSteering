"""Compare Stage 5 answers, image pairs, and matched actual perturbations."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from check_stage0 import sha256
from run_stage1 import metrics
from stage1_data import load_json, read_jsonl, save_json
from stage2_data import coco_index
from stage5_decode import CONDITIONS
from stage5_gate import cohort


SYNONYMS_SHA = "b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2"
# The text matches only explicit inability to answer and explicit uncertainty.
REFUSAL = re.compile(r"(?i)^(?:no[,. ]+)?(?:i (?:can(?:not|'t|’t)|am unable|do not know)|i['’]m (?:unable|not sure))\b")
WORDS = re.compile(r"[a-z0-9]+")


def phrase(value):
    return tuple(WORDS.findall(value.casefold()))


def lexicon(synonyms, names):
    canonical = {phrase(name): category for category, name in names.items()}
    alternatives = defaultdict(set)
    for line in synonyms.splitlines():
        variants = [phrase(word) for word in line.split(",")]
        group = canonical.get(variants[0])
        if group is None:
            group = next((canonical[word] for word in variants if word in canonical), None)
        if group is not None:
            for alias in variants:
                if alias:
                    alternatives[alias].add(group)
    for alias, code in canonical.items():
        alternatives[alias].add(code)

    def plural(word):
        irregular = {
            "person": "people", "man": "men", "woman": "women", "child": "children",
            "mouse": "mice", "sheep": "sheep",
        }
        if word in irregular:
            return irregular[word]
        if word.endswith(("s", "sh", "ch", "x", "z")):
            return word + "es"
        if word.endswith("y") and not word.endswith(("ay", "ey", "oy", "uy", "iy")):
            return word[:-1] + "ies"
        return word + "s"

    for alias, codes in list(alternatives.items()):
        alternatives[(*alias[:-1], plural(alias[-1]))].update(codes)
    unique = {alias: next(iter(codes)) for alias, codes in alternatives.items() if len(codes) == 1}
    return {**unique, **canonical}


def mentioned(description, labels):
    words = phrase(description)
    width = max(map(len, labels))
    hits = set()
    idx = 0
    while idx < len(words):
        for length in range(min(width, len(words) - idx), 0, -1):
            key = words[idx:idx + length]
            if key in labels:
                hits.add(labels[key])
                idx += length
                break
        else:
            idx += 1
    return hits


def ratio(c, n):
    return c / n if n else None


def mean(values):
    return float(np.mean(values)) if len(values) else None


def clean(row):
    if row["task"] == "qa" and row["status"] == "ok":
        refusal = bool(REFUSAL.search(row["answer"].strip()))
        return {**row, "refusal": refusal, "prediction": "unknown" if refusal else row["prediction"]}
    return {**row, "refusal": False}


def qa_summary(rows, reference):
    result = metrics(rows)
    improved = regressed = correct = incorrect = 0
    margins, shifts = [], []
    for row in rows:
        baseline = reference[row["id"]]
        was = baseline["status"] == "ok" and baseline["prediction"] == row["label"]
        now = row["status"] == "ok" and row["prediction"] == row["label"]
        correct += was
        incorrect += not was
        improved += not was and now
        regressed += was and not now
        if "yes_no_logit_margin" in row:
            margins.append(row["yes_no_logit_margin"])
            shifts.append(row["yes_no_logit_margin"] - baseline["yes_no_logit_margin"])
    refusals = sum(row["refusal"] for row in rows)
    result.update(
        baseline_correct=correct, baseline_incorrect=incorrect,
        corrected=improved, corrupted=regressed,
        correction_rate=ratio(improved, incorrect), corruption_rate=ratio(regressed, correct),
        refusals=refusals, other_unparseable=result["unparseable"] - refusals,
        logit_margin_mean=mean(margins), paired_logit_margin_shift=mean(shifts),
    )
    return result


def pair_summary(rows, all_pairs, reference):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["pair_id"]][row["label"]] = row
    correct = flips = reverse = complete = unknown = refusals = failures = rescued = spoiled = 0
    margin_gaps = []
    for sides in grouped.values():
        if len(sides) != 2:
            continue
        complete += 1
        yes, no = sides["yes"], sides["no"]
        if yes["status"] != "ok" or no["status"] != "ok":
            failures += 1
            continue
        margin_gaps.append(yes["yes_no_logit_margin"] - no["yes_no_logit_margin"])
        if yes["refusal"] or no["refusal"]:
            refusals += 1
        elif "unknown" in (yes["prediction"], no["prediction"]):
            unknown += 1
        good = yes["prediction"] == "yes" and no["prediction"] == "no"
        previously_good = reference[yes["id"]]["prediction"] == "yes" and reference[no["id"]]["prediction"] == "no"
        correct += good
        rescued += good and not previously_good
        spoiled += previously_good and not good
        forward = {yes["prediction"], no["prediction"]} == {"yes", "no"}
        reverse += forward and not good
        flips += forward
    return {
        "pairs": complete, "missing_from_subset": all_pairs - complete, "failed_pairs": failures,
        "unparseable_pairs": unknown, "refusal_pairs": refusals, "both_correct": correct,
        "both_correct_rate": ratio(correct, complete), "correct_flip_rate": ratio(correct, complete),
        "any_yes_no_flip": flips, "wrong_direction_flip": reverse,
        "corrected_pairs": rescued, "corrupted_pairs": spoiled,
        "mean_positive_minus_negative_logit_margin": mean(margin_gaps),
    }


def caption_summary(rows, reference, truth, labels):
    pairs = []
    for row in rows:
        categories = truth[row["image_id"]]
        caption = row.get("answer", "")
        baseline = reference[row["id"]].get("answer", "")
        hits = mentioned(caption, labels) & categories
        old = mentioned(baseline, labels) & categories
        pairs.append({
            "id": row["id"], "matched": len(hits), "annotated": len(categories),
            "original_matched": len(old), "words": len(phrase(caption)), "empty": not caption.strip(),
            "original_words": len(phrase(baseline)),
        })
    true_count = sum(row["annotated"] for row in pairs)
    aligned = sum(row["matched"] for row in pairs)
    old_aligned = sum(row["original_matched"] for row in pairs)
    return {
        "expected": len(rows), "failed": sum(row["status"] != "ok" for row in rows),
        "empty": sum(row["empty"] for row in pairs), "mentioned_true": aligned,
        "annotated_categories": true_count, "object_recall": ratio(aligned, true_count),
        "paired_object_recall_change": ratio(aligned - old_aligned, true_count),
        "mean_words": mean([row["words"] for row in pairs]),
        "paired_word_count_change": mean([row["words"] - row["original_words"] for row in pairs]),
        "per_image": pairs,
    }


def actual_trigger_rates(rows, reference):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "qa":
            groups[cohort(reference[row["id"]])].append(row)
    result = {}
    for name, subset in groups.items():
        trace = [row.get("trace", []) for row in subset]
        first = sum(bool(steps and steps[0]["actual_trigger"]) for steps in trace)
        any_step = sum(any(step["actual_trigger"] for step in steps) for steps in trace)
        result[name] = {"count": len(subset), "prefill_applied": first, "any_applied": any_step,
                        "prefill_rate": ratio(first, len(subset)), "any_rate": ratio(any_step, len(subset))}
    return result


def compare(rows, reference, truth, labels, pairs_total, ids=None):
    chosen = rows if ids is None else [row for row in rows if row["id"] in ids]
    by_split = defaultdict(list)
    for row in chosen:
        by_split[row["split"]].append(row)
    return {
        "samples": len(chosen),
        "qa": qa_summary(by_split["qa"], reference),
        "pairs": pair_summary(by_split["pairs"], pairs_total, reference),
        "caption": caption_summary(by_split["caption"], reference, truth, labels),
        "trigger_rates_by_baseline_cohort": actual_trigger_rates(chosen, reference),
        "median_generation_seconds": float(np.median([row["generation_seconds"] for row in chosen if "generation_seconds" in row]))
        if any("generation_seconds" in row for row in chosen) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--revis-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    baseline = load_json(run / "baseline.json")
    decoded = load_json(run / "decode.json")
    if baseline["status"] != "passed" or decoded["status"] != "passed":
        raise ValueError("The held-out generation campaign is incomplete.")
    manifest = read_jsonl(run / "manifest.jsonl")
    reference = {row["id"]: clean(row) for row in read_jsonl(run / "baseline/results.jsonl")}
    pair_count = len({row["pair_id"] for row in manifest if "pair_id" in row})
    source = Path(baseline["signature"]["stage2_dir"])
    upstream = args.revis_dir / "utils/synonyms.txt"
    if sha256(upstream) != SYNONYMS_SHA:
        raise ValueError("The pinned REVIS object vocabulary changed.")
    with ZipFile(load_json(source / "inputs.json")["annotations"]) as archive:
        _, categories, _, truth, _ = coco_index(archive, "train2014")
    labels = lexicon(upstream.read_text(), categories)
    fixed = read_jsonl(run / "matched-prefixes.jsonl")
    common = {row["id"] for row in fixed if row["common_reachable"]}
    matched = {row["id"] for row in fixed if row["matched_norm"]}
    splits = {row["id"]: row["split"] for row in manifest}
    strata = defaultdict(set)
    for row in fixed:
        if row["id"] in matched:
            terms = row["methods"]
            norm = max(terms[name]["actual_norm"] / terms[name]["hidden_norm"] for name in
                       ("image-strict", "mismatch-strict", "random-strict"))
            edges = (0.005, 0.01, 0.02, 0.04)
            bin_name = ("0-.005", ".005-.01", ".01-.02", ".02-.04", ".04+")[int(np.searchsorted(edges, norm))]
            strata[bin_name].add(row["id"])
    outcomes = {}
    cache_builders = {entry["source_sample"] for entry in load_json(run / "basis-index.json").values()}
    latency_ids = {row["id"] for row in manifest if row["split"] == "qa" and row["id"] not in cache_builders}
    for name in ("baseline", *CONDITIONS):
        rows = [clean(row) for row in read_jsonl(run / name / "results.jsonl")]
        if len(rows) != len(manifest) or {r["id"] for r in rows} != set(reference):
            raise ValueError(f"Unexpected {name} coverage.")
        for row in rows:
            old = reference[row["id"]]
            if any(row[key] != old[key] for key in ("prompt_ids_sha256", "pixel_tensor_sha256", "image_sha256")):
                raise ValueError(f"Input identity changed in {name}: {row['id']}.")
            if name in ("image-protected", "mismatch-protected", "random-protected", "unprotected-min"):
                for step in row["trace"]:
                    if step["actual_trigger"] and not all(
                        step["writeback"][key] for key in ("visual_budget_met", "total_budget_met", "boundary_met")
                    ):
                        raise ValueError(f"Unverified writeback in {name}: {row['id']}.")
        outcomes[name] = {
            "full": compare(rows, reference, truth, labels, pair_count),
            "common_prefill": compare(rows, reference, truth, labels, pair_count, common),
            "norm_matched_prefill": compare(rows, reference, truth, labels, pair_count, matched),
            "norm_strata": {
                key: compare(rows, reference, truth, labels, pair_count, ids) for key, ids in sorted(strata.items())
            },
            "cached_qa_latency": {
                "samples": len(latency_ids),
                "median_generation_seconds": float(np.median([
                    row["generation_seconds"] for row in rows if row["id"] in latency_ids
                ])),
                "median_reference_generation_seconds": float(np.median([
                    reference[sample]["generation_seconds"] for sample in latency_ids
                ])),
            },
        }
    report = {
        "vocabulary_sha256": SYNONYMS_SHA, "pair_count": pair_count,
        "fixed_prefix_triggered": len(fixed), "common": len(common), "norm_matched": len(matched),
        "excluded_from_common": ratio(len(fixed) - len(common), len(fixed)),
        "excluded_from_norm_match_of_common": ratio(len(common) - len(matched), len(common)),
        "matched_by_split": dict(Counter(splits[key] for key in matched)),
        "common_ids": sorted(common), "norm_matched_ids": sorted(matched),
        "norm_strata_counts": {key: len(ids) for key, ids in strata.items()},
        "outcomes": outcomes,
    }
    save_json(run / "development-comparison.json", report)
    print(f"Fixed-prefix trigger/common/matched: {len(fixed)}/{len(common)}/{len(matched)}", flush=True)


if __name__ == "__main__":
    main()
