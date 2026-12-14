"""Freeze and score the complete MME test set with its two-question grouping."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as digest
from pathlib import Path

from check_stage0 import sha256
from stage1_data import jsonl, load_json, read_jsonl, save_json
from stage5_data import retain
from stage6_score import PROTOCOL, verified_rows


PERCEPTION = ("existence", "count", "position", "color", "posters", "celebrity", "scene", "landmark", "artwork", "OCR")
COGNITION = ("commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning")


def mme_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"], row["question_id"]].append(row)
    if {category for category, _ in groups} != set(PERCEPTION + COGNITION):
        raise ValueError("MME coverage does not include all 14 categories.")
    if any(len(pair) != 2 or len({r["image_id"] for r in pair}) != 1 for pair in groups.values()):
        raise ValueError("Expected exactly two MME questions per category and image.")
    return groups


def prepare_mme(directory):
    import pyarrow.parquet as pq

    cfg = load_json(PROTOCOL)["mme"]
    rows, inventory = [], {}
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg["parquet_sha256"].items():
        path = directory / name
        if sha256(path) != expected:
            raise ValueError(f"MME parquet content differs from the pinned snapshot: {name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=24):
            for source in batch.to_pylist():
                category, question_id = source["category"], source["question_id"]
                blob = source["image"]["bytes"]
                image_sha = digest(blob).hexdigest()
                filename = f"{image_sha}.img"
                if filename not in inventory:
                    target = images / filename
                    if not target.is_file():
                        target.write_bytes(blob)
                    if sha256(target) != image_sha:
                        raise ValueError(f"MME image data changed: {filename}")
                    inventory[filename] = {"sha256": image_sha, "image_id": len(inventory)}
                row = {"id": f"mme:{len(rows)}", "image": filename, "image_id": inventory[filename]["image_id"],
                       "image_sha256": image_sha, "question_id": question_id, "category": category,
                       "text": source["question"].strip(), "label": source["answer"].strip().casefold(),
                       "split": "mme", "task": "qa"}
                if row["label"] not in {"yes", "no"}:
                    raise ValueError(f"Unexpected MME label for {row['id']}.")
                rows.append(row)
    if len(rows) != cfg["expected_rows"]:
        raise ValueError(f"Expected {cfg['expected_rows']} MME rows, got {len(rows)}.")
    groups = mme_groups(rows)
    path = directory / "manifest.jsonl"
    retain(path, jsonl(rows))
    save_json(directory / "images.json", inventory)
    save_json(directory / "prepared.json", {
        "source": cfg, "manifest_sha256": sha256(path), "inventory_sha256": sha256(directory / "images.json"),
        "rows": len(rows), "image_pairs": len(groups), "images": len(inventory),
        "categories": dict(Counter(row["category"] for row in rows)),
    })
    print(f"MME: {len(rows)} questions, {len(groups)} pairs, {len(inventory)} distinct images", flush=True)


def mme_inputs(directory):
    path = directory / "manifest.jsonl"
    prepared = load_json(directory / "prepared.json")
    inventory_path = directory / "images.json"
    if (prepared["source"] != load_json(PROTOCOL)["mme"] or sha256(path) != prepared["manifest_sha256"]
            or sha256(inventory_path) != prepared["inventory_sha256"]):
        raise ValueError("The prepared MME input inventory changed.")
    rows = read_jsonl(path)
    mme_groups(rows)
    return directory, path, load_json(inventory_path), rows


def mme_prediction(row):
    if row["status"] != "ok" or row["refusal"]:
        return "other"
    text = row["answer"].strip().lower().replace(".", "")
    if text in {"yes", "no"}:
        return text
    prefix = text[:4]
    return "yes" if "yes" in prefix else "no" if "no" in prefix else "other"


def mme_score(rows):
    groups = mme_groups(rows)
    by_category = defaultdict(Counter)
    for (category, _), pair in groups.items():
        preds = [mme_prediction(row) for row in pair]
        correct = sum(pred == row["label"] for pred, row in zip(preds, pair))
        by_category[category].update(images=1, correct=correct, both_correct=correct == 2, unknown=preds.count("other"))
    categories = {}
    for category in PERCEPTION + COGNITION:
        counts = by_category[category]
        n = counts["images"]
        acc, acc_plus = counts["correct"] / (2 * n), counts["both_correct"] / n
        categories[category] = {**counts, "unknown": counts["unknown"], "accuracy": acc, "accuracy_plus": acc_plus,
                                "score": 100 * (acc + acc_plus)}
    perception = sum(categories[category]["score"] for category in PERCEPTION)
    cognition = sum(categories[category]["score"] for category in COGNITION)
    return {"perception": perception, "cognition": cognition, "total": perception + cognition,
            "expected": len(rows), "statuses": dict(Counter(row["status"] for row in rows)), "categories": categories}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mme-dir", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.run_dir is None:
        prepare_mme(args.mme_dir.resolve())
        return
    _, manifest_path, _, manifest = mme_inputs(args.mme_dir.resolve())
    directory = args.run_dir.resolve() / "mme"
    methods = {}
    for path in sorted(directory.glob("*/results.jsonl")):
        methods[path.parent.name] = {**mme_score(verified_rows(path, manifest, qa=True)), "result_sha256": sha256(path)}
    if not methods:
        raise ValueError("No complete MME method output files.")
    save_json(directory / "mme-scores.json", {"manifest_sha256": sha256(manifest_path), "methods": methods})
    for name, scores in methods.items():
        print(name, {key: scores[key] for key in ("perception", "cognition", "total", "expected")})


if __name__ == "__main__":
    main()
