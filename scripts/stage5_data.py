"""Frozen development inputs and resumable generation for Stage 5."""

from collections import Counter, defaultdict
from pathlib import Path

from check_stage0 import ROOT, sha256
from run_stage1 import parse_answer
from run_stage2 import execute_case, load_inputs, read_tensor, save_tensor
from stage1_data import atomic_write, jsonl, load_json, read_jsonl
from stage4_llava import mismatch_map


CONFIG = ROOT / "configs/stage5.json"


def stage2_artifacts(source):
    inputs = load_inputs(source)
    inventory = load_json(source / "images.json")
    pinned = load_json(ROOT / "configs/stage2-thresholds.json")
    threshold = load_json(source / "thresholds.json")
    if (
        inputs["manifests"] != pinned["manifest_sha256"]
        or inputs["image_inventory_sha256"] != pinned["image_inventory_sha256"]
        or any(pinned.get(key) != value for key, value in threshold.items())
    ):
        raise ValueError("Stage 2 inputs or calibration differ from the frozen upstream run.")
    file = source / threshold["direction_file"]
    if sha256(file) != threshold["direction_sha256"]:
        raise ValueError("The calibrated direction file changed.")
    return inputs, inventory, threshold, read_tensor(file)


def with_metadata(rows, split, inventory):
    return [
        {
            **row, "split": split, "task": "qa" if "label" in row else "caption",
            "image_sha256": inventory[row["image"]]["sha256"],
        }
        for row in rows
    ]


def validate_pairs(rows):
    by_pair = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
    for name, pair in by_pair.items():
        if (
            len(pair) != 2 or {case["label"] for case in pair} != {"yes", "no"}
            or pair[0]["text"] != pair[1]["text"] or pair[0]["image_id"] == pair[1]["image_id"]
        ):
            raise ValueError(f"Unequal questions or invalid sides for {name}.")
    repeated = {str(k): n for k, n in Counter(row["image_id"] for row in rows).items() if n > 1}
    return {"pairs": len(by_pair), "image_reuse": repeated}


def load_development(source, config, inventory):
    paths = {"qa": "development.jsonl", "pairs": "development-pairs.jsonl",
             "caption": "development-captions.jsonl"}
    groups = {
        split: with_metadata(read_jsonl(source / "manifests" / file), split, inventory)
        for split, file in paths.items()
    }
    coverage = validate_pairs(groups["pairs"])
    ids = {row["image_id"] for row in groups["qa"]}
    if coverage["image_reuse"] or not {r["image_id"] for r in groups["pairs"] + groups["caption"]} <= ids:
        raise ValueError("Development pair/description membership differs from the isolated plan.")
    rows = [row for group in groups.values() for row in group]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Development sample IDs must be unique.")
    return rows, mismatch_map((row["image"] for row in rows), config["seed"])


def retain(path, data):
    if path.is_file() and path.read_text() != data:
        raise ValueError(f"The frozen Stage 5 artifact changed: {path.name}")
    if not path.is_file():
        atomic_write(path, data)


def read_case(path, sample):
    if not path.is_file():
        return None
    record = read_tensor(path)
    if any(record[key] != value for key, value in sample.items()):
        raise ValueError(f"Cached result differs from frozen sample {sample['id']}.")
    return record


def run_group(engine, source, samples, inventory, directory, method, *, capture=False, retry=False):
    rows = []
    for index, sample in enumerate(samples, 1):
        file = directory / "cases" / (sample["id"].replace(":", "-") + ".pt")
        row = read_case(file, sample)
        if row is None or (retry and row["status"] != "ok"):
            def generate(request, image):
                output, h = engine.run_sample(request, image, method, capture=capture)
                if request["task"] == "qa":
                    output["prediction"] = parse_answer(output["answer"])
                if capture:
                    output["state"] = h
                return output

            row = execute_case(source, inventory, sample, generate)
            save_tensor(file, row)
        rows.append({key: value for key, value in row.items() if key != "state"})
        if index % 50 == 0 or index == len(samples):
            print(f"{directory.name}: {index}/{len(samples)}", flush=True)
    atomic_write(directory / "results.jsonl", jsonl(rows))
    atomic_write(directory / "failures.jsonl", jsonl(row for row in rows if row["status"] != "ok"))
    return rows
