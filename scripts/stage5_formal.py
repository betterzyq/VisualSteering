"""Freeze held-out image pairs and launch the pinned formal core generation protocol."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import random
from statistics import median
from zipfile import ZipFile

import torch

from check_stage0 import ROOT, git, sha256
from run_stage2 import execute_case, read_tensor
from stage1_data import SUBSETS, atomic_write, jsonl, load_json, read_jsonl, save_json
from stage2_data import coco_index, image_id, make_pairs, materialize_images
from stage4_llava import mismatch_map
from stage5_data import CONFIG, retain, run_group, stage2_artifacts, validate_pairs, with_metadata
from stage5_decode import CONDITIONS
from stage5_engine import DevelopmentEngine, model_sample


SUITES = (*SUBSETS, "chair", "pairs")
FORMAL_METHODS = {"baseline": "baseline", **CONDITIONS,
                  "image-strict": "image-strict", "affine-fixed": "affine-fixed"}


def prepare_pairs(source, stage5, inputs, existing, config):
    directory = stage5 / "formal-pairs"
    directory.mkdir(exist_ok=True)
    annotation_zip = Path(inputs["annotations"])
    if sha256(annotation_zip) != inputs["config"]["sources"]["coco_annotations_sha256"]:
        raise ValueError("The pinned COCO annotation archive changed.")
    with ZipFile(annotation_zip) as annotations:
        names, categories, present, positive, _ = coco_index(annotations, "val2014")
    excluded = {row["image_id"] for row in existing.values()}
    allowed = sorted((set(names) & positive.keys()) - excluded)
    pool = random.Random(config["formal_pair_seed"]).sample(allowed, config["formal_pair_pool"])
    rows = make_pairs(pool, names, categories, present, positive, config["formal_pair_count"])
    for row in rows:
        row["id"] = row["id"].replace("dev-pair:", "test-pair:", 1)
        row["pair_id"] = row["pair_id"].replace("dev-pair:", "test-pair:", 1)
        row["image"] = f"val2014/{names[row['image_id']]}"
    validation = validate_pairs(rows)
    if excluded & {row["image_id"] for row in rows}:
        raise ValueError("Formal image-pair IDs overlap the existing study pools.")
    archive_path = Path(inputs["image_archives"]["val2014"]["path"])
    if archive_path.stat().st_size != inputs["image_archives"]["val2014"]["bytes"]:
        raise ValueError("COCO val2014 archive size does not match the known source.")
    with ZipFile(archive_path) as val:
        inventory = materialize_images(directory, {"formal-pairs": rows}, val, val)
    hashes = {item["sha256"] for item in inventory.values()}
    overlap = hashes & {row["sha256"] for row in existing.values()}
    if validation["image_reuse"] or None in hashes or overlap or len(hashes) != len(rows):
        raise ValueError("Formal image pairs have overlap, duplicate bytes or missing images.")
    retain(directory / "manifest.jsonl", jsonl(rows))
    retain(directory / "images.json", json.dumps(inventory, sort_keys=True, indent=2) + "\n")
    info = {
        **validation, "images": len(inventory), "seed": config["formal_pair_seed"],
        "candidate_pool": len(pool), "stage2_overlap_ids": 0, "stage2_overlap_sha256": 0,
        "manifest_sha256": sha256(directory / "manifest.jsonl"),
        "inventory_sha256": sha256(directory / "images.json"),
        "cooccurrence_jaccard_median": median(r["scene_jaccard"] for r in rows),
        "source": {"stage2_inputs_sha256": sha256(source / "inputs.json"), "generator_git_sha": git("rev-parse", "HEAD")},
    }
    save_json(directory / "report.json", info)
    print("Held-out pair freeze:", info)


def suite_inputs(suite, source, stage5, inventory):
    if suite == "pairs":
        root = stage5 / "formal-pairs"
        inventory = load_json(root / "images.json")
        path = root / "manifest.jsonl"
        rows = read_jsonl(path)
        validate_pairs(rows)
    elif suite == "chair":
        root = source
        path = root / "manifests/chair-test.jsonl"
        rows = read_jsonl(path)
    else:
        root = source
        path = root / "manifests" / f"coco_pope_{suite}.json"
        rows = [
            {**row, "id": f"{suite}:{row['question_id']}", "image": "val2014/" + row["image"],
             "image_id": image_id(row["image"])}
            for row in read_jsonl(path)
        ]
    rows = with_metadata(rows, suite, inventory)
    return root, path, inventory, rows


def check_formal(source, stage5, inventory, frozen, config, config_path):
    source_hash = sha256(config_path)
    if source_hash != frozen["development_config_sha256"]:
        raise ValueError("Formal settings differ from the frozen protocol.")
    if sha256(stage5 / "gate.pt") != frozen["gate_sha256"]:
        raise ValueError("The frozen gate changed.")
    if sha256(stage5 / "budget-search.json") != frozen["budget_search_sha256"]:
        raise ValueError("The development budget artifact changed.")
    suite_data = {name: suite_inputs(name, source, stage5, inventory) for name in SUITES}
    for name, (_, path, _, rows) in suite_data.items():
        expected = frozen["formal_manifests"][name]
        if sha256(path) != expected["sha256"] or len(rows) != expected["rows"]:
            raise ValueError(f"Formal manifest changed: {name}.")
        if not all(row["image_sha256"] for row in rows):
            raise ValueError(f"Formal suite has missing frozen image metadata: {name}.")
    if sha256(stage5 / "formal-pairs/images.json") != frozen["formal_pair_images_sha256"]:
        raise ValueError("The formal image-pair inventory changed.")
    chosen = frozen["profile"]
    if chosen["rank"] > config["rank"]:
        raise ValueError("Frozen rank exceeds the nested SVD cache.")
    return suite_data


def generate_formal(args, source, stage5, config, inputs, threshold, direction, frozen, data):
    if args.suite is None or args.run_dir is None:
        raise ValueError("Formal inference requires --suite and --run-dir.")
    root, _, inventory, rows = data[args.suite]
    directory = args.run_dir / args.suite
    directory.mkdir(parents=True, exist_ok=True)
    signature = {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                 "freeze_sha256": sha256(args.frozen), "suite": args.suite, "model": inputs["model"]}
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retain(directory / "protocol.json", json.dumps(signature, indent=2, sort_keys=True) + "\n")
        retain(directory / "manifest.jsonl", jsonl(rows))
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        config = {**config, "caption_max_new_tokens": config["formal_caption_max_new_tokens"]}
        mapping = mismatch_map((row["image"] for row in rows), config["seed"])
        retain(directory / "mismatch-map.json", json.dumps(mapping, indent=2, sort_keys=True) + "\n")
        engine = DevelopmentEngine(inputs, threshold, direction, config, directory, mapping)
        engine.set_gate(read_tensor(stage5 / "gate.pt"))
        engine.profile = frozen["profile"]
        if args.method == "image-strict":
            engine.profile = {**engine.profile, "epsilon_ratio": 0.0}
        first_by_image = {}
        for row in rows:
            first_by_image.setdefault(row["image"], row)
        cache_observations = directory / "basis-prefill.jsonl"
        if cache_observations.is_file():
            for record in read_jsonl(cache_observations):
                engine.current_basis(first_by_image[record["image"]], record)
        else:
            cached = []
            for row in first_by_image.values():
                def prefill(sample, image):
                    output, _, _ = engine.generate(model_sample(sample), image, "baseline", max_tokens=1)
                    return output

                cached.append(execute_case(root, inventory, row, prefill))
            if any(row["status"] != "ok" for row in cached):
                atomic_write(directory / "basis-failed.jsonl", jsonl(row for row in cached if row["status"] != "ok"))
                raise RuntimeError("Formal basis preparation failed.")
            retain(cache_observations, jsonl(cached))
        if set(engine.bases) != set(mapping):
            raise ValueError("The formal prefill cache is incomplete.")
        result = run_group(
            engine, root, rows, inventory, directory / args.method,
            FORMAL_METHODS[args.method], retry=args.retry_failures,
        )
        status = dict(Counter(row["status"] for row in result))
        save_json(directory / args.method / "coverage.json", {"expected": len(rows), "counts": status})
        if status != {"ok": len(rows)}:
            raise RuntimeError("Formal generation has incomplete coverage.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--frozen", type=Path, default=ROOT / "configs/stage5-frozen.json")
    parser.add_argument("--prepare-pairs", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--method", choices=tuple(FORMAL_METHODS), default="baseline")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    source, stage5 = args.stage2_dir.resolve(), args.stage5_dir.resolve()
    config = load_json(args.config)
    inputs, inventory, threshold, direction = stage2_artifacts(source)
    if args.prepare_pairs:
        prepare_pairs(source, stage5, inputs, inventory, config)
        return
    frozen = load_json(args.frozen)
    data = check_formal(source, stage5, inventory, frozen, config, args.config)
    if args.dry_run:
        for suite, (_, _, _, rows) in data.items():
            print(f"{suite}: {len(rows)} rows, {len({row['image_id'] for row in rows})} images, SHA-256 verified")
        return
    generate_formal(args, source, stage5, config, inputs, threshold, direction, frozen, data)


if __name__ == "__main__":
    main()
