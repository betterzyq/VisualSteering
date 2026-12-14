"""Build image-disjoint Stage 2 manifests from pinned REVIS and COCO 2014."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256 as digest
import json
from pathlib import Path
import random
import shutil
from zipfile import ZipFile

from check_stage0 import ROOT, git, sha256, verify_shards
from run_revis_native import external_git
from stage1_data import STAGE0, STAGE1, SUBSETS, atomic_write, jsonl, load_json, read_jsonl, save_json


STAGE2 = ROOT / "configs/stage2.json"


def image_id(name):
    return int(Path(name).stem.rsplit("_", 1)[1])


def coco_index(archive, split):
    with archive.open(f"annotations/instances_{split}.json") as handle:
        instances = json.load(handle)
    labels = {int(category["id"]): category["name"] for category in instances["categories"]}
    names = {int(image["id"]): image["file_name"] for image in instances["images"]}
    present = defaultdict(set)
    positive = defaultdict(set)
    for obj in instances["annotations"]:
        idx, category = obj["image_id"], obj["category_id"]
        present[idx].add(category)
        if not obj["iscrowd"] and obj["area"] > 0:
            positive[idx].add(category)
    del instances
    with archive.open(f"annotations/captions_{split}.json") as handle:
        descriptions = json.load(handle)
    caption_ids = defaultdict(list)
    for caption in descriptions["annotations"]:
        caption_ids[caption["image_id"]].append(caption["id"])
    return names, labels, present, positive, caption_ids


def make_question(group, idx, category, label, names, categories):
    obj = categories[category]
    return {
        "id": f"{group}:{idx}:{label}",
        "image_id": idx,
        "image": f"train2014/{names[idx]}",
        "category_id": category,
        "object": obj,
        "text": f"Is there a {obj} in the image?",
        "label": label,
    }


def make_questions(group, indices, names, categories, present, positive, context, counts, rng, k):
    rows = []
    for idx in indices:
        targets = sorted(
            set(categories) - present[idx],
            key=lambda target: (
                -sum(context[c][target] / counts[c] for c in present[idx]),
                -counts[target],
                target,
            ),
        )
        yes = rng.choice(sorted(positive[idx]))
        no = rng.choice(targets[:k])
        rows.extend([
            make_question(group, idx, yes, "yes", names, categories),
            make_question(group, idx, no, "no", names, categories),
        ])
    return rows


def make_pairs(indices, names, categories, present, positive, n):
    pairs = []
    remaining = set(indices)
    common = Counter(category for idx in indices for category in positive[idx])
    for idx in indices:
        if idx not in remaining:
            continue
        choices = []
        for target in sorted(positive[idx]):
            context = present[idx] - {target}
            for other in sorted(remaining - {idx}):
                if target in present[other]:
                    continue
                union = context | present[other]
                similarity = len(context & present[other]) / max(len(union), 1)
                choices.append((similarity, common[target], -target, -other))
        if not choices:
            continue
        similarity, _, target, other = max(choices)
        target, other = -target, -other
        pair_id = f"dev-pair:{len(pairs) // 2:03d}"
        for i, label in ((idx, "yes"), (other, "no")):
            row = make_question(pair_id, i, target, label, names, categories)
            pairs.append({**row, "pair_id": pair_id, "scene_jaccard": similarity})
        remaining.difference_update((idx, other))
        if len(pairs) == 2 * n:
            return pairs
    raise ValueError(f"Only {len(pairs) // 2} nonoverlapping development pairs were available.")


def materialize_images(directory, groups, train_zip, val_zip):
    info = {}
    for rows in groups.values():
        for row in rows:
            rel = row["image"]
            if rel in info:
                continue
            archive = train_zip if rel.startswith("train2014/") else val_zip
            try:
                member = archive.getinfo(rel)
                data = archive.read(member)
            except (KeyError, OSError) as error:
                info[rel] = {"sha256": None, "image_id": row["image_id"], "failure": str(error)}
                continue
            path = directory / "images" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            info[rel] = {
                "image_id": row["image_id"],
                "sha256": digest(data).hexdigest(),
                "archive_crc32": f"{member.CRC:08x}",
                "bytes": len(data),
            }
    return info


def check_isolation(groups, image_inventory):
    pools = {}
    for name, rows in groups.items():
        ids = {row["image_id"] for row in rows}
        files = {row["image"] for row in rows}
        shas = {image_inventory[file]["sha256"] for file in files} - {None}
        pools[name] = (ids, shas)
    checks = []
    for i, (a, (a_ids, a_shas)) in enumerate(pools.items()):
        for b, (b_ids, b_shas) in list(pools.items())[i + 1:]:
            checks.append({
                "groups": [a, b],
                "id_intersection": sorted(a_ids & b_ids),
                "sha256_intersection": sorted(a_shas & b_shas),
            })
    return checks


def caption_rows(indices, names, caption_ids, split, group):
    return [
        {
            "id": f"{group}:{idx}",
            "image_id": idx,
            "image": f"{split}/{names[idx]}",
            "text": "Describe this image in detail.",
            "caption_annotation_ids": sorted(caption_ids[idx]),
        }
        for idx in indices
    ]


def build_manifests(args, config, stage0):
    extracts = args.revis_dir / "data/OH_sampled_data_100.json"
    revis_cal = args.revis_dir / "data/coco_pope_calibration_merged.jsonl"
    expected_sources = (
        (args.annotations, "coco_annotations_sha256"),
        (extracts, "revis_captions_sha256"),
        (revis_cal, "revis_calibration_sha256"),
    )
    for path, key in expected_sources:
        if sha256(path) != config["sources"][key]:
            raise ValueError(f"Source digest differs: {path}")
    if external_git(args.revis_dir, "rev-parse", "HEAD") != stage0["upstreams"]["REVIS"]:
        raise ValueError("REVIS source revision differs from the pinned checkout.")

    subsets = {}
    for subset in SUBSETS:
        source = args.pope_dir / f"coco_pope_{subset}.json"
        if sha256(source) != stage0["pope_subsets"][subset]:
            raise ValueError(f"Official POPE digest differs: {source}")
        subsets[subset] = [
            {**row, "image": "val2014/" + row["image"], "image_id": image_id(row["image"])}
            for row in read_jsonl(source)
        ]
    pope = [row for rows in subsets.values() for row in rows]
    pope_ids = {row["image_id"] for row in pope}
    extraction = [
        {
            "id": f"extract:{image_id(row['image_id'])}",
            "image_id": image_id(row["image_id"]),
            "image": f"train2014/{row['image_id']}.jpg",
            "correct": row["caption"].strip(),
            "hallucinated": row["h_caption"].strip(),
        }
        for row in load_json(extracts)["annotations"]
    ]
    split = config["splits"]
    extraction_ids = {r["image_id"] for r in extraction}
    if len(extraction_ids) != len(extraction) or len(extraction) != split["extraction_images"]:
        raise ValueError("Unexpected extraction image count or duplicate IDs.")
    excluded = extraction_ids | pope_ids | {image_id(r["image"]) for r in read_jsonl(revis_cal)}
    with ZipFile(args.annotations) as annotations:
        train, categories, present, positive, train_captions = coco_index(annotations, "train2014")
        val, _, _, _, val_captions = coco_index(annotations, "val2014")
    if not extraction_ids <= train.keys() or not pope_ids <= val.keys():
        raise ValueError("Pinned source images do not match COCO's official split.")

    rng = random.Random(config["seed"])
    available = sorted((set(train) & positive.keys() & train_captions.keys()) - excluded)
    num_cal = max(split["calibration_batches"])
    num_dev = split["development_images"]
    partition = rng.sample(available, num_cal + num_dev)
    calibration_ids, development_ids = partition[:num_cal], partition[num_cal:]
    num_chair = split["chair_test_images"]
    chair_ids = rng.sample(sorted((set(val) & val_captions.keys()) - pope_ids), num_chair)
    # Mining statistics exclude the extraction pool, REVIS calibration and both study splits.
    mining_ids = set(available) - set(partition)
    counts = Counter()
    context = defaultdict(Counter)
    for idx in mining_ids:
        counts.update(present[idx])
        for category in present[idx]:
            context[category].update(present[idx] - {category})
    if set(categories) - counts.keys():
        raise ValueError("A category is missing from the co-occurrence mining split.")
    subsets_and_ids = {"calibration": calibration_ids, "development": development_ids}
    questions = {
        group: make_questions(
            group, ids, train, categories, present, positive, context, counts, rng,
            split["hard_negative_top_k"],
        )
        for group, ids in subsets_and_ids.items()
    }
    pairs = make_pairs(development_ids, train, categories, present, positive, split["development_pairs"])
    dev_captions = caption_rows(
        rng.sample(development_ids, split["development_captions"]), train, train_captions,
        "train2014", "dev-caption",
    )
    chair = caption_rows(chair_ids, val, val_captions, "val2014", "chair")
    groups = {"extraction": extraction, **questions, "pope-test": pope, "chair-test": chair}
    return groups, subsets, pairs, dev_captions


def prepare(args):
    stage0 = load_json(STAGE0)
    stage1 = load_json(STAGE1)
    config = load_json(args.config)
    groups, subsets, pairs, development_captions = build_manifests(args, config, stage0)
    weights = verify_shards(args.model_dir, stage0["model"]["shards"])
    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.train_zip) as train, ZipFile(args.val_zip) as val:
        inventory = materialize_images(directory, groups, train, val)
    isolation = check_isolation(groups, inventory)
    report = {
        "groups": {
            name: {
                "rows": len(rows),
                "images": len({row["image_id"] for row in rows}),
                "missing_images": sorted({row["image"] for row in rows if not inventory[row["image"]]["sha256"]}),
            }
            for name, rows in groups.items()
        },
        "pairwise_split_checks": isolation,
        "pope_subset_overlaps": {
            f"{a}/{b}": len({r["image_id"] for r in subsets[a]} & {r["image_id"] for r in subsets[b]})
            for i, a in enumerate(SUBSETS) for b in SUBSETS[i + 1:]
        },
    }
    save_json(directory / "data-report.json", report)
    if any(pair["id_intersection"] or pair["sha256_intersection"] for pair in isolation):
        raise ValueError("Overlapping IDs or image bytes between experiment splits. See data-report.json.")

    path = directory / "manifests"
    for name, rows in {**groups, "development-pairs": pairs, "development-captions": development_captions}.items():
        atomic_write(path / f"{name}.jsonl", jsonl(rows))
    for subset in SUBSETS:
        file = f"coco_pope_{subset}.json"
        shutil.copyfile(args.pope_dir / file, path / file)
    save_json(directory / "images.json", inventory)
    save_json(directory / "inputs.json", {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config": config,
        "config_sha256": sha256(args.config),
        "protocol_source_sha256": sha256(STAGE1),
        "llava_model_config": stage1["model"],
        "upstreams": stage0["upstreams"],
        "model": stage0["model"],
        "model_dir": str(args.model_dir.resolve()),
        "model_shard_stats": {
            name: {**meta, "mtime_ns": (args.model_dir / name).stat().st_mtime_ns}
            for name, meta in weights.items()
        },
        "model_assets": {
            file.name: sha256(file) for file in sorted(args.model_dir.iterdir())
            if file.is_file() and file.suffix in {".json", ".jinja", ".model"}
        },
        "annotations": str(args.annotations.resolve()),
        "image_archives": {
            split: {"path": str(file.resolve()), "bytes": file.stat().st_size}
            for split, file in (("train2014", args.train_zip), ("val2014", args.val_zip))
        },
        "manifests": {file.name: sha256(file) for file in sorted(path.iterdir())},
        "image_inventory_sha256": sha256(directory / "images.json"),
    })
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE2)
    for flag in ("model-dir", "pope-dir", "revis-dir", "annotations", "train-zip", "val-zip", "run-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
